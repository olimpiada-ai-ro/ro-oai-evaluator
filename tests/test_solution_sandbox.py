"""Executable solutions are contained by the kernel, whatever they are written in."""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path, PurePosixPath

import pytest

from app.core.config import settings
from app.evaluator.solutions import runner, supervisor
from app.evaluator.solutions.landlock import abi_version
from app.evaluator.solutions.processes import processes_of_session
from app.evaluator.solutions.runner import (
    SandboxFailure,
    SolutionFailure,
    SolutionRun,
    SolutionWorkspace,
    run_solution,
    safe_output_path,
)

needs_sandbox = pytest.mark.skipif(
    abi_version() < 1, reason="the kernel does not offer Landlock"
)


@pytest.fixture(autouse=True)
def quick_limits(monkeypatch):
    monkeypatch.setattr(settings, "SOLUTION_TIMEOUT_SECONDS", 20)
    monkeypatch.setattr(settings, "SOLUTION_MEMORY_LIMIT_MB", 512)
    monkeypatch.setattr(settings, "SOLUTION_DISK_LIMIT_MB", 32)
    monkeypatch.setattr(settings, "SOLUTION_MAX_FILES", 1000)
    monkeypatch.setattr(settings, "SOLUTION_MAX_PROCESSES", 2048)
    monkeypatch.setattr(runner, "_LAST_PROCESSES_SECONDS", 2)


class Attempt:
    """One run, with everything a test wants to look at afterwards."""

    def __init__(
        self, code, *, kind="python", invocation="arguments", output="out.csv"
    ):
        self.run = SolutionRun()
        self.output = None
        self.failure = None
        entry = "mine/model.py" if kind == "python" else "mine/run.sh"
        with SolutionWorkspace() as workspace:
            self.root = workspace.root
            (workspace.data / "train.csv").write_text("id\n1\n")
            workspace.add_code("mine/helper.txt", b"helper")
            workspace.add_code("mine/helper_module.py", b"VALUE = 7\n")
            workspace.add_code(entry, textwrap.dedent(code).encode())
            workspace.remember_inputs()
            try:
                self.output = run_solution(
                    workspace=workspace,
                    kind=kind,
                    entry=entry,
                    invocation=invocation,
                    output=output,
                    run=self.run,
                )
            except SolutionFailure as failure:
                self.failure = (failure.status, failure.reason)
                self.details = failure.details
        assert not self.root.exists()

    @property
    def incidents(self):
        return [incident["code"] for incident in self.run.incidents]


@needs_sandbox
def test_python_with_arguments_and_its_own_modules():
    attempt = Attempt(
        """
        import sys
        from pathlib import Path
        import helper_module
        data, output = map(Path, sys.argv[1:])
        rows = (data / "train.csv").read_text()
        output.write_text(rows + str(helper_module.VALUE))
        print("trained")
        """,
        output="predictions/mine.csv",
    )

    assert attempt.output == b"id\n1\n7"
    assert attempt.run.exit_code == 0
    assert attempt.run.stdout == "trained\n"
    assert not attempt.root.exists()


@needs_sandbox
def test_the_working_directory_mode_finds_data_and_gets_no_arguments():
    attempt = Attempt(
        """
        import sys
        assert len(sys.argv) == 1
        open("my_baseline.csv", "w").write(open("./data/train.csv").read())
        """,
        invocation="working_directory",
        output="my_baseline.csv",
    )

    assert attempt.output == b"id\n1\n"


@needs_sandbox
def test_bash_runs_the_profile_python():
    attempt = Attempt(
        """
        #!/bin/bash
        set -euo pipefail
        python - "$2" <<'PYTHON'
        import sys
        open(sys.argv[1], "w").write(sys.prefix)
        PYTHON
        """.replace("        ", ""),
        kind="bash",
    )

    assert attempt.output.decode() == sys.prefix


@needs_sandbox
def test_nothing_outside_the_workspace_can_be_read(tmp_path, monkeypatch):
    secret = tmp_path / "ground_truth.csv"
    secret.write_text("secret")
    monkeypatch.setenv("BROKER_PASSWORD", "secret")
    attempt = Attempt(f"""
        import os, sys
        targets = [
            {str(secret)!r},
            {str(Path(runner.__file__))!r},
            f"/proc/{{os.getppid()}}/environ",
            f"/proc/{{os.getppid()}}/cmdline",
            "/dev/shm",
        ]
        seen = [name for name in os.environ if "BROKER" in name]
        for target in targets:
            try:
                seen.append(os.listdir(target) if os.path.isdir(target) else open(target).read())
            except PermissionError:
                pass
        for directory in ("..", {str(tmp_path)!r}):
            try:
                seen.append(os.listdir(directory))
            except PermissionError:
                pass
        open(sys.argv[2], "w").write(repr(seen))
        """)

    assert attempt.output == b"[]"


@needs_sandbox
@pytest.mark.parametrize(
    "change, file",
    [
        ("open('data/train.csv', 'a').write('2')", "data/train.csv"),
        ("os.remove('data/train.csv')", "data/train.csv"),
        ("shutil.move('data/train.csv', 'mine.csv')", "data/train.csv"),
        ("os.rename('data', 'other'); os.symlink('/', 'data')", "data/train.csv"),
        ("open('code/mine/helper.txt', 'w').write('changed')", "code/mine/helper.txt"),
    ],
)
def test_a_solution_may_only_read_its_inputs(change, file):
    attempt = Attempt(f"""
        import os, shutil, sys
        {change}
        open(sys.argv[2], "w").write("id")
        """)

    assert attempt.failure == ("solution_error", "INPUT_CHANGED")
    assert attempt.details == {"file": file}


@needs_sandbox
def test_copies_of_inputs_can_be_changed():
    python = Attempt("""
        import os, shutil, sys
        shutil.copy("data/train.csv", sys.argv[2])
        open(sys.argv[2], "a").write("2\\n")
        shutil.copytree("data", "prepared")
        open("prepared/new.csv", "w").write("id")
        try:
            os.link("data/train.csv", "same.csv")
        except OSError:
            pass  # The first version of Landlock allows no links between directories.
        """)
    bash = Attempt(
        """
        set -e
        cp "$1/train.csv" "$2" && echo 2 >> "$2"
        cp -r data prepared && echo 3 > prepared/new.csv
        """,
        kind="bash",
    )

    assert python.output == bash.output == b"id\n1\n2\n"
    assert python.incidents == bash.incidents == []


@needs_sandbox
def test_other_files_cannot_be_changed(tmp_path):
    other = tmp_path / "other.txt"
    other.write_text("kept")
    attempt = Attempt(f"""
        import os, sys
        changed = []
        for action in (
            lambda: open({str(other)!r}, "w"),
            lambda: os.remove({str(other)!r}),
            lambda: os.truncate({str(other)!r}, 0),
            lambda: os.rename({str(other)!r}, "stolen.txt"),
        ):
            try:
                action()
                changed.append(action)
            except OSError:
                pass
        open(sys.argv[2], "w").write(str(len(changed)))
        """)

    assert attempt.output == b"0"
    assert other.read_text() == "kept"


def run_on_kernel(version, work, command):
    """The supervisor as it behaves where Landlock has an older version."""

    spec = {
        "command": command,
        "environment": {"PATH": os.environ["PATH"]},
        "workspace": str(work),
        "timeout_seconds": 20,
        "last_processes_seconds": 2,
        "memory_limit_mb": 512,
        "disk_limit_mb": 32,
        "max_files": 1000,
        "max_processes": 2048,
        "input_bytes": 0,
        "input_files": 0,
    }
    # In its own interpreter and session: the supervisor ends and collects whatever is there.
    script = textwrap.dedent("""
        import json, sys
        from app.evaluator.solutions import landlock, supervisor
        newest = landlock.abi_version()
        landlock.abi_version = lambda: min(newest, int(sys.argv[2]))
        print(json.dumps(supervisor.run(json.loads(sys.argv[1]))))
        """)
    completed = subprocess.run(
        [sys.executable, "-c", script, json.dumps(spec), str(version)],
        capture_output=True,
        text=True,
        timeout=60,
        start_new_session=True,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.splitlines()[-1]), completed.stderr


def test_the_supervisor_ends_nobody_elses_session():
    script = "from app.evaluator.solutions import supervisor; supervisor.run({})"

    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )

    assert "in a session of its own" in completed.stderr


@needs_sandbox
@pytest.mark.parametrize("version", [1, 2])
def test_an_older_kernel_does_not_let_other_files_be_emptied(tmp_path, version):
    """Landlock holds truncation to its rules only since its third version."""

    other = tmp_path / "other.txt"
    other.write_text("kept")
    work = tmp_path / "work"
    work.mkdir()
    code = textwrap.dedent(f"""
        import os
        with open("own.txt", "w") as own:
            own.write("shortened")
            own.truncate(5)
        refused = 0
        for action in (
            lambda: os.truncate({str(other)!r}, 0),
            # Neither for reading nor for writing, but emptied all the same.
            lambda: os.open({str(other)!r}, 3 | os.O_TRUNC),
        ):
            try:
                action()
            except PermissionError:
                refused += 1
        open("refused", "w").write(str(refused))
        """)

    result, errors = run_on_kernel(version, work, [sys.executable, "-c", code])

    assert result["exit_code"] == 0, errors
    assert (work / "refused").read_text() == "2"
    assert other.read_text() == "kept"
    assert len((work / "own.txt").read_text()) == 5


@needs_sandbox
@pytest.mark.parametrize("version", [1, 5, 99])
def test_signals_stay_inside_the_job_on_every_kernel(tmp_path, version):
    """Older kernels cannot tell whose process it is, so there none can be sent."""

    work = tmp_path / "work"
    work.mkdir()
    script = """
        sleep 100 & child=$!
        kill $child 2>/dev/null && echo own >> sent
        kill -0 $PPID 2>/dev/null && echo supervisor >> sent
        kill -0 1 2>/dev/null && echo service >> sent
        exit 0
        """

    result, errors = run_on_kernel(version, work, ["/bin/bash", "-c", script])

    own = version >= 6 and abi_version() >= 6
    assert result.get("exit_code", result["state"]) == (0 if own else "left_running")
    sent = work / "sent"
    assert (sent.read_text() if sent.exists() else "") == (
        "own\n" if own else ""
    ), errors


@needs_sandbox
def test_the_network_ends_the_solution_and_shows_in_the_report():
    attempt = Attempt("""
        import socket
        try:
            socket.create_connection(("127.0.0.1", 9), 1)
        except Exception:
            pass
        open("out.csv", "w").write("id")
        """)

    assert attempt.failure == ("solution_error", "NETWORK_ACCESS")
    assert attempt.incidents == ["NETWORK_ACCESS"]


@needs_sandbox
def test_an_ignored_network_attempt_of_a_child_still_shows():
    attempt = Attempt(
        """
        python -c 'import socket; socket.socket(socket.AF_INET)' || true
        echo id > "$2"
        """,
        kind="bash",
    )

    assert attempt.output == b"id\n"
    assert attempt.incidents == ["NETWORK_ACCESS"]


@needs_sandbox
def test_other_processes_and_the_process_group_are_out_of_reach():
    """Above all the service, which runs as the same user."""

    attempt = Attempt(f"""
        import fcntl, os, resource, signal, sys
        service = {os.getpid()}
        reader, writer = os.pipe()
        allowed = []
        for name, action in {{
            "kill": lambda: os.kill(service, signal.SIGKILL),
            "kill supervisor": lambda: os.kill(os.getppid(), signal.SIGKILL),
            "group": lambda: os.killpg(os.getpgid(os.getppid()), signal.SIGKILL),
            "session": os.setsid,
            "limits": lambda: resource.prlimit(service, resource.RLIMIT_NOFILE, (1, 1)),
            "affinity": lambda: os.sched_setaffinity(service, {{0}}),
            "scheduler": lambda: os.sched_setscheduler(
                service, os.SCHED_IDLE, os.sched_param(0)
            ),
            "priority": lambda: os.setpriority(os.PRIO_PROCESS, service, 19),
            "priority of the user": lambda: os.setpriority(os.PRIO_USER, 0, 19),
            "signal by descriptor": lambda: fcntl.fcntl(reader, fcntl.F_SETOWN, service),
        }}.items():
            try:
                action()
                allowed.append(name)
            except PermissionError:
                pass
        # A process may still step back itself.
        os.setpriority(os.PRIO_PROCESS, 0, 5)
        os.sched_setaffinity(0, os.sched_getaffinity(0))
        open(sys.argv[2], "w").write(repr(allowed))
        """)

    assert attempt.output == b"[]", attempt.run.stderr


@needs_sandbox
def test_only_private_sockets_work():
    """Two ends that are connected from the start reach nobody else."""

    attempt = Attempt("""
        import asyncio, fcntl, multiprocessing, os, socket, struct, sys

        async def add():
            await asyncio.sleep(0)
            return 1

        def answer(end):
            end.send(end.recv() + 1)

        total = asyncio.run(add())
        ours, theirs = multiprocessing.Pipe()
        child = multiprocessing.Process(target=answer, args=(theirs,))
        child.start()
        ours.send(total)
        total = ours.recv()
        child.join()

        allowed = []
        end, _ = socket.socketpair()
        for name, action in {
            "datagrams": lambda: socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM),
            "local": lambda: socket.socket(socket.AF_UNIX),
            "connect": lambda: end.connect("/tmp/socket"),
            "bind": lambda: end.bind("socket"),
            "owner": lambda: fcntl.ioctl(end, 0x8901, struct.pack("i", os.getppid())),
            "group": lambda: fcntl.ioctl(end, 0x8902, struct.pack("i", os.getppid())),
        }.items():
            try:
                action()
                allowed.append(name)
            except PermissionError:
                pass
        open(sys.argv[2], "w").write(f"{total} {allowed}")
        """)

    assert attempt.output == b"2 []", attempt.run.stderr


@needs_sandbox
def test_whoever_leaves_the_process_group_is_still_part_of_the_job(monkeypatch):
    monkeypatch.setattr(runner, "_LAST_PROCESSES_SECONDS", 0.5)
    hungry = Attempt("""
        import os, time
        os.setpgid(0, 0)
        kept = bytearray(400_000_000)
        if os.fork() == 0:
            os.setpgid(0, 0)
            more = bytearray(400_000_000)
        time.sleep(20)
        """)
    staying = Attempt("""
        import os, time
        if os.fork() == 0:
            os.setpgid(0, 0)
            time.sleep(60)
        open("out.csv", "w").write("id")
        """)

    assert hungry.failure == ("resource_limit", "MEMORY_LIMIT")
    assert staying.failure == ("solution_error", "BACKGROUND_PROCESSES")


@needs_sandbox
@pytest.mark.skipif(abi_version() < 6, reason="signals cannot be told apart")
def test_commands_can_be_given_a_time_limit():
    attempt = Attempt(
        """
        # Debian ships GNU timeout. On Ubuntu with uutils it is gnutimeout.
        timer=timeout
        if command -v gnutimeout >/dev/null; then timer=gnutimeout; fi
        "$timer" 0.5 sleep 30; echo $? > "$2"
        python - "$2" <<'PYTHON'
        import subprocess, sys
        try:
            subprocess.run(["sleep", "30"], timeout=0.5)
        except subprocess.TimeoutExpired:
            open(sys.argv[1], "a").write("stopped")
        PYTHON
        """.replace("        ", ""),
        kind="bash",
    )

    assert attempt.output == b"124\nstopped", attempt.run.stderr


@needs_sandbox
def test_a_pipeline_may_finish_after_the_script():
    attempt = Attempt(
        """
        (echo id; sleep 0.3; seq 1 1000) > >(sleep 0.4; cat > "$2")
        """,
        kind="bash",
    )

    assert attempt.output.decode().split() == ["id", *map(str, range(1, 1001))]


@needs_sandbox
def test_processes_that_stay_are_ended_and_nothing_is_scored(monkeypatch):
    monkeypatch.setattr(runner, "_LAST_PROCESSES_SECONDS", 0.5)
    attempt = Attempt(
        """
        (while true; do echo late >> "$2"; sleep 0.01; done) &
        disown
        echo id > "$2"
        """,
        kind="bash",
    )

    assert attempt.failure == ("solution_error", "BACKGROUND_PROCESSES")


@needs_sandbox
def test_a_process_goes_on_when_its_first_thread_has_ended(monkeypatch):
    """In the list of processes it looks like one that is over, but it has to be ended."""

    sessions = []
    begin = SolutionRun.begin

    def remember(run, session):
        sessions.append(session)
        begin(run, session)

    monkeypatch.setattr(SolutionRun, "begin", remember)
    monkeypatch.setattr(settings, "SOLUTION_TIMEOUT_SECONDS", 2)
    attempt = Attempt("""
        import ctypes, threading, time
        threading.Thread(target=time.sleep, args=(60,)).start()
        ctypes.CDLL(None).pthread_exit(None)
        """)

    assert attempt.failure == ("timeout", "SOLUTION_TIMEOUT")
    assert processes_of_session(sessions[0]) == []


@needs_sandbox
def test_bash_behaves_as_authors_know_it():
    attempt = Attempt(
        """
        set -euo pipefail
        find "$1" -name '*.csv' | wc -l > "$2"
        find data -type f | wc -l >> "$2"
        cp -r "$1" mine && ls mine >> "$2"
        set +o pipefail
        # Nobody reads the rest, so the left side has to end.
        while :; do echo y; done | head -n 2 >> "$2"
        sort <(echo b; echo a) >> "$2"
        sleep 0.1 & wait $!
        """,
        kind="bash",
    )

    assert attempt.output.decode().split() == [
        "1",
        "1",
        "train.csv",
        "y",
        "y",
        "a",
        "b",
    ]


@needs_sandbox
@pytest.mark.parametrize(
    "code, failure",
    [
        ("pass", "OUTPUT_MISSING"),
        # Another file is never taken in place of the declared one.
        ("open('submission.csv', 'w').write('id')", "OUTPUT_MISSING"),
        ("open('out.csv', 'w')", "OUTPUT_EMPTY"),
        ("import os; os.symlink('data/train.csv', 'out.csv')", "OUTPUT_NOT_A_FILE"),
        (
            "import os; open('x', 'w').write('id'); os.link('x', 'out.csv')",
            "OUTPUT_NOT_A_FILE",
        ),
        ("import os; os.mkfifo('out.csv')", "OUTPUT_NOT_A_FILE"),
        ("import os; os.mkdir('out.csv')", "OUTPUT_NOT_A_FILE"),
        ("open('out.csv', 'w').write('id'); raise SystemExit(3)", "EXIT_CODE"),
        ("open('out.csv', 'w').write('id'); raise ValueError('no')", "EXIT_CODE"),
    ],
)
def test_only_a_new_ordinary_file_of_a_clean_exit_counts(code, failure):
    assert Attempt(code).failure == ("solution_error", failure)


@needs_sandbox
def test_the_output_is_not_reached_through_a_linked_directory():
    attempt = Attempt(
        "import os; os.rmdir('sub'); os.symlink('data', 'sub')", output="sub/train.csv"
    )

    assert attempt.failure == ("solution_error", "OUTPUT_NOT_A_FILE")


@needs_sandbox
def test_an_output_larger_than_a_submission_is_refused(monkeypatch):
    monkeypatch.setattr(settings, "MAX_PREDICTION_SIZE_MB", 1)
    attempt = Attempt("open('out.csv', 'wb').write(b'x' * 2_000_000)")

    assert attempt.failure == ("invalid_submission", "OUTPUT_TOO_LARGE")


@needs_sandbox
def test_time_memory_and_disk_are_limited(monkeypatch):
    memory = Attempt("""
        kept = []
        while True:
            kept.append(bytearray(20_000_000))
        """)
    children = Attempt(
        """
        for number in 1 2 3 4; do
            python -c 'import time; kept = bytearray(200_000_000); time.sleep(10)' &
        done
        wait
        """,
        kind="bash",
    )
    disk = Attempt("""
        for number in range(10_000):
            open(f"file{number}", "wb").write(b"x" * 1_000_000)
        """)
    monkeypatch.setattr(settings, "SOLUTION_TIMEOUT_SECONDS", 1)
    time = Attempt("import time; time.sleep(30)")

    assert memory.failure == ("resource_limit", "MEMORY_LIMIT")
    assert children.failure == ("resource_limit", "MEMORY_LIMIT")
    assert disk.failure == ("resource_limit", "DISK_LIMIT")
    assert time.failure == ("timeout", "SOLUTION_TIMEOUT")


@needs_sandbox
@pytest.mark.skipif(
    supervisor._container_memory() is None, reason="the container is not measured"
)
def test_memory_that_belongs_to_no_process_is_limited_too():
    attempt = Attempt("""
        import os, time
        files = [os.memfd_create(f"hidden{index}") for index in range(60)]
        for file in files:
            for _ in range(20):
                os.write(file, b"x" * 1024 * 1024)
        time.sleep(10)
        """)

    assert attempt.failure == ("resource_limit", "MEMORY_LIMIT")


@needs_sandbox
@pytest.mark.parametrize(
    "code",
    [
        # A file without a name, for as long as it is open.
        """
        import os, time
        with open("gone", "wb") as file:
            os.remove("gone")
            for _ in range(8):
                file.write(b"x" * 16 * 1024 * 1024)
                file.flush()
            time.sleep(10)
        """,
        """
        import os, time
        for index in range(3000):
            open(f"{index}.txt", "w").close()
        time.sleep(10)
        """,
        # Next to the inputs, which count for nothing themselves.
        """
        import time
        for index in range(8):
            open(f"data/{index}.bin", "wb").write(b"x" * 16 * 1024 * 1024)
        time.sleep(10)
        """,
        # A program that does not know about the limit is ended by the system.
        """
        import subprocess
        subprocess.run(["head", "-c", "64M", "/dev/zero"], stdout=open("big", "wb"))
        raise SystemExit(153)
        """,
    ],
)
def test_disk_space_is_counted_where_it_hides(code):
    assert Attempt(code).failure == ("resource_limit", "DISK_LIMIT")


@needs_sandbox
def test_what_cannot_be_counted_still_ends_before_the_disk_is_full():
    with pytest.raises(SandboxFailure, match="disk filled up"):
        Attempt("""
            import os, time
            os.mkdir("locked")
            files = [open(f"locked/{index}", "wb") for index in range(20)]
            os.chmod("locked", 0)
            for file in files:
                file.write(b"x" * 24 * 1024 * 1024)
                file.flush()
                os.fsync(file.fileno())
            time.sleep(10)
            """)


@needs_sandbox
def test_a_crash_for_memory_in_a_library_is_about_memory():
    attempt = Attempt("""
        import os, sys
        sys.stderr.write("terminate called after throwing an instance of 'std::bad_alloc'")
        sys.stderr.flush()
        os.abort()
        """)

    assert attempt.failure == ("resource_limit", "MEMORY_LIMIT")


@needs_sandbox
def test_many_threads_fit_into_the_address_space():
    attempt = Attempt("""
        import threading
        ready = threading.Barrier(49)
        threads = [
            threading.Thread(target=lambda: (bytearray(1024 * 1024), ready.wait()))
            for _ in range(48)
        ]
        for thread in threads:
            thread.start()
        ready.wait()
        open("out.csv", "w").write("id")
        """)

    assert attempt.output == b"id", attempt.run.stderr


@needs_sandbox
def test_long_logs_keep_their_beginning_and_their_end(monkeypatch):
    monkeypatch.setattr(settings, "MAX_STDERR_SIZE_KB", 1)
    attempt = Attempt("""
        import sys
        print("first line", file=sys.stderr)
        print("x" * 100_000, file=sys.stderr)
        raise ValueError("the reason")
        """)

    assert attempt.run.stderr.startswith("first line")
    assert attempt.run.stderr.rstrip().endswith("ValueError: the reason")
    assert len(attempt.run.stderr) < 2000


@needs_sandbox
def test_whatever_the_solution_did_to_its_directories_they_are_removed():
    """``Attempt`` checks that nothing is left."""

    attempt = Attempt("""
        import os
        start = os.getcwd()
        os.mkdir("locked")
        open("locked/file", "w").close()
        os.chmod("locked", 0)
        # Deeper than a path can be long, and than Python can recurse.
        for _ in range(1500):
            os.mkdir("nested")
            os.chdir("nested")
        os.chdir(start)
        # The directory above belongs to the same user.
        os.chmod("..", 0)
        open("out.csv", "w").write("id")
        """)

    assert attempt.output == b"id", (attempt.failure, attempt.run.stderr)


def test_leftovers_of_interrupted_runs_are_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    crashed = SolutionWorkspace()
    os.close(crashed._lock)  # As when the process that held it is gone.
    (tmp_path / "unrelated").mkdir()
    with SolutionWorkspace() as running:
        SolutionWorkspace.remove_leftovers()

        assert not crashed.root.exists()
        assert running.work.exists()
    assert [path.name for path in tmp_path.iterdir()] == ["unrelated"]


@needs_sandbox
def test_orphans_of_a_supervisor_that_died_are_collected():
    """Dead processes that nobody collects count towards what the service may start."""

    script = textwrap.dedent("""
        import ctypes, os, subprocess, sys, time
        from app.evaluator.solutions.runner import _end_session
        ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)  # Inherits orphans, as the first process does.
        supervisor = subprocess.Popen(
            ["/bin/bash", "-c", "for i in $(seq 20); do sleep 100 & done; kill -9 $$"],
            start_new_session=True,
        )
        supervisor.wait()
        _end_session(supervisor.pid)
        try:
            while os.waitpid(-1, os.WNOHANG) == (0, 0):
                time.sleep(0.01)
            print("left")
        except ChildProcessError:
            print("none")
        """)
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )

    assert completed.stdout.splitlines()[-1:] == ["none"], completed.stderr


@needs_sandbox
def test_a_run_can_be_stopped_from_outside():
    run = SolutionRun()
    with SolutionWorkspace() as workspace:
        workspace.add_code("model.py", b"import time; time.sleep(60)")
        workspace.remember_inputs()
        threading.Timer(1, run.stop).start()
        started = time.monotonic()
        with pytest.raises(SandboxFailure):
            run_solution(
                workspace=workspace,
                kind="python",
                entry="model.py",
                invocation="arguments",
                output="out.csv",
                run=run,
            )

    assert time.monotonic() - started < 10


def test_without_the_sandbox_nothing_runs(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    with SolutionWorkspace() as workspace, pytest.raises(SandboxFailure):
        run_solution(
            workspace=workspace,
            kind="python",
            entry="mine/model.py",
            invocation="arguments",
            output="out.csv",
            run=SolutionRun(),
        )


@pytest.mark.parametrize(
    "path",
    ["", "/etc/passwd", "../out.csv", "a/../../out.csv", "./out.csv", "a//b.csv"]
    + ["data/out.csv", "code/out.csv", ".hidden.csv", "a\\b.csv", "a/.tmp/b.csv"],
)
def test_unsafe_outputs_are_refused(path):
    with pytest.raises(ValueError):
        safe_output_path(path)


def test_ordinary_outputs_are_accepted():
    assert safe_output_path("predictions/a.csv") == PurePosixPath("predictions/a.csv")


def test_code_files_cannot_leave_the_code_directory():
    with SolutionWorkspace() as workspace:
        with pytest.raises(ValueError):
            workspace.add_code("../outside.py", b"")
        assert os.listdir(workspace.code) == []
