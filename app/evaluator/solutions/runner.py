"""Runs one solution of a problem package and hands back the file it produced.

The solution sees a fresh working directory with the public dataset in ``data/``, its own
declared files in ``code/`` and nothing else. The ground truth and the evaluator are never
on disk while it runs: they are fetched afterwards, by the same pipeline that scores
participants.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from app.core.config import settings
from app.core.logging import get_logger
from app.core.native_threads import MODEL_RUNTIME_ENVIRONMENT, NATIVE_THREAD_ENVIRONMENT
from app.evaluator.solutions.processes import processes_of_session

logger = get_logger("solution_runner")

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_SUPERVISOR = Path(__file__).with_name("supervisor.py")
_SUPERVISOR_GRACE_SECONDS = 30
#: How long processes may outlive the script that started them.
_LAST_PROCESSES_SECONDS = 60

#: Names inside the working directory that belong to the runner.
RESERVED_NAMES = frozenset({"data", "code"})


class SolutionFailure(Exception):
    """The solution did not produce a file that can be scored."""

    def __init__(self, status: str, reason: str, message: str, **details: Any):
        super().__init__(message)
        self.status = status
        self.reason = reason
        self.details = details


class SandboxFailure(Exception):
    """The solution could not be run at all; not the author's fault."""


@dataclass
class SolutionRun:
    """What happened while a solution ran, whether or not it succeeded."""

    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    duration_ms: int | None = None
    peak_memory_mb: int | None = None
    incidents: list[dict[str, str]] = field(default_factory=list)
    _session: int | None = None
    _stopped: bool = False
    _change: threading.Lock = field(default_factory=threading.Lock)

    def begin(self, session: int) -> None:
        """Told by the thread that runs the solution which processes it started."""

        with self._change:
            self._session = session
            stopped = self._stopped
        if stopped:
            _end_session(session)

    def end(self) -> None:
        with self._change:
            self._session = None

    def stop(self) -> None:
        """End the solution from another thread, now or as soon as it starts."""

        with self._change:
            self._stopped = True
            session = self._session
        if session is not None:
            _end_session(session)


class _HeadTailReader(threading.Thread):
    """Drains a pipe and keeps its beginning and its end.

    Long training logs matter least in the middle: the start shows what ran and the end
    holds the traceback.
    """

    def __init__(self, pipe: BinaryIO, max_bytes: int):
        super().__init__(daemon=True)
        self._pipe = pipe
        self._head_size = max_bytes // 4
        self._tail_size = max_bytes - self._head_size
        self._head = bytearray()
        self._tail = bytearray()
        self._dropped = 0

    def run(self) -> None:
        with self._pipe:
            while chunk := self._pipe.read1(64 * 1024):
                room = self._head_size - len(self._head)
                if room > 0:
                    self._head.extend(chunk[:room])
                    chunk = chunk[room:]
                self._tail.extend(chunk)
                excess = len(self._tail) - self._tail_size
                if excess > 0:
                    del self._tail[:excess]
                    self._dropped += excess

    def text(self) -> str:
        if not self._dropped:
            return bytes(self._head + self._tail).decode("utf-8", "replace")
        head = bytes(self._head).decode("utf-8", "replace")
        tail = bytes(self._tail).decode("utf-8", "replace")
        return f"{head}\n... {self._dropped} bytes left out ...\n{tail}"


class SolutionWorkspace:
    """The directories of one run. Nothing survives them.

    The solution starts in ``work``, which is all it can write to. Its inputs are ordinary
    directories in there, because links would surprise programs such as ``find``. They have
    ordinary permissions too, because copies inherit them. So whether the solution only
    read them is checked afterwards: a change harms nobody but itself.
    """

    _PREFIX = "solution_"
    _LOCK = "in-use"

    def __init__(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix=self._PREFIX))
        self._lock = os.open(
            self.root / self._LOCK, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600
        )
        fcntl.flock(self._lock, fcntl.LOCK_EX)
        self.work = self.root / "work"
        self.data = self.work / "data"
        self.code = self.work / "code"
        self._inputs: dict[str, tuple[int, int, int]] = {}
        self.input_bytes = 0
        self.input_files = 0
        for directory in (self.work, self.data, self.code, self.work / ".tmp"):
            directory.mkdir(mode=0o700)

    def __enter__(self) -> "SolutionWorkspace":
        return self

    def __exit__(self, *_: object) -> None:
        self.remove()

    def remove(self) -> None:
        _remove_tree(self.root)
        os.close(self._lock)

    @classmethod
    def remove_leftovers(cls) -> None:
        """Delete what runs left behind that a restart or a full disk cut short."""

        for path in Path(tempfile.gettempdir()).glob(f"{cls._PREFIX}*"):
            try:
                lock = os.open(path / cls._LOCK, os.O_RDWR | os.O_CLOEXEC)
            except FileNotFoundError:
                _remove_tree(path)
                continue
            except OSError:
                continue
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                _remove_tree(path)
            except BlockingIOError:
                pass  # Another run is using it.
            finally:
                os.close(lock)

    def unlock(self) -> None:
        """Get back into the directories: their owner can close them, and so can a solution."""

        for directory in (self.root, self.work):
            os.chmod(directory, 0o700)

    def remember_inputs(self) -> None:
        """Note the dataset and the code as they are, once they are complete."""

        for top in (self.data, self.code):
            for parent, directories, files in os.walk(top):
                self.input_files += len(directories) + len(files)
                for name in files:
                    path = os.path.join(parent, name)
                    status = os.lstat(path)
                    self.input_bytes += status.st_blocks * 512
                    self._inputs[os.path.relpath(path, self.work)] = _state(status)

    def changed_input(self) -> str | None:
        """An input that the solution changed or removed, as the solution knows it."""

        for path, state in self._inputs.items():
            try:
                if _state(os.lstat(self.work / path)) == state:
                    continue
            except OSError:
                pass
            return path
        return None

    def add_code(self, relative_path: str, content: bytes) -> None:
        """Store one declared file, keeping its path below ``private/solutions/``."""

        parts = safe_relative_path(relative_path).parts
        target = self.code.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "xb") as file:
            file.write(content)


def _state(status: os.stat_result) -> tuple[int, int, int]:
    return status.st_ino, status.st_size, status.st_mtime_ns


def _remove_tree(path: Path) -> None:
    """Delete a directory that a solution could do anything to.

    It may have locked directories, or nested them deeper than a path can be long. The
    system's own tools cope with both.
    """

    for command in (["chmod", "-R", "u+rwx"], ["rm", "-rf"]):
        subprocess.run(
            [*command, "--", str(path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    if path.exists():
        logger.error("Could not remove a solution workspace", extra={"path": str(path)})


def safe_relative_path(value: str) -> PurePosixPath:
    """A relative POSIX path without any way out of its directory."""

    path = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or "\x00" in value
        or path.is_absolute()
        or str(path) != value
        or any(part in {"..", "."} for part in path.parts)
    ):
        raise ValueError(f"Unsafe path: {value!r}")
    return path


def safe_output_path(value: str) -> PurePosixPath:
    path = safe_relative_path(value)
    if path.parts[0] in RESERVED_NAMES or any(
        part.startswith(".") for part in path.parts
    ):
        raise ValueError(f"The output cannot be written to {value!r}")
    return path


def _command(
    kind: str, entry: str, invocation: str, workspace: SolutionWorkspace, output: str
) -> list[str]:
    script = str(workspace.code / entry)
    if kind == "python":
        command = [sys.executable, script]
    elif kind == "bash":
        command = ["/bin/bash", script]
    else:
        raise SandboxFailure(f"Unsupported solution kind: {kind}")
    if invocation == "arguments":
        command += [str(workspace.data), str(workspace.work / output)]
    return command


def _environment(workspace: SolutionWorkspace) -> dict[str, str]:
    environment = {
        # "python" in a Bash solution is the interpreter of the runtime profile.
        "PATH": os.pathsep.join(
            (str(Path(sys.executable).parent), "/usr/local/bin", "/usr/bin", "/bin")
        ),
        "HOME": str(workspace.work),
        "TMPDIR": str(workspace.work / ".tmp"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
        # Solutions have to score the same every time they are validated.
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONUNBUFFERED": "1",
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": str(workspace.work / ".tmp"),
        "HF_HOME": str(workspace.work / ".tmp"),
        # Process pools need shared memory, which the sandbox does not give.
        "JOBLIB_MULTIPROCESSING": "0",
        # Every thread would reserve its own share of the address space, which is limited.
        "MALLOC_ARENA_MAX": "4",
    }
    environment.update(NATIVE_THREAD_ENVIRONMENT)
    environment.update(MODEL_RUNTIME_ENVIRONMENT)
    return environment


def run_solution(
    *,
    workspace: SolutionWorkspace,
    kind: str,
    entry: str,
    invocation: str,
    output: str,
    run: SolutionRun,
) -> bytes:
    """Run the solution and return the bytes of its declared output.

    ``run`` is filled in as facts become known, so a failure still carries its logs.
    Blocks until every process of the solution is gone.
    """

    if not sys.platform.startswith("linux"):
        raise SandboxFailure("The solution sandbox needs Linux")

    output_path = safe_output_path(output)
    workspace.work.joinpath(*output_path.parts).parent.mkdir(
        parents=True, exist_ok=True
    )
    spec = {
        "project_root": str(_PROJECT_ROOT),
        "command": _command(kind, entry, invocation, workspace, output),
        "environment": _environment(workspace),
        "workspace": str(workspace.work),
        "timeout_seconds": settings.SOLUTION_TIMEOUT_SECONDS,
        "last_processes_seconds": _LAST_PROCESSES_SECONDS,
        "memory_limit_mb": settings.SOLUTION_MEMORY_LIMIT_MB,
        "disk_limit_mb": settings.SOLUTION_DISK_LIMIT_MB,
        "max_files": settings.SOLUTION_MAX_FILES,
        "max_processes": settings.SOLUTION_MAX_PROCESSES,
        "input_bytes": workspace.input_bytes,
        "input_files": workspace.input_files,
    }

    result = _supervise(spec, run)
    workspace.unlock()
    run.duration_ms = result.get("duration_ms")
    run.peak_memory_mb = result.get("peak_memory_mb")
    run.exit_code = result.get("exit_code")
    run.incidents = _incidents(result, run)
    _raise_for_result(result, run)
    changed = workspace.changed_input()
    if changed is not None:
        raise SolutionFailure(
            "solution_error",
            "INPUT_CHANGED",
            f"The solution changed or removed {changed}, which it may only read",
            file=changed,
        )
    return collect_output(workspace.work, output_path)


def _supervise(spec: dict[str, Any], run: SolutionRun) -> dict[str, Any]:
    result_reader, result_writer = os.pipe()
    try:
        process = subprocess.Popen(
            [sys.executable, "-I", str(_SUPERVISOR), str(result_writer)],
            cwd="/",
            # The supervisor needs nothing from the service, least of all its credentials.
            env={"PATH": os.defpath, "PYTHONDONTWRITEBYTECODE": "1"},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            close_fds=True,
            pass_fds=(result_writer,),
            start_new_session=True,
        )
    except BaseException:
        os.close(result_reader)
        raise
    finally:
        os.close(result_writer)
    with os.fdopen(result_reader, "rb") as results:
        run.begin(process.pid)
        try:
            _attend(process, spec, run)
        finally:
            run.end()
        content = results.read()

    try:
        result = json.loads(content)
    except ValueError as exc:
        raise SandboxFailure("The solution's supervisor left no result") from exc
    if result.get("state") == "setup_failed":
        raise SandboxFailure(
            f"The solution sandbox could not be set up: {result.get('message')}"
        )
    return result


def _attend(process: subprocess.Popen, spec: dict[str, Any], run: SolutionRun) -> None:
    """Hand the supervisor its job and stay until every process of it has ended."""

    readers = [
        _HeadTailReader(process.stdout, settings.get_max_stdout_size_bytes()),
        _HeadTailReader(process.stderr, settings.get_max_stderr_size_bytes()),
    ]
    for reader in readers:
        reader.start()
    try:
        try:
            with process.stdin as commands:
                commands.write(json.dumps(spec).encode("utf-8"))
        except BrokenPipeError:
            pass  # It was ended before it could read; there will be no result.
        process.wait(
            timeout=settings.SOLUTION_TIMEOUT_SECONDS + _SUPERVISOR_GRACE_SECONDS
        )
    except subprocess.TimeoutExpired as exc:
        raise SandboxFailure("The solution's supervisor did not finish") from exc
    finally:
        # The supervisor ends its solution itself. This is for the day it cannot.
        _end_session(process.pid)
        process.wait()
        for reader in readers:
            reader.join(timeout=5)
        run.stdout, run.stderr = (reader.text() for reader in readers)


def _end_session(session: int) -> None:
    """Kill every process of the supervisor's session, until there is none.

    In a container the service is the process that inherits orphans. Nobody else would
    collect them, and dead processes count towards what its user may start.
    """

    for _ in range(100):
        alive = False
        for process in processes_of_session(session):
            try:
                if process.is_alive:
                    alive = True
                    os.kill(process.pid, signal.SIGKILL)
                elif process.pid != session and process.parent == os.getpid():
                    os.waitpid(process.pid, os.WNOHANG)
            except (ChildProcessError, ProcessLookupError):
                continue
        if not alive:
            return
        threading.Event().wait(0.02)
    raise SandboxFailure("A process of the solution could not be ended")


def _incidents(result: dict[str, Any], run: SolutionRun) -> list[dict[str, str]]:
    """Attempts to leave the sandbox, as far as the job's end and its logs show them."""

    incidents = []
    if (
        result.get("signal") == signal.SIGSYS
        or result.get("exit_code") == 128 + signal.SIGSYS
        or "Bad system call" in run.stderr
    ):
        incidents.append(
            {"code": "NETWORK_ACCESS", "message": "Tried to use the network"}
        )
    if "Permission denied" in run.stderr:
        incidents.append(
            {
                "code": "FILE_ACCESS",
                "message": "Tried to open files outside its directories",
            }
        )
    return incidents


_OUT_OF_MEMORY = (
    "MemoryError",
    "std::bad_alloc",
    "Cannot allocate memory",
    "can't allocate memory",
    "out of memory",
)
_OUT_OF_SPACE = ("File too large", "No space left on device")


def _failure_in_its_own_words(run: SolutionRun) -> SolutionFailure | None:
    """A limit that a library ran into before the supervisor saw it."""

    last_lines = run.stderr[-4000:]
    if any(text in last_lines for text in _OUT_OF_MEMORY):
        return _memory_failure()
    if any(text in last_lines for text in _OUT_OF_SPACE):
        return _disk_failure()
    return None


def _raise_for_result(result: dict[str, Any], run: SolutionRun) -> None:
    state = result.get("state")
    if state == "timeout":
        raise SolutionFailure(
            "timeout",
            "SOLUTION_TIMEOUT",
            f"The solution ran longer than {settings.SOLUTION_TIMEOUT_SECONDS} seconds",
            limit_seconds=settings.SOLUTION_TIMEOUT_SECONDS,
        )
    if state == "memory_limit":
        raise _memory_failure()
    if state == "disk_limit":
        raise _disk_failure()
    if state == "disk_pressure":
        raise SandboxFailure("The disk filled up while the solution was running")
    if state == "left_running":
        raise SolutionFailure(
            "solution_error",
            "BACKGROUND_PROCESSES",
            "The script ended, but processes it had started kept running",
        )

    if any(incident["code"] == "NETWORK_ACCESS" for incident in run.incidents) and (
        state == "signaled" or run.exit_code
    ):
        raise SolutionFailure(
            "solution_error",
            "NETWORK_ACCESS",
            "The solution tried to use the network, which is not available",
        )
    if state == "signaled":
        number = int(result.get("signal") or 0)
        if number == signal.SIGKILL:
            # Nobody here sent it, so the kernel did, for memory.
            raise _memory_failure()
        if number == signal.SIGXFSZ:
            raise _disk_failure()
        failure = _failure_in_its_own_words(run)
        if failure:
            raise failure
        raise SolutionFailure(
            "solution_error",
            "SIGNAL",
            f"The solution was ended by signal {number}",
            signal=_signal_name(number),
        )
    if state != "exited":
        raise SandboxFailure(f"Unexpected state of a solution run: {state}")
    if run.exit_code != 0:
        if run.exit_code == 128 + signal.SIGXFSZ:
            raise _disk_failure()
        failure = _failure_in_its_own_words(run)
        if failure:
            raise failure
        raise SolutionFailure(
            "solution_error",
            "EXIT_CODE",
            f"The solution ended with exit code {run.exit_code}",
            exit_code=run.exit_code,
        )


def _signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return str(number)


def _memory_failure() -> SolutionFailure:
    return SolutionFailure(
        "resource_limit",
        "MEMORY_LIMIT",
        f"The solution used more than {settings.SOLUTION_MEMORY_LIMIT_MB} MB of memory",
        limit_mb=settings.SOLUTION_MEMORY_LIMIT_MB,
    )


def _disk_failure() -> SolutionFailure:
    return SolutionFailure(
        "resource_limit",
        "DISK_LIMIT",
        f"The solution wrote more than {settings.SOLUTION_DISK_LIMIT_MB} MB or"
        f" {settings.SOLUTION_MAX_FILES} files",
        limit_mb=settings.SOLUTION_DISK_LIMIT_MB,
        limit_files=settings.SOLUTION_MAX_FILES,
    )


def collect_output(work: Path, output: PurePosixPath) -> bytes:
    """Read the declared output: a regular file of this run, reached without any link.

    The solution controlled this directory until a moment ago, so no component of the
    path is followed if it is a link, and the opened file is checked, not its name.
    """

    missing = SolutionFailure(
        "solution_error",
        "OUTPUT_MISSING",
        f"The solution did not write its declared output {output}",
        output=str(output),
    )
    not_regular = SolutionFailure(
        "solution_error",
        "OUTPUT_NOT_A_FILE",
        f"The declared output {output} is not an ordinary file",
        output=str(output),
    )

    directory = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for part in output.parts[:-1]:
            inner = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=directory,
            )
            os.close(directory)
            directory = inner
        # Non-blocking, so that a named pipe cannot hold the service.
        descriptor = os.open(
            output.name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
            dir_fd=directory,
        )
    except FileNotFoundError:
        raise missing from None
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR, errno.ENXIO, errno.EACCES}:
            raise not_regular from exc
        raise
    finally:
        os.close(directory)

    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
            raise not_regular
        if status.st_size == 0:
            raise SolutionFailure(
                "solution_error",
                "OUTPUT_EMPTY",
                f"The declared output {output} is empty",
                output=str(output),
            )
        limit = settings.get_max_prediction_size_bytes()
        if status.st_size > limit:
            raise SolutionFailure(
                "invalid_submission",
                "OUTPUT_TOO_LARGE",
                f"The declared output {output} is larger than a submission may be",
                output=str(output),
                limit_mb=settings.MAX_PREDICTION_SIZE_MB,
            )
        with open(descriptor, "rb", closefd=False) as file:
            return file.read()
    finally:
        os.close(descriptor)


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()
