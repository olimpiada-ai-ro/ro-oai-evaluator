"""Starts one solution inside the kernel sandbox and stays with it until it is over.

Run as a script, in a fresh isolated interpreter. It reads what to run from its standard
input and writes what happened to the descriptor given as its argument. Neither is on disk,
so a solution that fills the disk or changes permissions cannot hide its result.

The supervisor is the parent of the solution and adopts whatever the solution leaves
behind, so when it reports a result no process of that solution is left. Only then may the
service open the output or download the ground truth.
"""

from __future__ import annotations

import ctypes
import json
import os
import resource
import signal
import stat
import sys
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.evaluator.solutions.processes import SessionProcess

_PR_SET_PDEATHSIG = 1
_PR_SET_CHILD_SUBREAPER = 36

_AF_UNIX = 1
_AF_INET = 2
_AF_INET6 = 10
_SOCK_STREAM = 1
_SOCK_TYPE_MASK = 0xF

# Ways to have the kernel send a signal when something happens on a descriptor.
_F_SETOWN = 8
_F_SETOWN_EX = 15
_FIOSETOWN = 0x8901
_SIOCSPGRP = 0x8902

_POLL_SECONDS = 0.05
_DISK_CHECK_SECONDS = 0.25
_REAP_SECONDS = 10.0

_MEGABYTE = 1024 * 1024

# A solution needs none of these. The kernel refuses them for the interpreter and for
# everything it starts, whatever language that is written in.
_BLOCKED_SYSCALLS = {
    # Reaching or offering a socket. Creating one is handled by the argument rules below.
    "connect",
    "bind",
    "listen",
    "accept",
    "accept4",
    # Reaching into other processes, above all the service that runs as the same user.
    "ptrace",
    "process_vm_readv",
    "process_vm_writev",
    "process_madvise",
    "process_mrelease",
    "pidfd_open",
    "pidfd_getfd",
    "pidfd_send_signal",
    "rt_sigqueueinfo",
    "rt_tgsigqueueinfo",
    "kcmp",
    "move_pages",
    "migrate_pages",
    # Leaving the session, which is how the whole job is measured and ended.
    "setsid",
    # Mounts, namespaces and opening files behind the access rules' back.
    "mount",
    "umount2",
    "pivot_root",
    "chroot",
    "setns",
    "unshare",
    "open_tree",
    "move_mount",
    "fsopen",
    "fsconfig",
    "fsmount",
    "fspick",
    "mount_setattr",
    "name_to_handle_at",
    "open_by_handle_at",
    # Kernel objects that outlive the job or are shared with other processes.
    "shmget",
    "semget",
    "msgget",
    "mq_open",
    "keyctl",
    "add_key",
    "request_key",
    # Large kernel surfaces.
    "bpf",
    "perf_event_open",
    "userfaultfd",
    "io_uring_setup",
    "io_uring_enter",
    "io_uring_register",
}

# Only since its sixth version does Landlock keep signals inside the job. Before that a
# solution cannot send any, not even to its own children.
_SIGNALS = {"kill", "tkill", "tgkill"}

# System files that numerical libraries read to count processors and memory.
_SYSTEM_INFORMATION = (
    "/proc/cpuinfo",
    "/proc/meminfo",
    "/proc/stat",
    "/proc/loadavg",
    "/proc/filesystems",
    "/sys/devices/system",
    "/sys/fs/cgroup",
    "/etc",
)
_DEVICES = (
    "/dev/null",
    "/dev/zero",
    "/dev/full",
    "/dev/random",
    "/dev/urandom",
)


def _prctl(option: int, value: int) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(option, value, 0, 0, 0) != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number))


def _runtime_roots() -> list[str]:
    """The interpreter, its packages and the system's programs and libraries."""

    roots = {sys.prefix, sys.base_prefix, sys.exec_prefix}
    return [*sorted(roots), "/usr", "/bin", "/sbin", "/lib", "/lib64"]


def _limit(name: str, value: int) -> None:
    kind = getattr(resource, name)
    _, hard = resource.getrlimit(kind)
    if hard != resource.RLIM_INFINITY:
        value = min(value, hard)
    resource.setrlimit(kind, (value, value))


def _apply_resource_limits(spec: dict[str, Any]) -> None:
    _limit("RLIMIT_CORE", 0)
    _limit("RLIMIT_NOFILE", 1024)
    _limit("RLIMIT_NPROC", int(spec["max_processes"]))
    _limit("RLIMIT_FSIZE", int(spec["disk_limit_mb"]) * _MEGABYTE)
    # A little above what the job may really use: reserved but untouched memory is normal
    # for numerical libraries, and one process must not outrun the checks in between.
    _limit("RLIMIT_AS", (int(spec["memory_limit_mb"]) + 512) * _MEGABYTE)


def _syscall_arguments(landlock_version: int) -> list[Any]:
    from app.evaluator.solutions.syscall_filter import (
        ACTION_KILL_PROCESS,
        ACTION_UNKNOWN,
        COMPARE_EQUAL,
        COMPARE_GREATER,
        COMPARE_LESS,
        COMPARE_MASKED,
        COMPARE_NOT_EQUAL,
        LOWER_HALF,
        ArgumentRule,
    )

    # An internet socket ends the process, so an attempt to use the network always shows
    # in the report. Other families only fail: the C library probes local services that
    # way in ordinary calls such as looking up the user's name.
    rules = [
        ArgumentRule("socket", 0, COMPARE_EQUAL, family, ACTION_KILL_PROCESS)
        for family in (_AF_INET, _AF_INET6)
    ]
    rules.append(ArgumentRule("socket", 0, COMPARE_LESS, _AF_INET))
    rules.extend(
        ArgumentRule("socket", 0, COMPARE_EQUAL, family)
        for family in range(_AF_INET + 1, _AF_INET6)
    )
    rules.append(ArgumentRule("socket", 0, COMPARE_GREATER, _AF_INET6))
    # Two connected ends without a name, which asyncio and pipes of multiprocessing use.
    # Only streams: the ends of other kinds could also send to somebody else.
    rules.append(ArgumentRule("socketpair", 0, COMPARE_NOT_EQUAL, _AF_UNIX))
    rules.extend(
        ArgumentRule(
            "socketpair", 1, COMPARE_MASKED, _SOCK_TYPE_MASK, masked_value=kind
        )
        for kind in range(_SOCK_TYPE_MASK + 1)
        if kind != _SOCK_STREAM
    )
    # A process may lower its own limits and priorities, not another process's. Zero is
    # the caller, except where it stands for everything the user runs.
    rules.extend(
        ArgumentRule(name, 0, COMPARE_NOT_EQUAL, 0)
        for name in (
            "prlimit64",
            "sched_setaffinity",
            "sched_setattr",
            "sched_setparam",
            "sched_setscheduler",
            "setpriority",
        )
    )
    rules.append(ArgumentRule("setpriority", 1, COMPARE_NOT_EQUAL, 0))
    rules.append(ArgumentRule("ioprio_set", 0, COMPARE_NOT_EQUAL, 1))
    rules.append(ArgumentRule("ioprio_set", 1, COMPARE_NOT_EQUAL, 0))
    # A descriptor that reports its events to another process sends that one a signal.
    rules.extend(
        ArgumentRule(name, 1, COMPARE_MASKED, LOWER_HALF, masked_value=command)
        for name, command in (
            ("fcntl", _F_SETOWN),
            ("fcntl", _F_SETOWN_EX),
            ("ioctl", _FIOSETOWN),
            ("ioctl", _SIOCSPGRP),
        )
    )
    if landlock_version < 3:
        # These ask to empty a file without asking to write to it, which older kernels do
        # not hold to the access rules.
        mode = os.O_ACCMODE | os.O_TRUNC
        rules.extend(
            ArgumentRule(name, argument, COMPARE_MASKED, mode, masked_value=mode)
            for name, argument in (("open", 1), ("openat", 2))
        )
        # Its flags are out of sight. Programs go on with the older one when it is missing.
        rules.append(ArgumentRule("openat2", 3, COMPARE_NOT_EQUAL, 0, ACTION_UNKNOWN))
    return rules


def _blocked_syscalls(landlock_version: int) -> set[str]:
    blocked = set(_BLOCKED_SYSCALLS)
    if landlock_version < 6:
        blocked |= _SIGNALS
    if landlock_version < 3:
        # Emptying a file by its name is not held to the access rules either. A program
        # can still shorten the files it has open.
        blocked.add("truncate")
    return blocked


def _prefer_for_killing() -> None:
    """When the container runs out of memory, it has to be the solution that goes."""

    with open("/proc/self/oom_score_adj", "w", encoding="ascii") as score:
        score.write("1000")


def _become_solution(spec: dict[str, Any], supervisor_pid: int) -> None:
    """Everything between fork and exec. Nothing is started if any step fails."""

    from app.evaluator.solutions.landlock import restrict_filesystem
    from app.evaluator.solutions.syscall_filter import (
        install_syscall_filter,
        set_no_new_privileges,
    )

    os.setpgid(0, 0)
    _prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
    if os.getppid() != supervisor_pid:
        raise RuntimeError("The supervisor ended before the solution started")

    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)
    os.close(nothing)
    os.umask(0o077)
    os.chdir(spec["workspace"])
    _prefer_for_killing()
    _apply_resource_limits(spec)
    set_no_new_privileges()
    landlock_version = restrict_filesystem(
        executable=_runtime_roots(),
        read_only=_SYSTEM_INFORMATION,
        writable=[spec["workspace"]],
        devices=_DEVICES,
    )
    install_syscall_filter(
        _blocked_syscalls(landlock_version),
        required={
            "socket",
            "socketpair",
            "connect",
            "ptrace",
            "setsid",
            "fcntl",
            "ioctl",
            "sched_setaffinity",
        },
        argument_rules=_syscall_arguments(landlock_version),
    )
    # Python ignores these, and whatever it starts would inherit that: the left side of
    # "yes | head" has to end when nobody reads any more.
    for number in (signal.SIGPIPE, signal.SIGXFSZ):
        signal.signal(number, signal.SIG_DFL)
    os.execve(spec["command"][0], spec["command"], spec["environment"])


def _job_processes() -> list[SessionProcess]:
    """Every live process of the job: the session of this process, without itself."""

    from app.evaluator.solutions.processes import processes_of_session

    own = os.getpid()
    return [
        process
        for process in processes_of_session(os.getsid(0))
        if process.is_alive and process.pid != own
    ]


def _memory_bytes(limit: int) -> int:
    """Memory the job uses. Pages shared after a fork are counted once."""

    page = os.sysconf("SC_PAGE_SIZE")
    processes = _job_processes()
    resident = sum(process.resident_pages for process in processes) * page
    if resident <= limit or len(processes) < 2:
        return resident

    proportional = 0
    for process in processes:
        try:
            with open(f"/proc/{process.pid}/smaps_rollup", encoding="utf-8") as rollup:
                for line in rollup:
                    if line.startswith("Pss:"):
                        proportional += int(line.split()[1]) * 1024
                        break
        except (OSError, ValueError):
            proportional += process.resident_pages * page
    return proportional


def _container_memory() -> int | None:
    """Memory of the whole container that is not a copy of something on the disk.

    Some memory belongs to no process that could be measured: files that exist only in
    memory, for example. The container's own count has all of it.
    """

    for path, names in (
        ("/sys/fs/cgroup/memory.stat", {"anon", "shmem"}),
        ("/sys/fs/cgroup/memory/memory.stat", {"total_rss", "total_shmem"}),
    ):
        try:
            with open(path, encoding="ascii") as statistics:
                values = [line.split() for line in statistics]
        except OSError:
            continue
        return sum(int(value[1]) for value in values if value[0] in names)
    return None


class _Memory:
    """What the job uses, by its processes and by how much the container grew."""

    #: The service next to the job needs some too while it waits.
    _ROOM_FOR_THE_SERVICE = 256 * _MEGABYTE

    def __init__(self, limit: int):
        self._limit = limit
        self._container_before = _container_memory()
        self.peak = 0

    def is_exceeded(self) -> bool:
        used = _memory_bytes(self._limit)
        container = _container_memory()
        if container is not None and self._container_before is not None:
            growth = container - self._container_before
            used = max(used, growth - self._ROOM_FOR_THE_SERVICE)
        self.peak = max(self.peak, used)
        return used > self._limit


class _Disk:
    """What the job wrote, without trusting what it lets others see.

    The free space tells cheaply when something wrote a lot. Looking at the files then
    tells whether it was the job: the disk may belong to other containers too.
    """

    def __init__(
        self, workspace: str, limit: int, max_files: int, inputs: tuple[int, int]
    ):
        # Kept open, because a solution can lock the directories above its own.
        self._directory = os.open(
            workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
        )
        self._limit = limit
        self._max_files = max_files
        self._input_size, self._input_files = inputs
        self._before = os.fstatvfs(self._directory)
        self._next_look = time.monotonic()

    def close(self) -> None:
        os.close(self._directory)

    def problem(self, *, at_once: bool = False) -> str | None:
        now = time.monotonic()
        if now < self._next_look and not at_once:
            return None
        self._next_look = now + _DISK_CHECK_SECONDS
        status = os.fstatvfs(self._directory)
        size = (self._before.f_bavail - status.f_bavail) * status.f_frsize
        files = (status.f_files - status.f_ffree) - (
            self._before.f_files - self._before.f_ffree
        )
        if size <= self._limit and files <= self._max_files:
            return None
        own_size, own_files = self._own_use()
        if own_size > self._limit or own_files > self._max_files:
            return "disk_limit"
        if size > 2 * self._limit + 256 * _MEGABYTE or files > 2 * self._max_files:
            # Hidden from here, or somebody else's. Either way the node is at stake.
            return "disk_pressure"
        # Looking at many files takes a while, so not all the time.
        self._next_look = now + max(_DISK_CHECK_SECONDS, 10 * (time.monotonic() - now))
        return None

    def _own_use(self) -> tuple[int, int]:
        """Bytes and files of the job. What it locked is missing; see ``problem``."""

        size = -self._input_size
        files = -self._input_files
        # One by one and not by recursion: directories can be nested without end.
        pending = ["."]
        while pending and files <= self._max_files:
            path = pending.pop()
            try:
                descriptor = os.open(
                    path,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                    dir_fd=self._directory,
                )
            except OSError:
                continue
            try:
                with os.scandir(descriptor) as entries:
                    for entry in entries:
                        files += 1
                        try:
                            status = entry.stat(follow_symlinks=False)
                        except OSError:
                            continue
                        if stat.S_ISDIR(status.st_mode):
                            pending.append(f"{path}/{entry.name}")
                        else:
                            size += status.st_blocks * 512
            except OSError:
                continue
            finally:
                os.close(descriptor)
        return size + self._deleted_files(), files

    def _deleted_files(self) -> int:
        """Files without a name stay on the disk for as long as somebody has them open."""

        found = {}
        for process in _job_processes():
            directory = f"/proc/{process.pid}/fd"
            try:
                descriptors = os.listdir(directory)
            except OSError:
                continue
            for descriptor in descriptors:
                try:
                    status = os.stat(f"{directory}/{descriptor}")
                except OSError:
                    continue
                if stat.S_ISREG(status.st_mode) and status.st_nlink == 0:
                    found[status.st_dev, status.st_ino] = status.st_blocks * 512
        return sum(found.values())


def _end_job() -> None:
    """Kill and collect what is left of the job."""

    deadline = time.monotonic() + _REAP_SECONDS
    while True:
        for process in _job_processes():
            try:
                # First no more children, or it could have some faster than they are found.
                resource.prlimit(process.pid, resource.RLIMIT_NPROC, (0, 0))
                os.kill(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                continue
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        except ChildProcessError:
            return
        if time.monotonic() > deadline:
            raise RuntimeError("A process of the solution could not be ended")
        time.sleep(0.02)


def _supervise(child: int, spec: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    deadline = started + float(spec["timeout_seconds"])
    memory = _Memory(int(spec["memory_limit_mb"]) * _MEGABYTE)
    disk = _Disk(
        spec["workspace"],
        int(spec["disk_limit_mb"]) * _MEGABYTE,
        int(spec["max_files"]),
        (int(spec["input_bytes"]), int(spec["input_files"])),
    )
    status = None
    stopped_for = None
    try:
        while stopped_for is None:
            try:
                pid, value = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                # The script and everything it started have ended.
                break
            if pid:
                if pid == child:
                    status = value
                    # The others may finish what they are at, such as the last part of a
                    # Bash pipeline, but not stay.
                    deadline = min(
                        deadline,
                        time.monotonic() + float(spec["last_processes_seconds"]),
                    )
                continue

            if time.monotonic() > deadline:
                stopped_for = "timeout" if status is None else "left_running"
            elif memory.is_exceeded():
                # Where the workspace is in memory, files look like this too.
                stopped_for = disk.problem(at_once=True) or "memory_limit"
            else:
                stopped_for = disk.problem()
            if stopped_for is None:
                time.sleep(_POLL_SECONDS)
    finally:
        # Also when something above failed: no process of the job may outlive this one.
        duration_ms = int((time.monotonic() - started) * 1000)
        _end_job()
        disk.close()

    result: dict[str, Any] = {
        "duration_ms": duration_ms,
        "peak_memory_mb": round(memory.peak / _MEGABYTE),
    }
    if stopped_for:
        result["state"] = stopped_for
    elif os.WIFSIGNALED(status):
        result["state"] = "signaled"
        result["signal"] = os.WTERMSIG(status)
    else:
        result["state"] = "exited"
        result["exit_code"] = os.WEXITSTATUS(status)
    return result


def run(spec: dict[str, Any]) -> dict[str, Any]:
    supervisor_pid = os.getpid()
    if os.getsid(0) != supervisor_pid:
        # Whatever else is in its session would be taken for the solution and ended.
        raise RuntimeError("The supervisor has to be started in a session of its own")
    _prctl(_PR_SET_CHILD_SUBREAPER, 1)
    error_reader, error_writer = os.pipe2(os.O_CLOEXEC)

    child = os.fork()
    if child == 0:
        try:
            os.close(error_reader)
            _become_solution(spec, supervisor_pid)
        except BaseException as exc:  # noqa: BLE001 - reported, never swallowed
            message = f"{type(exc).__name__}: {exc}"
            os.write(error_writer, message.encode("utf-8", "replace")[:2000])
        finally:
            os._exit(125)

    os.close(error_writer)
    try:
        # The same call the child makes, so the group exists whichever runs first.
        os.setpgid(child, child)
    except (PermissionError, ProcessLookupError):
        pass

    # The pipe closes by itself when exec succeeds.
    with os.fdopen(error_reader, "rb") as reader:
        setup_error = reader.read().decode("utf-8", "replace")
    if setup_error:
        _end_job()
        return {"state": "setup_failed", "message": setup_error}
    return _supervise(child, spec)


def main() -> int:
    result_descriptor = int(sys.argv[1])
    # The solution must not inherit it.
    os.set_inheritable(result_descriptor, False)
    spec = json.load(sys.stdin)
    sys.path.insert(0, spec["project_root"])
    try:
        result = run(spec)
    except Exception as exc:  # noqa: BLE001 - the service reads it from the result
        result = {"state": "setup_failed", "message": f"{type(exc).__name__}: {exc}"}
    with os.fdopen(result_descriptor, "w", encoding="utf-8") as writer:
        json.dump(result, writer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
