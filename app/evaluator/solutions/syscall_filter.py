"""The syscall filter of the solution sandbox.

Built with libseccomp through ctypes, so it needs no extra Python dependency and resolves
syscall names for whatever architecture the image runs on. Custom evaluators have their
own, stricter process (``custom_evaluator_worker``); solutions are ordinary programs, so
everything that contains them has to be enforced by the kernel.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import errno
import os
import sys
from typing import Iterable, NamedTuple, Sequence

ACTION_ALLOW = 0x7FFF0000
ACTION_KILL_PROCESS = 0x80000000
ACTION_DENY = 0x00050000 | errno.EPERM
ACTION_UNKNOWN = 0x00050000 | errno.ENOSYS

COMPARE_NOT_EQUAL = 1
COMPARE_LESS = 2
COMPARE_EQUAL = 4
COMPARE_GREATER = 6
COMPARE_MASKED = 7

#: The kernel reads most arguments as 32 bits and ignores the rest of the register.
LOWER_HALF = 0xFFFFFFFF

_PR_SET_NO_NEW_PRIVS = 38


class ArgumentRule(NamedTuple):
    """One rule that applies to a syscall only when one argument matches.

    With ``COMPARE_MASKED`` the value is a mask, and what is left of the argument has to
    equal ``masked_value``.
    """

    syscall: str
    argument: int
    comparison: int
    value: int
    action: int = ACTION_DENY
    masked_value: int = 0


class _ArgumentComparison(ctypes.Structure):
    _fields_ = [
        ("arg", ctypes.c_uint),
        ("op", ctypes.c_int),
        ("datum_a", ctypes.c_uint64),
        ("datum_b", ctypes.c_uint64),
    ]


def _load_libseccomp() -> ctypes.CDLL:
    library_name = ctypes.util.find_library("seccomp") or "libseccomp.so.2"
    try:
        library = ctypes.CDLL(library_name, use_errno=True)
    except OSError as exc:
        raise RuntimeError("libseccomp is required to run untrusted code") from exc

    library.seccomp_init.argtypes = [ctypes.c_uint32]
    library.seccomp_init.restype = ctypes.c_void_p
    library.seccomp_release.argtypes = [ctypes.c_void_p]
    library.seccomp_release.restype = None
    library.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    library.seccomp_syscall_resolve_name.restype = ctypes.c_int
    library.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.POINTER(_ArgumentComparison),
    ]
    library.seccomp_rule_add_array.restype = ctypes.c_int
    library.seccomp_load.argtypes = [ctypes.c_void_p]
    library.seccomp_load.restype = ctypes.c_int
    return library


def set_no_new_privileges() -> None:
    """Irrevocably give up gaining privileges through execve."""

    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
    ]
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        error_number = ctypes.get_errno()
        raise RuntimeError(
            f"Could not enable no-new-privileges: {os.strerror(error_number)}"
        )


def install_syscall_filter(
    blocked: Iterable[str],
    *,
    required: Iterable[str],
    argument_rules: Sequence[ArgumentRule] = (),
) -> None:
    """Block syscalls for this process and everything it starts. Fails closed.

    ``blocked`` syscalls always fail with EPERM. ``required`` names the ones whose
    absence means the sandbox is broken: a syscall this kernel does not know is skipped
    only when it is not required.
    """

    if not sys.platform.startswith("linux"):
        raise RuntimeError("The solution sandbox needs Linux")

    seccomp = _load_libseccomp()
    set_no_new_privileges()

    context = seccomp.seccomp_init(ACTION_ALLOW)
    if not context:
        raise RuntimeError("Could not initialize the syscall filter")

    installed: set[str] = set()
    try:
        for name in sorted(set(blocked)):
            number = seccomp.seccomp_syscall_resolve_name(name.encode("ascii"))
            if number < 0:
                continue
            if seccomp.seccomp_rule_add_array(context, ACTION_DENY, number, 0, None):
                raise RuntimeError(f"Could not restrict the syscall {name}")
            installed.add(name)

        for rule in argument_rules:
            number = seccomp.seccomp_syscall_resolve_name(rule.syscall.encode("ascii"))
            if number < 0:
                continue
            comparison = _ArgumentComparison(
                rule.argument, rule.comparison, rule.value, rule.masked_value
            )
            if seccomp.seccomp_rule_add_array(
                context, rule.action, number, 1, ctypes.byref(comparison)
            ):
                raise RuntimeError(f"Could not restrict the syscall {rule.syscall}")
            installed.add(rule.syscall)

        missing = set(required).difference(installed)
        if missing:
            raise RuntimeError(
                "The syscall filter is incomplete: " + ", ".join(sorted(missing))
            )

        if seccomp.seccomp_load(context) != 0:
            error_number = ctypes.get_errno()
            raise RuntimeError(
                f"Could not load the syscall filter: {os.strerror(error_number)}"
            )
    finally:
        seccomp.seccomp_release(context)
