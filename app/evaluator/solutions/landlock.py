"""Unprivileged file access control for solution processes (Linux Landlock).

A solution is an ordinary program: Python with any library, or a Bash script with its own
children. Python-level guards cannot contain that, so the kernel decides which files the
whole process tree may open. Landlock needs no privileges and no mount namespace, works
inside an unprivileged container, and cannot be undone once applied.
"""

from __future__ import annotations

import ctypes
import os
import stat
import sys
from typing import Iterable

_SYS_CREATE_RULESET = 444
_SYS_ADD_RULE = 445
_SYS_RESTRICT_SELF = 446

_CREATE_RULESET_VERSION = 1
_RULE_PATH_BENEATH = 1

_EXECUTE = 1 << 0
_WRITE_FILE = 1 << 1
_READ_FILE = 1 << 2
_READ_DIR = 1 << 3
_REMOVE_DIR = 1 << 4
_REMOVE_FILE = 1 << 5
_MAKE_CHAR = 1 << 6
_MAKE_DIR = 1 << 7
_MAKE_REG = 1 << 8
_MAKE_SOCK = 1 << 9
_MAKE_FIFO = 1 << 10
_MAKE_BLOCK = 1 << 11
_MAKE_SYM = 1 << 12
_REFER = 1 << 13
_TRUNCATE = 1 << 14
_IOCTL_DEV = 1 << 15

# The rights each kernel interface version can control. A right the kernel does not know
# is left out, because asking for it is an error.
_RIGHTS_BY_ABI = {
    1: (1 << 13) - 1,
    2: _REFER,
    3: _TRUNCATE,
    5: _IOCTL_DEV,
}
_NETWORK_RIGHTS = (1 << 0) | (1 << 1)  # bind and connect over TCP, since version 4
_SCOPES = (1 << 0) | (1 << 1)  # abstract sockets and signals, since version 6

_READ = _READ_FILE | _READ_DIR
_READ_EXECUTE = _READ | _EXECUTE
_READ_WRITE = (
    _READ_EXECUTE
    | _WRITE_FILE
    | _REMOVE_DIR
    | _REMOVE_FILE
    | _MAKE_DIR
    | _MAKE_REG
    | _MAKE_FIFO
    | _MAKE_SYM
    | _REFER
    | _TRUNCATE
)
_FILE_RIGHTS = _EXECUTE | _WRITE_FILE | _READ_FILE | _TRUNCATE | _IOCTL_DEV


class LandlockUnavailable(RuntimeError):
    """The kernel does not offer Landlock, so solutions cannot be isolated."""


class _RulesetAttributes(ctypes.Structure):
    _fields_ = [
        ("handled_access_fs", ctypes.c_uint64),
        ("handled_access_net", ctypes.c_uint64),
        ("scoped", ctypes.c_uint64),
    ]


class _PathBeneathAttributes(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _syscall(number: int, *arguments) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(ctypes.c_long(number), *arguments)
    if result < 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number))
    return result


def abi_version() -> int:
    """The kernel's Landlock interface version, or 0 when it is missing or disabled."""

    if not sys.platform.startswith("linux"):
        return 0
    try:
        return int(
            _syscall(
                _SYS_CREATE_RULESET,
                None,
                ctypes.c_size_t(0),
                ctypes.c_uint32(_CREATE_RULESET_VERSION),
            )
        )
    except OSError:
        return 0


def restrict_filesystem(
    *,
    read_only: Iterable[str],
    executable: Iterable[str],
    writable: Iterable[str],
    devices: Iterable[str] = (),
) -> int:
    """Confine this process, and everything it starts, to the given paths.

    Paths that do not exist are skipped; everything that is not listed is out of reach.
    The caller must have set no-new-privileges first. Returns the interface version used.
    """

    abi = abi_version()
    if abi < 1:
        raise LandlockUnavailable(
            "This kernel does not offer Landlock, which the solution sandbox needs"
        )

    handled = 0
    for version, rights in _RIGHTS_BY_ABI.items():
        if abi >= version:
            handled |= rights
    attributes = _RulesetAttributes(
        handled, _NETWORK_RIGHTS if abi >= 4 else 0, _SCOPES if abi >= 6 else 0
    )
    # Older kernels reject trailing fields they do not know unless the size leaves them out.
    size = 24 if abi >= 6 else 16 if abi >= 4 else 8

    ruleset = _syscall(
        _SYS_CREATE_RULESET,
        ctypes.byref(attributes),
        ctypes.c_size_t(size),
        ctypes.c_uint32(0),
    )
    try:
        for paths, rights in (
            (executable, _READ_EXECUTE),
            (read_only, _READ),
            (writable, _READ_WRITE),
            (devices, _READ_FILE | _WRITE_FILE),
        ):
            for path in paths:
                _allow(ruleset, path, rights & handled)
        _syscall(_SYS_RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint32(0))
    finally:
        os.close(ruleset)
    return abi


def _allow(ruleset: int, path: str, rights: int) -> None:
    try:
        descriptor = os.open(path, os.O_PATH | os.O_CLOEXEC)
    except FileNotFoundError:
        return
    try:
        if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
            rights &= _FILE_RIGHTS
        rule = _PathBeneathAttributes(rights, descriptor)
        _syscall(
            _SYS_ADD_RULE,
            ctypes.c_int(ruleset),
            ctypes.c_int(_RULE_PATH_BENEATH),
            ctypes.byref(rule),
            ctypes.c_uint32(0),
        )
    finally:
        os.close(descriptor)
