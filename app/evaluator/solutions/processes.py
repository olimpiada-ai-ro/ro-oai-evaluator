"""The processes of a solution, as the kernel lists them.

A solution is everything in the session of its supervisor. Nothing can leave a session
without the system call that the sandbox refuses.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class SessionProcess:
    pid: int
    parent: int
    #: False for one that has ended and waits for its parent to take notice.
    is_alive: bool
    resident_pages: int


def processes_of_session(session: int) -> list[SessionProcess]:
    processes = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(
                f"/proc/{entry}/stat", encoding="utf-8", errors="replace"
            ) as description:
                # The name in parentheses may itself contain spaces and parentheses.
                fields = description.read().rpartition(")")[2].split()
        except OSError:
            continue
        if not fields or int(fields[3]) != session:
            continue
        # The state is that of the first thread, and the others may go on without it.
        has_ended = fields[0] in {"Z", "X"} and int(fields[17]) < 2
        processes.append(
            SessionProcess(
                pid=int(entry),
                parent=int(fields[1]),
                is_alive=not has_ended,
                resident_pages=int(fields[21]),
            )
        )
    return processes
