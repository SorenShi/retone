"""Ctrl-C, `kill` (SIGTERM) and a closed terminal (SIGHUP) while a robot may be connected.

The FIRST of these signals becomes a KeyboardInterrupt in the control loop: the runner sends the stop command,
saves the trial log, and the command line then exits without asking anything more.  Every later signal is only
recorded: a second Ctrl-C must not interrupt the stop command or the writing of the log.  A signal that arrives
while a log is being written is deferred the same way (the program exits once the log is on disk).  At exit every
robot connection of the process is stopped once more (deployment.close_backends).
"""
from __future__ import annotations

import contextlib
import signal

requested: str | None = None      # name of the first signal received, None while none was
_deferred = 0                     # > 0 while a trial log is being written


def _handler(signum, _frame):
    global requested
    first = requested is None
    if first:
        requested = signal.Signals(signum).name
    if first and _deferred == 0:
        raise KeyboardInterrupt(requested)


def install() -> None:
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _handler)


@contextlib.contextmanager
def deferred():
    """No KeyboardInterrupt from a signal inside this block (it is recorded in `requested` instead)."""
    global _deferred
    _deferred += 1
    try:
        yield
    finally:
        _deferred -= 1
