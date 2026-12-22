"""
protocol.py – a guard on the test sets (ported from ASF-S@20147c2:afcprune/afcprune/protocol.py).

Method development sees only each task's train and validation splits. A task's test split can be read only
inside `with allow_test(reason):`, and every access is appended to <log_dir>/test_access.jsonl (time, reason,
split, caller), so the number of looks at the test data is auditable.
"""

import contextlib
import json
import time
import traceback
from pathlib import Path

_ALLOWED: list = []
_LOG_DIR = [Path("outputs")]


class TestAccessError(RuntimeError):
    __test__ = False          # not a pytest test class


def set_log_dir(path):
    _LOG_DIR[0] = Path(path)


@contextlib.contextmanager
def allow_test(reason: str):
    if not reason:
        raise ValueError("allow_test needs a reason")
    _ALLOWED.append(reason)
    try:
        yield
    finally:
        _ALLOWED.pop()


def guarded(what, value):
    """Return `value` if test access is allowed (and log it), else raise TestAccessError."""
    if not _ALLOWED:
        raise TestAccessError(f"{what} is test data; wrap the access in protocol.allow_test(reason)")
    log_dir = _LOG_DIR[0]
    log_dir.mkdir(parents=True, exist_ok=True)
    caller = traceback.extract_stack(limit=4)[0]
    rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), reason=_ALLOWED[-1], split=what,
               caller=f"{Path(caller.filename).name}:{caller.lineno}")
    with open(log_dir / "test_access.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return value
