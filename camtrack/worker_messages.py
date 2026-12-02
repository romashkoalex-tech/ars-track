"""Pass translated application errors across the isolated depth and matte runtimes."""

import json
import traceback

from .i18n import Message
from .translations import ENGLISH


_PREFIX = "ARS_WORKER_ERROR "


def run_worker(operation, manifest):
    try:
        operation(manifest)
    except (ValueError, RuntimeError, OSError) as exc:
        if not exc.args or not isinstance(exc.args[0], Message):
            raise
        message = exc.args[0]
        traceback.print_exc()
        print(_PREFIX + json.dumps([message.source, *message.values], default=str), flush=True)
        raise SystemExit(1) from None


def worker_error(line):
    if not line.startswith(_PREFIX):
        return None
    try:
        source, *values = json.loads(line[len(_PREFIX):])
        if source in ENGLISH:
            return Message(source, *values)
    except (TypeError, ValueError, IndexError, KeyError):
        pass
    return None
