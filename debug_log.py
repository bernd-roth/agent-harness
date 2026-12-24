"""Opt-in, private JSON Lines tracing for the Continue bridge and Qwen server."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import secrets
import stat
import threading
from time import monotonic


_PRIVATE = (r"(?:(?:proxy[-_])?authorization|(?:set[-_])?cookie|"
            r"(?:x[-_])?api[-_]?key|password|passwd|(?:client[-_])?secret|"
            r"(?:(?:auth|access|refresh|id)[-_]?)?token|private[-_]?key)")
_FIELD = re.compile(_PRIVATE, re.I)
_ASSIGNMENT = re.compile(
    rf"""(?i)((?<![a-z0-9]){_PRIVATE}["']?\s*[:=]\s*)(?:"[^"\r\n]*"|'[^'\r\n]*'|(?:bearer\s+)?[^\s,;}}]+)"""
)
_BEARER = re.compile(r"(?i)\bbearer[ \t]+[^\s,;\"']+")
_MASK = "[redacted]"


class DebugLog:
    """One writer shared by the bridge threads. Each request gets its own clock."""

    def __init__(self, path, credentials, trace, *, max_bytes=10 * 1024 * 1024, backups=3):
        self.path = Path(path)
        self.credentials = tuple(value for value in credentials if value)
        self.trace = trace
        self.max_bytes = max_bytes
        self.backups = backups
        self.lock = threading.Lock()
        self.warned = False

    def _redact(self, value):
        if isinstance(value, dict):
            return {self._redact(k): _MASK if _FIELD.fullmatch(k) else self._redact(v)
                    for k, v in value.items()}
        if isinstance(value, list):
            return [self._redact(item) for item in value]
        if isinstance(value, str):
            for credential in self.credentials:
                value = value.replace(credential, _MASK)
            value = _BEARER.sub("Bearer " + _MASK, value)
            return _ASSIGNMENT.sub(r"\1" + _MASK, value)
        return value

    def _append(self, data):
        folder = self.path.parent
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = folder.lstat()
        if not stat.S_ISDIR(info.st_mode) or (os.name == "posix" and
                (info.st_uid != os.getuid() or info.st_mode & 0o077)):
            raise PermissionError("Expected a private log directory")
        if self.path.is_symlink():
            raise PermissionError("Refusing a symbolic link")
        if self.path.exists():
            info = self.path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise PermissionError("Expected a regular log file")
            if info.st_size and info.st_size + len(data) > self.max_bytes:
                for n in range(self.backups, 0, -1):
                    source = self.path if n == 1 else Path(f"{self.path}.{n - 1}")
                    if source.exists():
                        source.replace(f"{self.path}.{n}")
        flags = os.O_APPEND | os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(self.path, flags, 0o600), "ab") as out:
            if os.name == "posix":
                os.fchmod(out.fileno(), 0o600)
            out.write(data)

    def request(self, request_id=None):
        if not isinstance(request_id, str) or not re.fullmatch("[0-9a-f]{16}", request_id):
            request_id = secrets.token_hex(8)
        start = monotonic()

        def record(event, **fields):
            try:
                entry = {"time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                         "request_id": request_id, "event": event,
                         "elapsed_ms": round((monotonic() - start) * 1000),
                         **self._redact(fields)}
                data = (json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                with self.lock:
                    self._append(data)
                    self.warned = False
            except (OSError, ValueError, TypeError, RecursionError):
                # Never echo the failed record to stderr or interrupt a model request.
                if self.trace and not self.warned:
                    self.warned = True
                    self.trace("Debug log write failed. Check log permissions and disk space.")

        record.request_id = request_id
        return record
