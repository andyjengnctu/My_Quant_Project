from __future__ import annotations

import errno
import hashlib
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import json
import os
import re
import shutil
import tempfile
import time
from uuid import uuid4
from pathlib import Path
from typing import Iterator
from typing import Any


# SHA256 digests are canonical lowercase ASCII hex (never a numeric/date token).
# Both the Research and Trading Market Data artifact paths consume this owner;
# do not accept arbitrary 64-character values as valid digest identities.
_SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}")
_READ_ONLY_CONTENT_OBSERVATION = ContextVar("read_only_content_observation", default=None)


def is_sha256_hex(value: object) -> bool:
    """Whether a value is a complete SHA256 hex digest after legacy normalization."""
    return _SHA256_HEX_RE.fullmatch(str(value or "").strip().lower()) is not None


def require_sha256_hex(
    value: object, *, field: str, error_message: str | None = None
) -> str:
    """Return canonical SHA256 digest; let each domain retain its error wording."""
    text = str(value or "").strip().lower()
    if not _SHA256_HEX_RE.fullmatch(text):
        raise ValueError(error_message if error_message is not None else f"{field} 必須是 SHA256 hex")
    return text


def file_change_signature(path: str | Path) -> tuple[int, int, int, int, int] | tuple[str]:
    """Cheap local invalidation hint, NOT a scientific/content fingerprint.

    Include inode and ctime in addition to mtime/size so normal atomic
    replacements and same-size restored-mtime writes trigger revalidation.
    The owning loader must verify canonical SHA256 on every cache miss.
    """
    try:
        stat = Path(path).stat()
    except FileNotFoundError:
        return ("missing",)
    return (
        int(stat.st_dev), int(stat.st_ino), int(stat.st_size),
        int(stat.st_mtime_ns),
        _windows_file_change_time_ns(path) if os.name == "nt" else int(stat.st_ctime_ns),
    )


@lru_cache(maxsize=1)
def _windows_file_information_api():
    """Windows stat.ctime is creation time; use the actual NTFS ChangeTime."""
    import ctypes
    from ctypes import wintypes

    class FileBasicInfo(ctypes.Structure):
        _fields_ = [
            ("CreationTime", ctypes.c_longlong), ("LastAccessTime", ctypes.c_longlong),
            ("LastWriteTime", ctypes.c_longlong), ("ChangeTime", ctypes.c_longlong),
            ("FileAttributes", wintypes.DWORD),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    query = kernel.GetFileInformationByHandleEx
    query.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    query.restype = wintypes.BOOL
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    return ctypes, FileBasicInfo, create, query, close


def _windows_file_change_time_ns(path: str | Path) -> int:
    ctypes, info_type, create, query, close = _windows_file_information_api()
    # Attribute-only access, allowing concurrent readers/writers/atomic rename.
    handle = create(str(Path(path).resolve()), 0x80, 0x7, None, 3, 0x02000000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        info = info_type()
        if not query(handle, 0, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(info.ChangeTime) * 100
    finally:
        close(handle)


def sqlite_manifest_stat_signature(manifest_path: Path, ledger_path: Path) -> tuple[int, ...]:
    """Local cache hint for an immutable manifest and its SQLite DB/WAL.

    This preserves the publication readers' mtime/size contract. It is not
    a content identity or permission to bypass their verification on a miss.
    """
    manifest_stat = manifest_path.stat()
    ledger_stat = ledger_path.stat()
    signature = [
        int(manifest_stat.st_mtime_ns), int(manifest_stat.st_size),
        int(ledger_stat.st_mtime_ns), int(ledger_stat.st_size),
    ]
    wal_path = Path(f"{ledger_path}-wal")
    if wal_path.is_file():
        wal_stat = wal_path.stat()
        signature.extend((int(wal_stat.st_mtime_ns), int(wal_stat.st_size)))
    else:
        signature.extend((0, 0))
    return tuple(signature)


def compute_file_sha256(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    observation = _READ_ONLY_CONTENT_OBSERVATION.get()
    if observation is None:
        return _read_file_sha256(path, chunk_size=chunk_size)
    revision, digest = _observe_read_only_file(path, observation, chunk_size=chunk_size)
    if revision == ("missing",):
        raise FileNotFoundError(path)
    return digest


class _ObservedFiles(dict):
    denied: Path | None = None


def _observe_read_only_file(path, observation, *, chunk_size=1024 * 1024):
    try:
        return _observe_content(path, observation, chunk_size=chunk_size)
    except PermissionError:
        # Some consumers classify I/O errors as unavailable evidence. Keep the
        # first denial visible to a strict publisher even if a reader recovers.
        if observation.denied is None:
            observation.denied = Path(path)
        raise


def _observe_content(path, observation, *, chunk_size):
    """One race hint per access; the outer view rechecks every actual byte."""
    resolved = Path(path).resolve()
    before = file_change_signature(resolved)
    if before == ("missing",):
        return before, None
    saved = observation.get(resolved)
    if saved is not None:
        if before != saved[0]:
            raise RuntimeError("File changed during read-only content observation")
        return saved
    digest = _read_file_sha256(resolved, chunk_size=chunk_size)
    if file_change_signature(resolved) != before:
        raise RuntimeError("File changed during SHA256 observation")
    observation[resolved] = (before, digest)
    return before, digest


def _read_file_sha256(path: str | Path, *, chunk_size: int) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def read_only_file_observation_scope(*, require_access: bool = False):
    """One unpublished read-only view, with fresh byte checks at both boundaries.

    Consumers may share a content observation only inside this explicit scope.
    They must not publish, execute producers or expose results before it exits.
    Every observed file is rehashed with the scope disabled before any result
    can escape, including same-size writes with colliding metadata. Mutable
    loaders outside this view retain their normal fresh-hash behavior.
    """
    outer = _READ_ONLY_CONTENT_OBSERVATION.get()
    observed = outer if outer is not None else _ObservedFiles()
    token = _READ_ONLY_CONTENT_OBSERVATION.set(observed)
    try:
        yield
    finally:
        _READ_ONLY_CONTENT_OBSERVATION.reset(token)
    if require_access and observed.denied is not None:
        raise PermissionError(errno.EACCES, "Evidence access denied", str(observed.denied))
    if outer is not None:
        return

    def verify(item):
        path, (revision, digest) = item
        token = _READ_ONLY_CONTENT_OBSERVATION.set(None)
        try:
            if (file_change_signature(path) != revision
                    or compute_observed_file_sha256(path) != digest):
                raise RuntimeError("File changed during read-only content observation")
        finally:
            _READ_ONLY_CONTENT_OBSERVATION.reset(token)

    from config.runtime import READ_ONLY_CONTENT_HASH_WORKERS
    workers = int(READ_ONLY_CONTENT_HASH_WORKERS)
    if workers < 1:
        raise ValueError("READ_ONLY_CONTENT_HASH_WORKERS must be positive")
    if workers == 1 or len(observed) < 2:
        for item in observed.items():
            verify(item)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="content-check") as pool:
            for _result in pool.map(verify, observed.items()):
                pass


def compute_observed_file_sha256(path: str | Path) -> str:
    """Read current bytes, rejecting detectable changes during observation.

    Metadata is only a race-detection hint, never authority to reuse a digest:
    even Windows ChangeTime can collide across rapid same-size writes. Each
    observation therefore hashes the bytes again before a caller compares the
    result with its canonical manifest or uses it as a parsed-payload cache key.
    An explicit unpublished read-only view shares its initial observation and
    rechecks all bytes before returning; it never survives between requests.
    """
    if _READ_ONLY_CONTENT_OBSERVATION.get() is not None:
        return compute_file_sha256(path)
    resolved = Path(path).resolve()
    before = file_change_signature(resolved)
    if before == ("missing",):
        raise FileNotFoundError(resolved)
    digest = compute_file_sha256(resolved)
    if file_change_signature(resolved) != before:
        raise RuntimeError("File changed during SHA256 observation")
    return digest


def file_content_signature(path: str | Path) -> tuple:
    """Current content identity for caches; metadata alone cannot authorize a hit."""
    observation = _READ_ONLY_CONTENT_OBSERVATION.get()
    if observation is not None:
        signature = _observe_read_only_file(path, observation)
        return signature[0] if signature[0] == ("missing",) else signature
    revision = file_change_signature(path)
    if revision == ("missing",):
        return revision
    digest = compute_observed_file_sha256(path)
    if file_change_signature(path) != revision:
        raise RuntimeError("File changed during content signature observation")
    return revision, digest


def atomic_replace_with_retry(
    source: str | Path,
    target: str | Path,
    *,
    max_attempts: int = 20,
    retry_delay_seconds: float = 0.10,
) -> Path:
    """Publish one staged sibling file, retrying only transient PermissionError locks."""

    src = Path(source)
    dst = Path(target)
    attempts = int(max_attempts)
    if attempts <= 0:
        raise ValueError("max_attempts must be positive")
    for attempt in range(1, attempts + 1):
        try:
            os.replace(src, dst)
            return dst
        except PermissionError:
            if attempt >= attempts:
                raise
            time.sleep(float(retry_delay_seconds))
    raise RuntimeError("atomic replace retry loop ended unexpectedly")



def sibling_publication_lock_path(artifact_dir: str | Path) -> Path:
    """Stable lock file beside an artifact directory, never inside its movable tree."""
    entry = Path(artifact_dir).resolve()
    if entry.name in {"", ".", ".."}:
        raise ValueError("Artifact lock requires a named directory")
    return entry.parent / ("." + entry.name + ".publish.lock")


@contextmanager
def exclusive_file_lock(
    lock_path: str | Path, *, conflict_message: str = "Another artifact publication is active"
) -> Iterator[None]:
    """Nonblocking cross-process publication lock; OS releases it on process exit.

    Keep the lock file instead of unlinking it (unlinking permits split inodes).
    This is a writer coordination primitive, not an artifact identity or a reader
    transaction. Publication readers continue to enforce manifest and file SHA.
    """
    lock_file = Path(lock_path)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with lock_file.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\x00")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(str(conflict_message)) from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    max_attempts: int = 20,
    retry_delay_seconds: float = 0.10,
) -> Path:
    """Atomically replace one text file with fsync + transient-lock retry semantics."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    os.close(fd)
    temp = Path(temp_name)
    try:
        with temp.open("w", encoding=encoding) as handle:
            handle.write(str(text))
            handle.flush()
            os.fsync(handle.fileno())
        atomic_replace_with_retry(
            temp, target, max_attempts=max_attempts, retry_delay_seconds=retry_delay_seconds
        )
    except BaseException as exc:
        if temp.exists():
            try:
                temp.unlink()
            except OSError as cleanup_exc:
                add_note = getattr(exc, "add_note", None)
                if callable(add_note):
                    add_note(
                        "atomic temp cleanup failed: "
                        f"{type(cleanup_exc).__name__}: {cleanup_exc}"
                    )
        raise
    return target


def reserve_immutable_output_dir(parent: str | Path, timestamp: str) -> Path:
    """Allocate a distinct historical run directory, even for same-second runs."""
    root = Path(parent)
    candidate = root / str(timestamp)
    try:
        candidate.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        candidate = root / f"{timestamp}_{uuid4().hex}"
        candidate.mkdir(parents=True, exist_ok=False)
    return candidate


@contextmanager
def _latest_snapshot_stage(root: Path):
    if os.name != "nt":
        with tempfile.TemporaryDirectory(prefix=f".{root.name}.stage.", dir=root.parent) as directory:
            yield Path(directory)
        return
    # On Windows, TemporaryDirectory uses a private ACL that survives a
    # same-volume rename. Inherit the destination's ACL for commits and rollbacks.
    stage = root / f".stage.{uuid4().hex}"
    stage.mkdir()
    try:
        yield stage
    finally:
        shutil.rmtree(stage)


def publish_latest_snapshot(
    latest_dir: str | Path, files: tuple[tuple[str, bytes], ...],
    *, conflict_message: str = "Another latest snapshot publication is active",
) -> None:
    """Publish legacy multi-file latest views via one shared, bounded owner.

    Stage and fsync every file before changing the visible view; publish in
    caller-declared order (commit metadata last). A recoverable failure rolls
    back all already replaced files. The stable sibling lock serializes only
    cooperating readers/writers. This is *not* an all-files atomic transaction:
    uncoordinated readers may still observe an in-flight transition.
    """
    root = Path(latest_dir)
    names = [str(name) for name, _value in files]
    if not files or len(names) != len(set(names)) or any(
        not name or name in {".", ".."} or Path(name).name != name
        for name in names
    ):
        raise ValueError("latest snapshot requires unique basename-only file names")
    with exclusive_file_lock(
        sibling_publication_lock_path(root), conflict_message=conflict_message,
    ):
        root.mkdir(parents=True, exist_ok=True)
        with _latest_snapshot_stage(root) as stage:
            # Keep unpublished payloads and rollback backups in disjoint trees.
            # A legal target named e.g. "foo.backup" must never overwrite the
            # backup of "foo" during staging.
            staged_root = stage / "staged"
            backup_root = stage / "backups"
            staged_root.mkdir()
            backup_root.mkdir()
            staged: list[tuple[Path, Path, Path | None]] = []
            for filename, content in files:
                target = root / filename
                staged_path = staged_root / filename
                with staged_path.open("wb") as stream:
                    stream.write(bytes(content))
                    stream.flush()
                    os.fsync(stream.fileno())
                backup = backup_root / filename if target.is_file() else None
                if backup is not None:
                    shutil.copy2(target, backup)
                staged.append((staged_path, target, backup))
            published: list[tuple[Path, Path | None]] = []
            try:
                for staged_path, target, backup in staged:
                    atomic_replace_with_retry(staged_path, target)
                    published.append((target, backup))
            except BaseException as exc:
                restore_errors = []
                for target, backup in reversed(published):
                    try:
                        if backup is None:
                            target.unlink(missing_ok=True)
                        else:
                            atomic_replace_with_retry(backup, target)
                    except OSError as restore_exc:
                        restore_errors.append(f"{target.name}: {restore_exc}")
                if restore_errors:
                    raise RuntimeError(
                        "latest snapshot publication failed and restoration incomplete: "
                        + "; ".join(restore_errors)
                    ) from exc
                raise


def text_publication_bytes(text: str) -> bytes:
    """Match historical Path.write_text/atomic_write_text newline bytes on this OS.

    Windows TextIOWrapper translates LF to CRLF when newline is unspecified;
    binary latest publication must do the same without a second conversion.
    """
    return str(text).replace("\n", os.linesep).encode("utf-8")


def _json_publication_text(payload: Any) -> str:
    return json.dumps(
        payload, ensure_ascii=False, indent=2, allow_nan=False, default=str,
    ) + "\n"


def json_publication_bytes(payload: Any) -> bytes:
    """Match the *platform-native* bytes of historical atomic_write_json."""
    return text_publication_bytes(_json_publication_text(payload))


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    """Atomically replace one JSON file through the shared text-publication primitive."""
    # Feed native *text*, not already-newline-converted bytes, to TextIOWrapper.
    return atomic_write_text(path, _json_publication_text(payload))


def load_json_object_or_none(
    path: str | Path,
    *,
    encoding: str = "utf-8",
) -> dict[str, Any] | None:
    """Read one JSON object for status/report consumers; missing or malformed files are absent."""

    target = Path(path)
    if not target.is_file():
        return None
    try:
        payload = json.loads(target.read_text(encoding=encoding))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None

def _reject_nonfinite_json_constant(value: str):
    raise ValueError(f"non-standard JSON numeric constant: {value}")


def load_json_strict(path: str | Path) -> Any:
    """Load RFC-compatible JSON and reject NaN/Infinity constants."""
    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        parse_constant=_reject_nonfinite_json_constant,
    )


def canonical_json_sha256(payload: object, *, length: int | None = None) -> str:
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=str,
    ).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    if length is None:
        return digest
    if int(length) <= 0:
        raise ValueError("length must be positive when provided")
    return digest[: int(length)]


__all__ = [
    "sqlite_manifest_stat_signature",
    "file_content_signature",
    "file_change_signature",
    "atomic_replace_with_retry",
    "exclusive_file_lock",
    "sibling_publication_lock_path",
    "atomic_write_json",
    "json_publication_bytes",
    "text_publication_bytes",
    "publish_latest_snapshot",
    "reserve_immutable_output_dir",
    "atomic_write_text",
    "canonical_json_sha256",
    "compute_file_sha256",
    "compute_observed_file_sha256",
    "read_only_file_observation_scope",
    "load_json_object_or_none",
    "load_json_strict",
    "is_sha256_hex",
    "require_sha256_hex",
]
