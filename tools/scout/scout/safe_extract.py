"""Safe archive extraction: no absolute paths, no traversal, no symlinks/hardlinks/devices,
bounded total size and member count. Never executes or chmod +x anything."""
from __future__ import annotations

import os
import shutil
import stat
import tarfile
import zipfile
from pathlib import Path, PurePosixPath


class UnsafeArchive(Exception):
    pass


def _safe_rel(name: str) -> PurePosixPath:
    name = name.replace("\\", "/")
    p = PurePosixPath(name)
    if p.is_absolute() or name.startswith("/") or (len(name) > 1 and name[1] == ":"):
        raise UnsafeArchive(f"absolute path: {name!r}")
    if any(part == ".." for part in p.parts):
        raise UnsafeArchive(f"path traversal: {name!r}")
    return p


def _check_inside(dest: Path, target: Path) -> None:
    dest_r = dest.resolve()
    tgt_r = target.resolve()
    if dest_r != tgt_r and dest_r not in tgt_r.parents:
        raise UnsafeArchive(f"escapes destination: {target}")


def safe_extract(archive: Path, dest: Path, max_total_bytes: int = 10 * 2**30, max_members: int = 2_000_000) -> int:
    """Extract `archive` into `dest`. Returns number of files written. Raises UnsafeArchive."""
    archive, dest = Path(archive), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        return _extract_zip(archive, dest, max_total_bytes, max_members)
    if tarfile.is_tarfile(archive):
        return _extract_tar(archive, dest, max_total_bytes, max_members)
    raise UnsafeArchive(f"unsupported archive format: {archive.name}")


def _extract_zip(archive, dest, max_total, max_members) -> int:
    n, total = 0, 0
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        if len(infos) > max_members:
            raise UnsafeArchive("too many members")
        # validate everything first, then extract
        for info in infos:
            rel = _safe_rel(info.filename)
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise UnsafeArchive(f"symlink in zip: {info.filename}")
            if mode and not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)) and stat.S_IFMT(mode):
                raise UnsafeArchive(f"special file in zip: {info.filename}")
            total += info.file_size
            if total > max_total:
                raise UnsafeArchive("uncompressed size exceeds cap")
            _check_inside(dest, dest / rel)
        for info in infos:
            rel = _safe_rel(info.filename)
            target = dest / rel
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            _check_inside(dest, target)
            written = 0
            with zf.open(info) as src, open(target, "wb") as out:
                while chunk := src.read(1 << 20):
                    written += len(chunk)
                    if written > info.file_size + 1024:  # lying header (zip bomb)
                        raise UnsafeArchive(f"member larger than declared: {info.filename}")
                    out.write(chunk)
            os.chmod(target, 0o644)
            n += 1
    return n


def _extract_tar(archive, dest, max_total, max_members) -> int:
    n, total = 0, 0
    with tarfile.open(archive) as tf:
        members = tf.getmembers()
        if len(members) > max_members:
            raise UnsafeArchive("too many members")
        for m in members:
            _safe_rel(m.name)
            if m.issym() or m.islnk():
                raise UnsafeArchive(f"link in tar: {m.name}")
            if not (m.isfile() or m.isdir()):
                raise UnsafeArchive(f"special file in tar: {m.name}")
            total += m.size
            if total > max_total:
                raise UnsafeArchive("uncompressed size exceeds cap")
            _check_inside(dest, dest / _safe_rel(m.name))
        for m in members:
            target = dest / _safe_rel(m.name)
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            _check_inside(dest, target)
            src = tf.extractfile(m)
            if src is None:
                continue
            with src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            os.chmod(target, 0o644)
            n += 1
    return n


ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")


def is_archive_name(name: str) -> bool:
    return name.lower().endswith(ARCHIVE_SUFFIXES)
