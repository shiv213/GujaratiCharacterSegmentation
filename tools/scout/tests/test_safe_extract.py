import io
import stat
import tarfile
import zipfile

import pytest

from scout.safe_extract import UnsafeArchive, safe_extract


def _zip(path, entries):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data, mode in entries:
            info = zipfile.ZipInfo(name)
            if mode is not None:
                info.external_attr = mode << 16
            zf.writestr(info, data)
    return path


def test_zip_ok(tmp_path):
    a = _zip(tmp_path / "ok.zip", [("d/a.png", b"x" * 10, None), ("b.txt", b"hi", None)])
    n = safe_extract(a, tmp_path / "out")
    assert n == 2 and (tmp_path / "out/d/a.png").read_bytes() == b"x" * 10
    assert not (tmp_path / "out/b.txt").stat().st_mode & stat.S_IXUSR


@pytest.mark.parametrize("name", ["../evil.txt", "/etc/evil", "a/../../evil", "C:\\evil.txt", "..\\evil"])
def test_zip_traversal_rejected(tmp_path, name):
    a = _zip(tmp_path / "bad.zip", [(name, b"x", None)])
    with pytest.raises(UnsafeArchive):
        safe_extract(a, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def test_zip_symlink_rejected(tmp_path):
    a = _zip(tmp_path / "ln.zip", [("link", b"/etc/passwd", stat.S_IFLNK | 0o777)])
    with pytest.raises(UnsafeArchive):
        safe_extract(a, tmp_path / "out")


def test_zip_size_cap(tmp_path):
    a = _zip(tmp_path / "big.zip", [("a", b"0" * 5000, None)])
    with pytest.raises(UnsafeArchive):
        safe_extract(a, tmp_path / "out", max_total_bytes=1000)


def _tar(path, build):
    with tarfile.open(path, "w:gz") as tf:
        build(tf)
    return path


def _add(tf, name, data=b"x", type_=tarfile.REGTYPE, linkname=""):
    ti = tarfile.TarInfo(name)
    ti.type = type_
    ti.linkname = linkname
    ti.size = len(data) if type_ == tarfile.REGTYPE else 0
    tf.addfile(ti, io.BytesIO(data) if type_ == tarfile.REGTYPE else None)


def test_tar_ok(tmp_path):
    a = _tar(tmp_path / "ok.tgz", lambda tf: _add(tf, "dir/f.png", b"img"))
    assert safe_extract(a, tmp_path / "out") == 1


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "traversal", "absolute", "device"])
def test_tar_rejections(tmp_path, kind):
    def build(tf):
        if kind == "symlink":
            _add(tf, "s", type_=tarfile.SYMTYPE, linkname="/etc/passwd")
        elif kind == "hardlink":
            _add(tf, "h", type_=tarfile.LNKTYPE, linkname="../../x")
        elif kind == "traversal":
            _add(tf, "../../evil", b"x")
        elif kind == "absolute":
            _add(tf, "/tmp/evil", b"x")
        else:
            _add(tf, "dev", type_=tarfile.CHRTYPE)
    a = _tar(tmp_path / "bad.tgz", build)
    with pytest.raises(UnsafeArchive):
        safe_extract(a, tmp_path / "out")
    assert not any((tmp_path / "out").rglob("*"))


def test_symlinked_dest_parent_escape(tmp_path):
    # a pre-existing symlink inside dest must not let an entry escape
    out = tmp_path / "out"
    out.mkdir()
    (tmp_path / "elsewhere").mkdir()
    (out / "lnk").symlink_to(tmp_path / "elsewhere")
    a = _zip(tmp_path / "z.zip", [("lnk/evil.txt", b"x", None)])
    with pytest.raises(UnsafeArchive):
        safe_extract(a, out)
    assert not (tmp_path / "elsewhere/evil.txt").exists()


def test_not_an_archive(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"not an archive")
    with pytest.raises(UnsafeArchive):
        safe_extract(p, tmp_path / "out")
