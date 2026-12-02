"""Download the two scripted datasets into a gitignored directory.

IIIT-INDIC-HW-WORDS and the IEEE DataPort sets are intentionally absent.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

from gujarati_hcr.catalog import (
    GOEL_CITATION,
    GOEL_COMMIT,
    GOEL_URL,
    MEET1265_ARCHIVES,
    MEET1265_HF,
    MEET1265_IMAGES,
    MEET1265_KAGGLE,
    MEET1265_VIEWER_ROWS,
)
from gujarati_hcr.verify import verify_goel_tree, verify_meet_classes

USER_AGENT = "gujarati-hcr-fetch/0.1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as out:
        shutil.copyfileobj(response, out)
    temporary.replace(dest)


def safe_extract(zip_path: Path, dest: Path) -> None:
    """Unzip ``zip_path`` into ``dest``, rejecting paths that escape ``dest``."""

    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            target = (root / info.filename).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"unsafe path in {zip_path.name}: {info.filename}")
        archive.extractall(root)


def fetch_meet1265(dest: Path) -> dict[str, dict[str, int]]:
    """Download, hash-check, unpack, and count both Meet1265 crop archives."""

    dest.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, dict[str, int]] = {}
    for filename, spec in MEET1265_ARCHIVES.items():
        zip_path = dest / filename
        if not zip_path.is_file() or sha256_file(zip_path) != spec["sha256"]:
            print(f"downloading {filename}")
            download(spec["url"], zip_path)
        digest = sha256_file(zip_path)
        if digest != spec["sha256"]:
            raise SystemExit(f"{filename} sha256 {digest} != {spec['sha256']}")
        class_root = dest / spec["root"]
        try:
            summaries[spec["root"]] = verify_meet_classes(class_root)
        except ValueError:
            print(f"unpacking {filename}")
            safe_extract(zip_path, dest)
            summaries[spec["root"]] = verify_meet_classes(class_root)
        print(
            f"{spec['root']}: {len(summaries[spec['root']])} classes, "
            f"{sum(summaries[spec['root']].values())} images, sha256 ok"
        )
    print(
        f"Meet1265 crops verified ({MEET1265_IMAGES} images). "
        f"The Hugging Face viewer says {MEET1265_VIEWER_ROWS} rows; "
        "these archives do not. License: Apache-2.0 as stated on "
        f"{MEET1265_KAGGLE}. Card: {MEET1265_HF}"
    )
    return summaries


def fetch_goel(dest: Path) -> dict[str, dict[str, int]]:
    """Clone the Goel digit repo at the pinned commit and check the split."""

    repo = dest / "repo"
    dest.mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").is_dir():
        print(f"cloning {GOEL_URL}")
        subprocess.run(
            ["git", "clone", "--depth", "1", GOEL_URL, str(repo)],
            check=True,
        )
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if commit != GOEL_COMMIT:
        raise SystemExit(
            f"Goel checkout {commit} != pinned {GOEL_COMMIT}. "
            "Refusing to train on an unverified snapshot."
        )
    counts = verify_goel_tree(repo)
    print(
        "Goel digits verified: 10 classes, "
        "560 train and 240 test images each (8000 total)."
    )
    print("LICENSE: no SPDX license in the repository. Citation is required.")
    print(GOEL_CITATION)
    return counts


def meet_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch the Meet1265 akshar crops.")
    parser.add_argument("--dest", type=Path, default=Path("data/meet1265"))
    args = parser.parse_args(argv)
    fetch_meet1265(args.dest)
    return 0


def goel_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch the Goel Gujarati digit set.")
    parser.add_argument("--dest", type=Path, default=Path("data/goel"))
    args = parser.parse_args(argv)
    fetch_goel(args.dest)
    return 0
