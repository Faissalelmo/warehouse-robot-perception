"""Download and extract the LOCO (Logistics Objects in COntext) dataset.

LOCO is a real warehouse/intralogistics dataset from TUM fml:
5,593 manually annotated images across 5 logistics environments,
152,421 annotations over 5 classes (small_load_carrier, pallet,
stillage, forklift, pallet_truck), distributed in COCO format.

Source: https://github.com/tum-fml/loco

The download is resumable — re-running after an interrupted transfer
picks up where it left off rather than restarting the whole archive.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import requests

LOCO_URL = "https://go.mytum.de/239870"
# The image archive carries no labels — the COCO json lives in the project's
# git repo, so both have to be fetched to get a usable dataset.
LOCO_ANNOTATIONS_REPO = "https://github.com/tum-fml/loco.git"
CHUNK = 1 << 20  # 1 MiB

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = REPO_ROOT / "data" / "raw"


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def download(url: str, dest: Path) -> Path:
    """Stream `url` to `dest`, resuming a partial file when possible."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}

    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        if have and r.status_code == 416:
            print("  partial file is already complete")
            part.rename(dest)
            return dest
        r.raise_for_status()

        resuming = r.status_code == 206
        if have and not resuming:
            # Server ignored the Range header — start over.
            print("  server does not support resume, restarting")
            have = 0
            part.unlink(missing_ok=True)

        remaining = int(r.headers.get("Content-Length", 0))
        total = have + remaining if remaining else 0
        print(f"  {'resuming at ' + human(have) if resuming else 'starting'}"
              f"{', total ' + human(total) if total else ''}")

        done = have
        mode = "ab" if resuming else "wb"
        with open(part, mode) as fh:
            for chunk in r.iter_content(CHUNK):
                fh.write(chunk)
                done += len(chunk)
                if total:
                    pct = 100 * done / total
                    print(f"\r  {human(done)} / {human(total)}  ({pct:5.1f}%)",
                          end="", flush=True)
                else:
                    print(f"\r  {human(done)}", end="", flush=True)
        print()

    part.rename(dest)
    return dest


def extract(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        members = zf.namelist()
        print(f"  {len(members)} entries in archive")
        for i, m in enumerate(members, 1):
            zf.extract(m, out_dir)
            if i % 250 == 0 or i == len(members):
                print(f"\r  extracted {i}/{len(members)}", end="", flush=True)
    print()


def fetch_annotations(dest: Path) -> None:
    """Shallow-clone the LOCO repo for the COCO annotation json."""
    if (dest / "rgb").exists():
        print(f"Annotations already present at {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Cloning annotations from {LOCO_ANNOTATIONS_REPO}")
    subprocess.run(
        ["git", "clone", "--depth", "1", LOCO_ANNOTATIONS_REPO, str(dest)],
        check=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_RAW,
                    help="destination directory for the raw dataset")
    ap.add_argument("--keep-archive", action="store_true",
                    help="keep dataset.zip after extraction")
    args = ap.parse_args()

    archive = args.out / "loco-dataset.zip"
    images = args.out / "loco"
    annotations = args.out / "loco-annotations"

    free = shutil.disk_usage(args.out.anchor or "C:\\").free
    print(f"Free space: {human(free)}")

    if images.exists() and any(images.iterdir()):
        print(f"Images already present at {images}")
    else:
        if not archive.exists():
            print(f"Downloading LOCO images from {LOCO_URL}")
            download(LOCO_URL, archive)
        else:
            print(f"Archive already downloaded: {archive} "
                  f"({human(archive.stat().st_size)})")

        print(f"Extracting to {images}")
        extract(archive, images)

        if not args.keep_archive:
            archive.unlink(missing_ok=True)
            print("Removed archive (pass --keep-archive to retain it)")

    fetch_annotations(annotations)

    n_images = sum(1 for _ in images.rglob("*.jpg"))
    print(f"\nDone.")
    print(f"  images      {images}  ({n_images} jpg)")
    print(f"  annotations {annotations / 'rgb' / 'loco-all-v1.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
