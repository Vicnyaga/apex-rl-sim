"""Package all Blender .glb + track JSON + car_specs assets for Google Drive cloud storage."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_google_drive_desktop() -> Path | None:
    cloud_root = Path.home() / "Library/CloudStorage"
    if not cloud_root.exists():
        return None
    for entry in sorted(cloud_root.iterdir()):
        if entry.name.startswith("GoogleDrive-"):
            my_drive = entry / "My Drive"
            if my_drive.exists() and my_drive.is_dir():
                return my_drive
    return None


def package_assets(project_root: str | Path, sync_drive: bool = False) -> Path:
    root = Path(project_root).resolve()
    assets_src = root / "assets"
    pkg_root = root / "drive_upload/ApexRLSim"
    pkg_assets = pkg_root / "assets"

    for sub in ("assets/tracks", "assets/cars", "checkpoints", "human_demos", "telemetry_logs"):
        (pkg_root / sub).mkdir(parents=True, exist_ok=True)

    manifest: dict[str, dict[str, str | int]] = {}
    for src_file in sorted(assets_src.rglob("*")):
        if not src_file.is_file():
            continue
        if src_file.suffix not in {".glb", ".json"}:
            continue
        rel = src_file.relative_to(assets_src)
        dst = pkg_assets / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst)
        manifest[str(rel)] = {
            "bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
        }

    manifest_path = pkg_assets / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Also copy apex_sim/ and notebooks/ snapshot into drive_upload/ApexRLSim/code_backup for offline Colab fallback
    code_dst = pkg_root / "code_backup"
    if code_dst.exists():
        shutil.rmtree(code_dst)
    shutil.copytree(root / "apex_sim", code_dst / "apex_sim", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(root / "pyproject.toml", code_dst / "pyproject.toml")

    if sync_drive:
        my_drive = detect_google_drive_desktop()
        if my_drive is None:
            print("Google Drive for Desktop is not mounted under ~/Library/CloudStorage.")
        else:
            target = my_drive / "ApexRLSim"
            shutil.copytree(pkg_root, target, dirs_exist_ok=True)
            print(f"Synced ApexRLSim cloud package to Google Drive Desktop: {target}")

    return pkg_root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Package ApexRLSim assets for Google Drive")
    parser.add_argument("--root", default=".")
    parser.add_argument("--sync-drive", action="store_true")
    args = parser.parse_args()
    out = package_assets(args.root, sync_drive=args.sync_drive)
    manifest = json.loads((out / "assets/manifest.json").read_text(encoding="utf-8"))
    total_mb = sum(v["bytes"] for v in manifest.values()) / (1024 * 1024)
    print(f"Packaged {len(manifest)} asset files ({total_mb:.2f} MB) into {out}")
