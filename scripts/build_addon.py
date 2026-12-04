#!/usr/bin/env python3
"""Build & Versioning script for Smart Search (.ankiaddon packager).

Usage:
    python3 scripts/build_addon.py                     # Build dist/SmartSearch.ankiaddon
    python3 scripts/build_addon.py --set-version 0.6.2 # Bump version & build
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import zipfile
from typing import Optional

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VERSION_FILE = os.path.join(ROOT_DIR, "VERSION")
SRC_DIR = os.path.join(ROOT_DIR, "src", "ankihub_searcher")
INIT_FILE = os.path.join(SRC_DIR, "__init__.py")
MANIFEST_FILE = os.path.join(SRC_DIR, "manifest.json")
DIST_DIR = os.path.join(ROOT_DIR, "dist")


def get_version() -> str:
    with open(VERSION_FILE, "r", encoding="utf-8") as f:
        return f.read().strip()


def set_version(version: str) -> None:
    if not re.match(r"^\d+\.\d+\.\d+(-[a-zA-Z0-9.]+)?$", version):
        raise ValueError(f"Invalid semantic version: {version}")

    # 1. Update VERSION
    with open(VERSION_FILE, "w", encoding="utf-8") as f:
        f.write(f"{version}\n")

    # 2. Update __init__.py
    with open(INIT_FILE, "r", encoding="utf-8") as f:
        init_text = f.read()
    init_text = re.sub(r'__version__\s*=\s*"[^"]+"', f'__version__ = "{version}"', init_text)
    with open(INIT_FILE, "w", encoding="utf-8") as f:
        f.write(init_text)

    # 3. Update manifest.json
    with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    manifest["version"] = version
    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")

    # 4. Update main_dialog.py
    main_dlg_file = os.path.join(SRC_DIR, "ui", "main_dialog.py")
    if os.path.exists(main_dlg_file):
        with open(main_dlg_file, "r", encoding="utf-8") as f:
            dlg_text = f.read()
        dlg_text = re.sub(r'CURRENT_VERSION\s*=\s*"[^"]+"', f'CURRENT_VERSION = "{version}"', dlg_text)
        with open(main_dlg_file, "w", encoding="utf-8") as f:
            f.write(dlg_text)


def package_addon(version: str, output_path: Optional[str] = None) -> str:
    out_path = os.path.abspath(output_path or os.path.join(DIST_DIR, "SmartSearch.ankiaddon"))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(SRC_DIR):
            dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", "user_files", ".git"))
            for fname in sorted(files):
                if (
                    fname.endswith((".pyc", ".pyo", ".DS_Store", ".db", ".log", "meta.json"))
                    or ".log." in fname
                ):
                    continue
                full_path = os.path.join(root, fname)
                rel_path = os.path.relpath(full_path, SRC_DIR)
                zf.write(full_path, rel_path)

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Smart Search .ankiaddon package")
    parser.add_argument("--set-version", type=str, help="Set new semantic version (e.g. 0.6.2)")
    parser.add_argument("--skip-tests", action="store_true", help="Skip running unit tests before packaging")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output .ankiaddon file path (default: dist/SmartSearch.ankiaddon)",
    )
    args = parser.parse_args()

    if args.set_version:
        set_version(args.set_version)

    version = get_version()
    set_version(version)  # Ensure all files are synced with VERSION

    if not args.skip_tests:
        print(f"Running unit tests for v{version}...")
        res = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", os.path.join(ROOT_DIR, "tests"), "-v"],
            cwd=ROOT_DIR,
        )
        if res.returncode != 0:
            sys.exit(res.returncode)

    out_path = package_addon(version, output_path=args.output)
    print(f"\nSuccessfully built Smart Search v{version}:")
    print(f"  - {out_path}")


if __name__ == "__main__":
    main()
