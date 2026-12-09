#!/usr/bin/env python3
"""SCP-079 bootstrap loader.

Checks for the v2 starter package. Missing starter files are downloaded from
the v2 GitHub branch; existing files and all local knowledge data are preserved.
Generated data directories/databases are created locally by the package.
"""
from __future__ import annotations

import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE_DIR = ROOT / "v2"
REPOSITORY = "EndOfTime6841/Old-AI"
BOOTSTRAP_REF = "v2"
RAW_BASE = (
    f"https://raw.githubusercontent.com/{REPOSITORY}/"
    f"{BOOTSTRAP_REF}/v2"
)

# These are the only starter files the loader downloads.
STARTER_FILES = (
    "__init__.py",
    "__main__.py",
    "vocabboot.py",
    "network.py",
    "connections.py",
    "ingest.py",
    "routing.py",
)


def check_starters() -> list[Path]:
    """Return starter paths that do not exist. Existence only; no data is reset."""
    return [PACKAGE_DIR / name for name in STARTER_FILES
            if not (PACKAGE_DIR / name).exists()]


def download_missing(paths: list[Path]) -> None:
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
    for destination in paths:
        name = destination.name
        url = f"{RAW_BASE}/{name}"
        temporary = destination.with_name(destination.name + ".download")
        print(f"[079] Missing {destination.relative_to(ROOT)}; downloading...")
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "SCP-079-bootstrap"}
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = response.read()
            if not payload:
                raise RuntimeError("GitHub returned an empty file")
            temporary.write_bytes(payload)
            temporary.replace(destination)
        except (OSError, urllib.error.URLError, RuntimeError) as exc:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"Could not download {name}: {exc}") from exc


def main() -> None:
    # The package directory itself is also part of the starter layout.
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)

    missing = check_starters()
    if missing:
        download_missing(missing)

    # Required second check: do not import/start an incomplete installation.
    missing = check_starters()
    if missing:
        names = ", ".join(path.name for path in missing)
        raise RuntimeError(f"Bootstrap check failed; still missing: {names}")

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from v2.vocabboot import bootstrap

    # Create missing data folders/databases locally. Existing data is never
    # downloaded, replaced, or cleared.
    bootstrap()

    from v2.__main__ import main as run_v2

    if len(sys.argv) == 1:
        sys.argv.append("boot")
    run_v2()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[079] Startup failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
