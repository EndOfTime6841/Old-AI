"""Verified, backup-first updater for the 079-Tree code files."""
from __future__ import annotations

import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE_DIR = ROOT / "v2"
REPOSITORY = "EndOfTime6841/Old-AI"
UPDATE_REF = "v2"
RAW_ROOT = f"https://raw.githubusercontent.com/{REPOSITORY}/{UPDATE_REF}"
PACKAGE_FILES = (
    "__init__.py", "__main__.py", "vocabboot.py", "network.py",
    "connections.py", "ingest.py", "routing.py", "runtime.py",
    "neural.py", "learning.py", "selftalk.py", "commands.py",
    "lifecycle.py", "legacy_commands.py", "updater.py",
    "brain_boot.py", "input.py", "thinking.py", "speech.py",
    "execution.py", "calculations.py", "agent.py", "personality.py",
)
UPDATE_FILES = (("079.py", ROOT / "079.py"),) + tuple(
    (name, PACKAGE_DIR / name) for name in PACKAGE_FILES
)


def update_all() -> str:
    """Fetch all tracked code files and replace only those that changed.

    Downloads finish before installation changes begin. Existing changed files
    are backed up. The v2/data directory and learned/user data are untouched.
    """
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
    changed: list[tuple[str, Path, bytes]] = []

    def fetch_one(item):
        remote_name, destination = item
        url = f"{RAW_ROOT}/{remote_name}" if remote_name == "079.py" else f"{RAW_ROOT}/v2/{remote_name}"
        request = urllib.request.Request(url, headers={"User-Agent": "SCP-079-updater"})
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                payload = response.read()
        except (OSError, urllib.error.URLError) as exc:
            raise RuntimeError(
                f"Update stopped while fetching {remote_name}: {exc}. "
                "No installed files were changed."
            ) from exc
        if not payload:
            raise RuntimeError(
                f"Update stopped: GitHub returned an empty {remote_name}. "
                "No installed files were changed."
            )
        return remote_name, destination, payload

    fetched = []
    # Four workers limit network pressure while avoiding 22 sequential waits.
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fetch_one, item) for item in UPDATE_FILES]
        try:
            for future in as_completed(futures):
                fetched.append(future.result())
        except Exception:
            for future in futures:
                future.cancel()
            raise

    for remote_name, destination, payload in fetched:
        if not destination.exists() or destination.read_bytes() != payload:
            changed.append((remote_name, destination, payload))

    if not changed:
        return "079 is already up to date. No files changed."

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = PACKAGE_DIR / "update_backups" / stamp
    backup_dir.mkdir(parents=True, exist_ok=True)

    for _remote_name, destination, _payload in changed:
        if destination.exists():
            relative = destination.relative_to(ROOT)
            backup = backup_dir / relative
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(destination, backup)

    staged: list[tuple[Path, Path]] = []
    try:
        for _remote_name, destination, payload in changed:
            destination.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(
                prefix=destination.name + ".", suffix=".update",
                dir=str(destination.parent),
            )
            temp_path = Path(temp_name)
            with open(fd, "wb", closefd=True) as handle:
                handle.write(payload)
            staged.append((temp_path, destination))
        for temp_path, destination in staged:
            temp_path.replace(destination)
    except Exception:
        for temp_path, _destination in staged:
            temp_path.unlink(missing_ok=True)
        raise

    names = ", ".join(name for name, _path, _payload in changed)
    return (
        f"Updated {len(changed)} file(s): {names}. "
        f"Backups: {backup_dir.relative_to(ROOT)}. "
        "Your v2/data and learned knowledge were not changed. "
        "Restart 079 to load the updated code."
    )
