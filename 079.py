#!/usr/bin/env python3
"""SCP-079 v2 boot loader.

Run this file to initialize the generated data directories and dispatch commands
to the v2 cognitive-network modules.

Examples:
    python3 079.py
    python3 079.py boot
    python3 079.py ingest notes.txt
    python3 079.py ingest --paste
    python3 079.py connect --cross-branch
    python3 079.py activate "marine mammals" --topic science/biology
    python3 079.py stats
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    # Importing the dispatcher loads the required v2 modules. Their bootstrap
    # routine creates the data directory tree on first run; it never creates
    # one file per word or connection.
    from v2.__main__ import main as run_v2

    if len(sys.argv) == 1:
        sys.argv.append("boot")
    run_v2()


if __name__ == "__main__":
    main()
