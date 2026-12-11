# iSH standalone build

This branch builds **one iSH target**: 32-bit x86 (i386) for iSH's Alpine/musl userspace.

The GitHub Actions workflow uses Nuitka `--standalone`. The artifact contains:
- `079`: launch script; run it with `./079`.
- `079.dist/`: executable and bundled application dependencies.
- `README.txt`: target and runtime notes.

Keep `079` and `079.dist/` together. The default persistent data directory is `data/` beside the launcher. Set `079_DATA_DIR` to move it.

This removes the need to install Python on the iSH device. It is **not** a single-file binary: Nuitka standalone intentionally emits a directory bundle, and the binary still relies on iSH's kernel interface and compatible musl system libraries.

The build runs in a 32-bit Alpine container under QEMU. It does not produce ARM64 or x86-64 builds.
