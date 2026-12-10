# 079-Tree command port

The interactive command router is v2/commands.py. Legacy command services live in
v2/legacy_commands.py; graph, neural, ingestion, learning, and lifecycle operations
remain in their existing modules.

## Ported command families

| Legacy command family | 079-Tree implementation |
|---|---|
| make, train, teach, correct | Bounded code templates, corpus ingestion, persistent training pairs, graph + neural updates |
| learn, learn wiki, web search, source | Trusted-source-filtered search and bounded public HTTPS/Wikipedia ingestion |
| vocab, vocab paste/add/fetch/wiki/clear | Persistent vocabulary corpus plus graph/neural ingestion |
| pyvoc list/paste/fetch | Separate Python reference corpus; AST validity is recorded, never executed |
| knowledge, forget, unteach | Knowledge and training-pair record management |
| evolve, maintain, compress, curiosity, neural | Graph lifecycle, bounded curiosity research, neural compaction, metrics |
| goals, goal, task, auto goal | User objective queue plus the 70-task / 7-level procedural curriculum |
| self talk, /stop | Interruptible self-talk worker; interval remains 8–30 seconds |
| lab | Lab file listing/inspection/read, results, on/off setting, inert task records |
| candidate test, candidate upgrade | Syntax-only candidate check; confirmed upgrade archives the candidate for manual review |
| self help/status/inspect/backup/test/edit/patch/restore/set | Diagnostics, data backup/restore, lab-only patching, candidate creation, limited settings |
| shell, plain-English file commands | Confined data-directory file operations only |
| reward, vote, rate, history, context, log, syntax | Feedback records, session history, status and log inspection |
| /079-thought, /branch, /ingest | Diagnostics, branch selection, paste ingestion |

## Deliberately constrained behavior

These commands are recognized, but do not grant unrestricted access:

- shell does not invoke an operating-system shell. It supports only confined data-file operations.
- direct on records the session preference; it does not enable arbitrary shell execution.
- auto edit on records the preference; active Python source is not automatically rewritten.
- edit 079.py and run SCRIPT.py are blocked in the interactive command interface.
- candidate test checks syntax only; it does not prove runtime correctness.
- candidate upgrade confirm HASH archives a tested candidate under v2/data/releases/. It does not replace the active runtime.
- lab do DESCRIPTION records an experiment for review; it does not run arbitrary commands.
- APK/package installation and unrestricted self-modification are not exposed.

These boundaries are intentional. A command is not described as fully equivalent to the old monolithic implementation where its old behavior would require unrestricted execution or active-source mutation.

## Bootstrap

079.py downloads v2/legacy_commands.py when that module is missing, alongside
the existing starter modules. Existing local files are not overwritten by the
bootstrap loader.

## Tests

Run from the repository root:

    python -m compileall -q v2
    python -m unittest v2.test_command_port -v

The test suite checks all 70 curriculum templates, bounded make, command routing,
candidate archival, data backup/restore, lab-only patches, and confined file operations.
