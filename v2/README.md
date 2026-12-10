# SCP-079 v2 — branching associative network

This is an isolated prototype on the `v2` Git branch. It does not replace or modify the existing `079.py` runtime or its topic-reasoning classifier.

## First boot

From the repository root:

```sh
python3 -m v2 boot
```

The first boot generates all database directories and JSON files under `v2/data/`. No pre-generated vocabulary database is required. Nested topic folders and their JSON indexes are generated automatically when first used.

## Add plain text

Use a text file:

```sh
python3 -m v2 ingest notes.txt
```

Or paste text interactively, ending with `END` on its own line:

```sh
python3 -m v2 ingest --paste
```

You can also pipe text:

```sh
cat notes.txt | python3 -m v2 ingest --branch vocabulary_conversations/science/biology
```

The three initial cognitive branches are:

- `arithmetic_logic`
- `vocabulary_conversations`
- `code_execution`

Nested topic branches are created automatically beneath their selected parent. Plain text is stored as word nodes and local co-occurrence links; the source text itself is not treated as executable code.

## Keep the existing topic reasoning

The existing 079 classifier remains responsible for deciding the intent. Pass its already-produced intent label to the adapter:

```sh
python3 -m v2 ingest notes.txt --intent calculate
python3 -m v2 activate "15 times 24" --intent calculate
```

`routing.py` maps the existing intent label to one of the three root branches. It does not implement a second topic classifier. The adapter mapping can be expanded to match the exact intent labels returned by `079.py`.

## Find connections

Discover matching concepts that occur in more than one branch:

```sh
python3 -m v2 connect --cross-branch
```

The connection finder also discovers local word associations during ingestion. Cross-branch links retain source and destination branch information and do not merge their word IDs.

## Activate a branch

```sh
python3 -m v2 activate "Why do seals need oxygen?" --branch vocabulary_conversations/science/biology
python3 -m v2 stats
```

Activation starts from supplied words, follows outgoing links, applies decay, and stops at a node/depth budget. Cross-branch connections can activate related concepts in other branches.

## Node format

Each word node stores:

- `incoming`: IDs of nodes that point to this word
- `id`: globally assigned stable integer ID
- `outgoing`: IDs this word points to
- `weights`: outgoing edge weights keyed by destination ID

The same concept may have distinct IDs in different branches. Cross-branch links explicitly connect those IDs.

## Safety and integrity

- JSON writes use temporary files followed by atomic replacement.
- Plain-text ingestion never executes its contents.
- The prototype does not run shell commands or generated code.
- This is an experimental association graph, not a trained biological neural network or a complete reasoning engine.
