"""079's first bounded agent loop.

The agent can only operate inside v2/data/agent_workspace. It never invokes
an operating-system shell or executes generated code.
"""
from __future__ import annotations

import ast
import json
import re
import time
from pathlib import Path

from .vocabboot import DATA

WORKSPACE = DATA / "agent_workspace"
STATE = DATA / "agent_state.json"
MAX_STEPS = 6
MAX_READ = 12000


def _safe_path(name: str) -> Path:
    raw = str(name).strip()
    if not raw or "\x00" in raw:
        raise ValueError("A non-empty workspace-relative path is required.")
    candidate = (WORKSPACE / raw).resolve()
    root = WORKSPACE.resolve()
    if candidate == root or root not in candidate.parents:
        raise ValueError("Path is outside the agent workspace.")
    return candidate


def _calculate(expression: str) -> str:
    tree = ast.parse(expression, mode="eval")
    allowed = (
        ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub,
        ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.UAdd, ast.USub, ast.Load,
    )
    nodes = list(ast.walk(tree))
    if len(nodes) > 60 or any(not isinstance(node, allowed) for node in nodes):
        raise ValueError("Only simple arithmetic is permitted.")
    for node in nodes:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("Only numeric constants are permitted.")
            if abs(node.value) > 10**12:
                raise ValueError("Numeric input is too large.")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if not isinstance(node.right, ast.Constant) or abs(node.right.value) > 8:
                raise ValueError("Exponent is too large.")
    result = eval(compile(tree, "<079-agent-calculation>", "eval"), {"__builtins__": {}}, {})
    if isinstance(result, float) and (not result == result or abs(result) > 10**100):
        raise ValueError("Result is outside the permitted range.")
    return str(result)


class WorkspaceAgent:
    """A tiny plan -> act -> observe -> stop controller."""

    def __init__(self):
        WORKSPACE.mkdir(parents=True, exist_ok=True)

    def status(self) -> str:
        state = self._state()
        last = state.get("last_run")
        return (
            f"Agent: READY; workspace: {WORKSPACE}; "
            f"last goal: {last.get('goal', 'none') if last else 'none'}; "
            f"last result: {last.get('status', 'none') if last else 'none'}."
        )

    def _state(self):
        try:
            return json.loads(STATE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save_state(self, value):
        STATE.parent.mkdir(parents=True, exist_ok=True)
        temp = STATE.with_suffix(".tmp")
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(STATE)

    def _plan(self, goal: str):
        text = goal.strip()
        low = text.lower()
        if low in {"list files", "show files", "inspect workspace", "inspect my workspace"}:
            return [("list", ".")]
        match = re.fullmatch(r"(?:read|open)\s+(.+)", text, re.I)
        if match:
            return [("read", match.group(1))]
        match = re.fullmatch(r"(?:create|write)\s+(?:a\s+)?(?:note|file)\s+([\w.-]+)\s+(?:saying|containing)\s+(.+)", text, re.I)
        if match:
            return [("write", match.group(1), match.group(2))]
        match = re.fullmatch(r"(?:calculate|compute)\s+(.+)", text, re.I)
        if match:
            return [("calculate", match.group(1))]
        # A small multi-step plan: list the workspace, then inspect a named file.
        match = re.fullmatch(r"(?:list files|inspect workspace)\s+and\s+(?:read|open)\s+(.+)", text, re.I)
        if match:
            return [("list", "."), ("read", match.group(1))]
        return None

    def _act(self, action):
        kind = action[0]
        if kind == "list":
            folder = _safe_path(action[1]) if action[1] != "." else WORKSPACE
            if not folder.is_dir():
                raise NotADirectoryError("Workspace directory not found.")
            names = sorted(p.name + ("/" if p.is_dir() else "") for p in folder.iterdir())
            return "\n".join(names) if names else "(workspace empty)"
        if kind == "read":
            path = _safe_path(action[1])
            if not path.is_file():
                raise FileNotFoundError("Workspace file not found.")
            if path.stat().st_size > MAX_READ:
                raise ValueError(f"Read refused: file exceeds {MAX_READ} bytes.")
            return path.read_text(encoding="utf-8", errors="replace")
        if kind == "write":
            path = _safe_path(action[1])
            if len(action[2]) > 4000:
                raise ValueError("Write refused: content exceeds 4000 characters.")
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError("Write refused: file already exists; overwrite is not automatic.")
            temp = path.with_suffix(path.suffix + ".tmp")
            temp.write_text(action[2] + "\n", encoding="utf-8")
            temp.replace(path)
            return f"Created {path.relative_to(WORKSPACE)}."
        if kind == "calculate":
            return _calculate(action[1])
        raise ValueError("Unknown action; stopped.")

    def run(self, goal: str) -> str:
        goal = str(goal).strip()
        if not goal or len(goal) > 500:
            return "Provide a goal of 1–500 characters."
        plan = self._plan(goal)
        if plan is None:
            return (
                "NO PLAN: goal is outside current capabilities. "
                "Supported: list files, inspect workspace, read FILE, "
                "create note FILE saying TEXT, calculate EXPRESSION."
            )
        if len(plan) > MAX_STEPS:
            return "PLAN REJECTED: step limit exceeded."
        records = []
        for index, action in enumerate(plan, 1):
            try:
                result = self._act(action)
                records.append({"step": index, "action": action[0], "result": str(result)[:MAX_READ]})
            except Exception as exc:
                records.append({"step": index, "action": action[0],
                                "result": f"ERROR: {type(exc).__name__}: {exc}"})
                break
        status = "COMPLETE" if len(records) == len(plan) and not str(records[-1]["result"]).startswith("ERROR:") else "STOPPED"
        state = self._state()
        state["last_run"] = {"goal": goal, "status": status, "at": time.time(), "steps": records}
        self._save_state(state)
        lines = [f"GOAL: {goal}", f"PLAN: {len(plan)} action(s)", ""]
        for record in records:
            lines.append(f"STEP {record['step']} — {record['action'].upper()}")
            lines.append(str(record["result"]))
        lines.append("")
        lines.append(f"AGENT {status}.")
        return "\n".join(lines)
