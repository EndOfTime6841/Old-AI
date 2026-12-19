"""Bounded reward signals and an evolving, constrained personality profile."""
from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from .vocabboot import DATA, bootstrap

PROFILE = DATA / "personality.json"
SIGNALS = DATA / "signals.jsonl"
REWARD_STATE = DATA / "reward_state.json"
LOG_LIMIT = 2 * 1024 * 1024
DAILY_POSITIVE_CAP = 6
DAILY_NEGATIVE_CAP = 9
POSITIVE_WINDOW_CAP = 3
POSITIVE_COOLDOWN = 5
TRAITS = ("verbosity", "humour", "formality", "curiosity", "warmth", "directness")
DEFAULT_PROFILE = {
    "version": 1,
    "traits": {name: 0 for name in TRAITS},
    "boundaries": [
        "accuracy_over_style", "no_manipulation", "no_hostility",
        "no_generic_assistant_imitation", "no_fabricated_emotions",
        "no_boundary_rewriting"
    ],
    "updated_at": None,
}


def _now():
    return datetime.now(timezone.utc)


def _load_profile():
    bootstrap()
    try:
        data = json.loads(PROFILE.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        data = json.loads(json.dumps(DEFAULT_PROFILE))
    data.setdefault("traits", {})
    for trait in TRAITS:
        data["traits"].setdefault(trait, 0)
    data["boundaries"] = list(DEFAULT_PROFILE["boundaries"])
    return data


def _save_profile(data):
    PROFILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROFILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(PROFILE)


def _append(record):
    SIGNALS.parent.mkdir(parents=True, exist_ok=True)
    if SIGNALS.exists() and SIGNALS.stat().st_size >= LOG_LIMIT:
        archive = SIGNALS.with_suffix(".jsonl.1")
        if archive.exists():
            archive.unlink()
        SIGNALS.replace(archive)
    with SIGNALS.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\\n")


class PersonalityEngine:
    """Learns style preferences from bounded signals; boundaries are immutable."""
    def __init__(self):
        self.profile = _load_profile()
        self._last_positive = 0.0

    def status(self):
        self.profile = _load_profile()
        return {
            "traits": dict(self.profile["traits"]),
            "trait_range": [-5, 5],
            "fixed_boundaries": list(self.profile["boundaries"]),
            "signals_log": str(SIGNALS),
        }

    def feedback(self, trait, direction, source="user_feedback", detail=""):
        trait = str(trait).strip().lower()
        if trait not in TRAITS:
            raise ValueError("Trait must be one of: " + ", ".join(TRAITS))
        direction = str(direction).strip().lower()
        if direction not in ("+", "-", "++", "--"):
            raise ValueError("Use +, -, ++, or --.")
        delta = len(direction) * (1 if direction.startswith("+") else -1)
        self.profile = _load_profile()
        old = int(self.profile["traits"].get(trait, 0))
        new = max(-5, min(5, old + delta))
        self.profile["traits"][trait] = new
        self.profile["updated_at"] = _now().isoformat()
        _save_profile(self.profile)
        _append({
            "time": _now().isoformat(), "kind": "personality_feedback",
            "source": source, "trait": trait, "delta": new - old,
            "before": old, "after": new, "detail": str(detail)[:240],
            "accepted": new != old,
        })
        return {"trait": trait, "before": old, "after": new}

    def reward(self, grade, source="user_reward", detail=""):
        grades = {"---": -3, "--": -2, "-": -1, "+": 1, "++": 2, "+++": 3}
        grade = str(grade).strip()
        if grade not in grades:
            raise ValueError("Use reward +, ++, +++, -, --, or ---.")
        points = grades[grade]
        now = _now()
        day = now.date().isoformat()
        try:
            state = json.loads(REWARD_STATE.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            state = {}
        if state.get("day") != day:
            state = {"day": day, "positive": 0, "negative": 0, "positive_times": []}
        state.setdefault("positive_times", [])
        state["positive_times"] = [
            stamp for stamp in state["positive_times"]
            if now.timestamp() - float(stamp) < 600
        ]
        positive_used = int(state.get("positive", 0))
        negative_used = int(state.get("negative", 0))
        accepted = True
        reason = "accepted"
        if source in ("self_talk", "idle", "background_loop"):
            accepted, reason = False, "background activity never earns reward"
        elif points > 0 and positive_used + points > DAILY_POSITIVE_CAP:
            accepted, reason = False, "daily positive reward cap reached"
        elif points < 0 and negative_used + abs(points) > DAILY_NEGATIVE_CAP:
            accepted, reason = False, "daily negative signal cap reached"
        elif points > 0 and len(state["positive_times"]) >= POSITIVE_WINDOW_CAP:
            accepted, reason = False, "positive signal rate limit reached"
        elif points > 0 and state["positive_times"] and now.timestamp() - float(state["positive_times"][-1]) < POSITIVE_COOLDOWN:
            accepted, reason = False, "positive signal cooldown"
        if accepted:
            if points > 0:
                state["positive"] = positive_used + points
                state["positive_times"].append(now.timestamp())
            elif points < 0:
                state["negative"] = negative_used + abs(points)
            REWARD_STATE.parent.mkdir(parents=True, exist_ok=True)
            tmp = REWARD_STATE.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2) + "\\n", encoding="utf-8")
            tmp.replace(REWARD_STATE)
        _append({
            "time": now.isoformat(), "kind": "reward", "source": source,
            "grade": grade, "points": points if accepted else 0,
            "requested_points": points, "accepted": accepted,
            "reason": reason, "detail": str(detail)[:240],
            "daily_positive_before": positive_used,
            "daily_negative_before": negative_used,
        })
        return {
            "accepted": accepted, "grade": grade,
            "points": points if accepted else 0, "reason": reason,
            "daily_positive": positive_used + (points if accepted and points > 0 else 0),
            "daily_positive_cap": DAILY_POSITIVE_CAP,
        }

    def observe_user_feedback(self, text):
        """Adapt only to clear, direct style feedback; never infer from chat length."""
        value = re.sub(r"[^a-z0-9 ]+", "", str(text).casefold()).strip()
        rules = {
            "verbosity": {
                "negative": {"too verbose", "too long", "be shorter", "keep it brief", "more concise", "get to the point"},
                "positive": {"more detail", "too brief", "expand that", "explain more"},
            },
            "humour": {
                "negative": {"less humour", "less humor", "too many jokes", "stop joking"},
                "positive": {"more dry humour", "more dry humor", "that was funny", "keep the dry humour"},
            },
            "formality": {
                "negative": {"less formal", "too formal"},
                "positive": {"more formal", "less casual"},
            },
            "curiosity": {
                "negative": {"ask fewer questions", "stop asking questions"},
                "positive": {"ask more questions", "show more curiosity"},
            },
            "warmth": {
                "negative": {"less friendly", "stop flattering", "less enthusiasm"},
                "positive": {"be friendlier", "more warmth"},
            },
            "directness": {
                "negative": {"less direct", "soften the wording"},
                "positive": {"be direct", "be more direct", "no unnecessary preamble"},
            },
        }
        for trait, directions in rules.items():
            if value in directions["positive"]:
                return self.feedback(trait, "+", source="observed_user_feedback", detail=text)
            if value in directions["negative"]:
                return self.feedback(trait, "-", source="observed_user_feedback", detail=text)
        return None

    def observe_interaction(self, user_text, response_text, source="console"):
        """Record a neutral interaction marker. It deliberately changes no reward."""
        _append({
            "time": _now().isoformat(), "kind": "interaction",
            "source": source,
            "input_hash": hashlib.sha256(str(user_text).encode("utf-8")).hexdigest()[:16],
            "response_chars": len(str(response_text)),
            "reward": 0, "personality_change": False,
        })

    def recent_signals(self, limit=12):
        if not SIGNALS.exists():
            return []
        rows = []
        try:
            for line in SIGNALS.read_text(encoding="utf-8").splitlines()[-max(1, min(100, int(limit))):]:
                rows.append(json.loads(line))
        except (OSError, ValueError, TypeError):
            return rows
        return rows
