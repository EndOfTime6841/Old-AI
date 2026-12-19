"""Interruptible self-talk scheduler; interval is constrained to 8..30 seconds."""
from __future__ import annotations
import threading, time
from .neural import status
from .personality import PersonalityEngine

class SelfTalk:
    def __init__(self, emit=print):
        self.emit=emit; self.interval=30; self._stop=threading.Event()
        self._thread=None; self.enabled=False
    def set_interval(self, seconds):
        value=int(seconds)
        if not 8 <= value <= 30: raise ValueError("Self-talk interval must be between 8 and 30 seconds.")
        self.interval=value
        return value
    def start(self):
        if self.enabled and self._thread and self._thread.is_alive(): return
        self._stop.clear(); self.enabled=True
        self._thread=threading.Thread(target=self._worker,name="079-self-talk",daemon=True)
        self._thread.start()
    def _worker(self):
        while not self._stop.wait(self.interval):
            try:
                # Background chatter is explicitly logged as non-rewarding.
                PersonalityEngine().reward("+", source="self_talk", detail="scheduled status tick")
                info=status()
                count=sum(x["neurons"] for x in info["branches"].values())
                self.emit(f"[079 self-talk] Network check: {count} synapse nodes across {len(info['branches'])} branches.")
            except Exception as exc:
                # A background maintenance failure must not kill the interactive process.
                self.emit(f"[079 self-talk warning] {type(exc).__name__}: {exc}")
    def stop(self):
        self._stop.set(); self.enabled=False
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=1)
        return "Self-talk stopped."
    def close(self): self.stop()
