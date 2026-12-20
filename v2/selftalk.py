"""Interruptible self-talk scheduler; interval is constrained to 8..30 seconds."""
from __future__ import annotations
import threading, time
from .neural import status

class SelfTalk:
    def __init__(self, emit=print):
        self.emit=emit; self.interval=30; self._stop=threading.Event()
        self._thread=None; self.enabled=False
        self._pending=[]; self._pending_lock=threading.Lock()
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
                info=status()
                count=sum(x["neurons"] for x in info["branches"].values())
                message=f"[079 self-talk] Network check: {count} synapse nodes across {len(info['branches'])} branches."
                with self._pending_lock:
                    # Coalesce stale status ticks; never replay a backlog of chatter.
                    self._pending=[message]
            except Exception as exc:
                # A background maintenance failure must not kill the interactive process.
                with self._pending_lock:
                    self._pending.append(f"[079 self-talk warning] {type(exc).__name__}: {exc}")
                    self._pending=self._pending[-3:]
    def drain(self):
        """Emit queued background messages only when the console is not being typed into."""
        with self._pending_lock:
            messages=self._pending[:]
            self._pending.clear()
        for message in messages:
            self.emit(message)
        return len(messages)
    def stop(self):
        self._stop.set(); self.enabled=False
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=1)
        return "Self-talk stopped."
    def close(self): self.stop()
