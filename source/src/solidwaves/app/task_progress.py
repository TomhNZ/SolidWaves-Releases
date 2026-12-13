"""One progress bar per task, filled by the work done (B-141, the user 20.11: "Remove all times from loading bar, no
'time left', no longer than estimated. Revert back to a task based loading bar." "Dont say longer than estimated").

A task is everything one click starts: Analysis > Tier 1, or Analysis > Tier 2 (Tier 1 first, then the FEM). It has
phases in order. Each phase gets a share of the bar by its estimated seconds (the Tier 1 estimate, the Tier 2 popup's
total), so the bar does not sit full while the FEM still runs; a phase without an estimate gets the mean share of the
others. Within a phase the bar fills by its steps: Tier 1 jobs k of n, the FEM's frequencies k of n (the reduced
model's as the worker counts them). A phase that starts takes the bar from where it stands (B-104: no reset between
Tier 1 and Tier 2); a phase not planned shares the rest of the bar with the phases still to come. The fill never goes
back and is full only when the task ends. The bar carries no text: no time left, no "longer than estimated" (B-132's
countdown is gone). The estimates stay in the popups (Est. time).

Pure Python, no Qt: tests/engine/test_progress_task_bar.py feeds it recorded runs.
"""
from __future__ import annotations

FILL_MAX = 0.99                      # the bar is full only when the task ends


class TaskProgress:
    """The fill of one task's bar from the steps its phases report."""

    def __init__(self, phases, now: float = 0.0):
        """phases: [(name, estimated seconds or None)] in the order they run; the first starts now."""
        self.names = [n for n, _ in phases]
        self.est = {n: (None if s is None else max(float(s), 0.0)) for n, s in phases}
        self.fill = 0.0
        self.base = 0.0                  # the fill when the current phase started
        self._enter(self.names[0] if self.names else "")

    def _enter(self, name):
        self.cur = name
        self.p = 0.0                     # the share of the phase's steps done

    # ---- what the running analysis reports ----------------------------------------------------------------
    def phase(self, name: str, now: float = 0.0, estimate: float | None = None):
        """The phase `name` starts (a phase not planned is added after the current one). estimate: its seconds, when
        known better now; it sets the phase's share of what is left of the bar."""
        if name not in self.names:
            i = self.names.index(self.cur) + 1 if self.cur in self.names else len(self.names)
            self.names.insert(i, name)
        if estimate is not None:
            self.est[name] = max(float(estimate), 0.0)
        elif name not in self.est:
            self.est[name] = None
        self.base = self.fill
        self._enter(name)

    def plan(self, name: str, estimate: float | None):
        """A later phase's estimate changed (or became known) before it starts."""
        if name not in self.names:
            self.names.append(name)
        self.est[name] = None if estimate is None else max(float(estimate), 0.0)

    def steps(self, k: int, n: int):
        """k of the current phase's n steps are done."""
        if n > 0:
            self.p = min(max(k / n, self.p), 1.0)
        self._update()

    def left(self, seconds: float | None = None, now: float | None = None):
        """Not used for the bar any more (B-141: no time on it). Kept so that a caller reporting a time left does no
        harm."""
        return None

    # ---- what the bar shows -------------------------------------------------------------------------------
    def _weight(self, name) -> float:
        known = [v for v in self.est.values() if v]
        e = self.est.get(name)
        return e if e else (sum(known) / len(known) if known else 1.0)

    def share(self) -> float:
        """The share of the bar the current phase fills: its weight among it and the phases after it, of what the
        phases before it left."""
        later = self.names[self.names.index(self.cur):] if self.cur in self.names else [self.cur]
        tot = sum(self._weight(n) for n in later)
        return (1.0 - self.base) * (self._weight(self.cur) / tot if tot > 0 else 1.0)

    def _update(self):
        self.fill = min(max(self.fill, self.base + self.share() * self.p), FILL_MAX)

    def tick(self, now: float | None = None) -> float:
        """The fill 0-1 now."""
        self._update()
        return self.fill
