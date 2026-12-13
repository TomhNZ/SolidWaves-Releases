"""How much of the computer a run takes: one rule for every parallel part (the user, 30.11).

"Take full use of the compute power available, leave some space for general tasks."
- Cores: all logical cores less a reserve of max(2, 1/8 of them). 4 cores: 2. 16: 14. 32: 28.
- Memory: up to 75 % of the memory free when the run is planned. The run checks against that free memory, passed
  in its jobs (B-343, tier2.run_free). Settings > Tier 2 > Memory cap replaces the 75 % (the user, 7.12: up to 95 %),
  every process reads it from SOLIDWAVES_MEMORY_CAP (memory_share), the window sets it from settings.json.

Settings > Parallel processes above 0 replaces the core count. The Tier 1 line jobs, the Tier 2 FEM groups, a group's
direct sweep processes and the solver's threads all take their share from cores(); the Tier 2 popup and run refuse a
mesh whose memory, tier2.solver_memory, is above memory_budget().
"""
from __future__ import annotations

import os

CORE_RESERVE_SHARE = 1 / 8             # logical cores left for the user's other work ...
CORE_RESERVE_MIN = 2                   # ... and at least this many
MEMORY_SHARE = 0.75                    # share of the free memory a run may use: Auto
MEMORY_SHARE_MAX = 0.95                # the memory cap's highest setting
MEMORY_SHARE_MIN = 0.25                # ... and its lowest
MEMORY_ENV = "SOLIDWAVES_MEMORY_CAP"   # Settings > Tier 2 > Memory cap in %, unset or 0: Auto


def memory_share() -> float:
    """The share of the free memory a run may use: Settings > Tier 2 > Memory cap (MEMORY_ENV), else MEMORY_SHARE."""
    try:
        v = float(os.environ.get(MEMORY_ENV, "") or 0.0) / 100.0
    except ValueError:
        v = 0.0
    return float(min(max(v, MEMORY_SHARE_MIN), MEMORY_SHARE_MAX)) if v > 0 else MEMORY_SHARE


def logical_cores() -> int:
    return int(os.cpu_count() or 1)


def cores(requested: int = 0, total: int | None = None) -> int:
    """Cores a run uses: all logical cores less max(2, 1/8 of them), at least 1. requested > 0: that many."""
    if requested and int(requested) > 0:
        return int(requested)
    n = int(total if total is not None else logical_cores())
    return max(n - max(CORE_RESERVE_MIN, int(n * CORE_RESERVE_SHARE)), 1)


def memory_budget(free: float | None = None) -> float:
    """Bytes a run may use: memory_share() of the free memory (now, when free is not given)."""
    if free is None:
        from .extract_jobs import available_memory
        free = available_memory()
    return float(memory_share() * max(float(free), 0.0))


def gb(x: float) -> str:
    return f"{x / 1e9:.1f} GB" if x >= 1e9 else f"{x / 1e6:.0f} MB"


def memory_text(need: float, budget: float, who: str = "", several: bool = False) -> str:
    """The one refusal text of a mesh too large for the memory. who: the FEM group it names (B-343: the refusal box
    and the popup's red line say "memory" once), several: who names more than one. The user's words, 7.12: "Air 1
    needs 19.4 GB, above the cap of 18.8 GB. Increase the memory cap in Settings > Tier 2 or use a larger mesh size."
    At the highest cap only the mesh size is offered."""
    more = memory_share() < MEMORY_SHARE_MAX - 1e-9
    act = ("Increase the memory cap in Settings > Tier 2 or use a larger mesh size." if more else
           "Use a larger mesh size.")
    if who:
        return f"{who} need{'' if several else 's'} {gb(need)}, above the cap of {gb(budget)}. {act}"
    return f"Memory {gb(need)} is above the cap of {gb(budget)}. {act}"


def rule_text() -> str:
    """The rule as the Tier 2 popup's memory tooltip shows it."""
    return f"Runs use {cores()} of {logical_cores()} cores and up to {memory_share() * 100:.0f} % of the free memory"
