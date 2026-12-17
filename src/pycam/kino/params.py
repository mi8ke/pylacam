"""Parameters for kinodynamic (acceleration-limited) LaCAM (design doc §4).

Physical mapping (design doc §3.2):
    velocity level k  <->  physical speed 2 k c / dt
    per-axis acceleration limit  a_axis = 2 c / dt^2   =>  dt = sqrt(2 c / a_axis)
    accel_limit_mode = per_axis : a_axis = a_max
    accel_limit_mode = norm     : a_axis = a_max / sqrt(2)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

GENERATORS = ("A", "B", "C", "B_with_invariant")
VALIDITY = ("static", "time")


@dataclass(frozen=True)
class KinoParams:
    cell_size: float = 0.25  # c [m]
    a_max: float = 0.5  # [m/s^2]
    v_max: float = 1.5  # [m/s]; used to derive V when V is None
    accel_limit_mode: str = "per_axis"  # per_axis | norm
    V: int | None = None  # velocity level limit (derived when None)
    # footprint: offsets (dx, dy) relative to the centre cell
    footprint: tuple[tuple[int, int], ...] = field(
        default_factory=lambda: tuple((dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    )
    generator: str = "C"  # A | B | C | B_with_invariant
    horizon_L: int = 2
    topk_B: int = 32
    replan_hz: float = 10.0
    # --- implementation-specific (not in §4 table) ---
    heuristic: str = "exact"  # exact | approx  (§5.3)
    tracking_margin_cells: float = 0.5  # allowed tracking error before anomaly (§8.1)
    unit_dt: float | None = None  # step length of baseline A [s]; default c / v_max
    # --- mode Ct (design doc §12-16) ---
    validity: str = "static"  # static = mode C (§3.6) | time = mode Ct (time-indexed)
    clearance_cells: float = 0.0  # extra separation added to the footprint width in Ct

    def __post_init__(self) -> None:
        if self.accel_limit_mode not in ("per_axis", "norm"):
            raise ValueError(f"unknown accel_limit_mode: {self.accel_limit_mode}")
        if self.generator not in GENERATORS:
            raise ValueError(f"unknown generator: {self.generator}")
        if self.horizon_L < 1:
            raise ValueError("horizon_L must be >= 1")
        if self.validity not in VALIDITY:
            raise ValueError(f"unknown validity: {self.validity}")
        if self.clearance_cells < 0:
            raise ValueError("clearance_cells must be >= 0")

    # ---- derived quantities -------------------------------------------------
    @property
    def a_axis(self) -> float:
        """Per-axis acceleration limit used for discretisation [m/s^2]."""
        if self.accel_limit_mode == "norm":
            return self.a_max / math.sqrt(2.0)
        return self.a_max

    @property
    def dt(self) -> float:
        """Step length [s] of the kinodynamic model: dt = sqrt(2c / a_axis)."""
        return math.sqrt(2.0 * self.cell_size / self.a_axis)

    @property
    def level_speed(self) -> float:
        """Physical speed of velocity level 1 [m/s] = 2c/dt."""
        return 2.0 * self.cell_size / self.dt

    @property
    def V_eff(self) -> int:
        if self.V is not None:
            return int(self.V)
        return max(1, int(math.floor(self.v_max / self.level_speed + 1e-9)))

    @property
    def v_level_max_phys(self) -> float:
        return self.V_eff * self.level_speed

    @property
    def step_dt(self) -> float:
        """Step length of the configured generator's motion model."""
        if self.generator == "A":
            return self.unit_dt if self.unit_dt is not None else self.cell_size / self.v_max
        return self.dt

    def with_(self, **kw: Any) -> "KinoParams":
        return replace(self, **kw)


def footprint_rect(half_x: int, half_y: int) -> tuple[tuple[int, int], ...]:
    return tuple(
        (dx, dy) for dy in range(-half_y, half_y + 1) for dx in range(-half_x, half_x + 1)
    )


def load_params(path: str | Path | None = None, **overrides: Any) -> KinoParams:
    """Load parameters from a YAML file (keys as in §4), then apply overrides."""
    data: dict[str, Any] = {}
    if path is not None:
        import yaml

        with open(path) as f:
            data = yaml.safe_load(f) or {}
    data.update(overrides)
    fp = data.get("footprint")
    if isinstance(fp, dict):
        data["footprint"] = footprint_rect(int(fp.get("half_x", 1)), int(fp.get("half_y", 1)))
    elif isinstance(fp, (list, tuple)):
        data["footprint"] = tuple((int(a), int(b)) for a, b in fp)
    known = set(KinoParams.__dataclass_fields__)
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown parameter(s): {sorted(unknown)}")
    return KinoParams(**data)
