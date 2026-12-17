"""Motion model, sweep / braking / reservation regions (design doc §3).

Two motion kinds share one interface:

* ``"accel"`` - the kinodynamic model of §3.1:  v' = v + a,  p' = p + (v + v').
* ``"unit"``  - the unit-time 4-connected model of baseline A: v = 0 always,
  p' = p + a with a in {stay, 4 neighbours}.  Its braking region is the
  footprint, so Brake-PIBT on this model is footprint-aware PIBT.
"""

from __future__ import annotations

from typing import NamedTuple

from .grid import KGrid
from .params import KinoParams


class AgentState(NamedTuple):
    px: int
    py: int
    vx: int = 0
    vy: int = 0


Action = tuple[int, int]
Config = tuple[AgentState, ...]  # hash/eq include velocity (§5.2)
Offsets = frozenset[tuple[int, int]]

ACCEL_ACTIONS: tuple[Action, ...] = tuple(
    (ax, ay) for ay in (-1, 0, 1) for ax in (-1, 0, 1)
)
UNIT_ACTIONS: tuple[Action, ...] = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))


def _sign(x: int) -> int:
    return (x > 0) - (x < 0)


class MotionModel:
    def __init__(self, grid: KGrid, params: KinoParams, kind: str | None = None):
        self.grid = grid
        self.params = params
        self.kind = kind if kind is not None else ("unit" if params.generator == "A" else "accel")
        if self.kind not in ("accel", "unit"):
            raise ValueError(self.kind)
        self.V = params.V_eff if self.kind == "accel" else 0
        self.F: Offsets = frozenset(params.footprint)
        self.actions: tuple[Action, ...] = (
            ACCEL_ACTIONS if self.kind == "accel" else UNIT_ACTIONS
        )
        self._sweep_rel: dict[tuple[int, int, int, int], Offsets] = {}
        self._B_rel: dict[tuple[int, int], Offsets] = {}
        self._R_rel: dict[tuple[int, int, int, int], Offsets] = {}
        self._abs_cache: dict[tuple, frozenset[int] | None] = {}
        self._passable = grid.passable
        self.W, self.H = grid.W, grid.H
        self._Rpad_rel: dict[tuple[int, int, int, int, int], Offsets] = {}
        # mode Ct (§12-16): exact time-indexed pairwise tests
        self.timed = params.validity == "time"
        self.ct = None
        if self.timed:
            from .ct import TimeChecker

            self.ct = TimeChecker(self, params.clearance_cells)

    # ---- kinematics ---------------------------------------------------------
    def next_v(self, vx: int, vy: int, a: Action) -> tuple[int, int] | None:
        if self.kind == "unit":
            return (0, 0)
        nvx, nvy = vx + a[0], vy + a[1]
        if abs(nvx) > self.V or abs(nvy) > self.V:
            return None
        return (nvx, nvy)

    def disp(self, vx: int, vy: int, a: Action) -> tuple[int, int] | None:
        """Displacement p' - p of one step; None if the action is invalid."""
        nv = self.next_v(vx, vy, a)
        if nv is None:
            return None
        if self.kind == "unit":
            return a
        return (vx + nv[0], vy + nv[1])

    def step(self, s: AgentState, a: Action) -> AgentState | None:
        nv = self.next_v(s.vx, s.vy, a)
        if nv is None:
            return None
        d = (a if self.kind == "unit" else (s.vx + nv[0], s.vy + nv[1]))
        return AgentState(s.px + d[0], s.py + d[1], nv[0], nv[1])

    def beta(self, s: AgentState) -> Action:
        """Braking action β(s): a = -sign(v) per axis (= wait when v = 0)."""
        return (-_sign(s.vx), -_sign(s.vy))

    def is_stopped(self, s: AgentState) -> bool:
        return s.vx == 0 and s.vy == 0

    # ---- relative regions (memoised per velocity / action) ------------------
    def _dilate_rect(self, x0: int, y0: int, x1: int, y1: int) -> set[tuple[int, int]]:
        out: set[tuple[int, int]] = set()
        for y in range(min(y0, y1), max(y0, y1) + 1):
            for x in range(min(x0, x1), max(x0, x1) + 1):
                for fx, fy in self.F:
                    out.add((x + fx, y + fy))
        return out

    def sweep_rel(self, vx: int, vy: int, a: Action) -> Offsets | None:
        key = (vx, vy, a[0], a[1])
        r = self._sweep_rel.get(key)
        if r is None:
            d = self.disp(vx, vy, a)
            if d is None:
                return None
            r = frozenset(self._dilate_rect(0, 0, d[0], d[1]))
            self._sweep_rel[key] = r
        return r

    def B_rel(self, vx: int, vy: int) -> Offsets:
        key = (vx, vy)
        r = self._B_rel.get(key)
        if r is None:
            if self.kind == "unit" or (vx == 0 and vy == 0):
                r = self.F
            else:
                acc: set[tuple[int, int]] = set()
                cx = cy = 0
                cvx, cvy = vx, vy
                while cvx != 0 or cvy != 0:
                    b = (-_sign(cvx), -_sign(cvy))
                    sw = self.sweep_rel(cvx, cvy, b)
                    assert sw is not None
                    acc.update((cx + ox, cy + oy) for ox, oy in sw)
                    d = self.disp(cvx, cvy, b)
                    assert d is not None
                    cx, cy = cx + d[0], cy + d[1]
                    cvx, cvy = cvx + b[0], cvy + b[1]
                r = frozenset(acc)
            self._B_rel[key] = r
        return r

    def R_rel(self, vx: int, vy: int, a: Action) -> Offsets | None:
        key = (vx, vy, a[0], a[1])
        r = self._R_rel.get(key)
        if r is None:
            sw = self.sweep_rel(vx, vy, a)
            if sw is None:
                return None
            d = self.disp(vx, vy, a)
            nv = self.next_v(vx, vy, a)
            assert d is not None and nv is not None
            b = self.B_rel(nv[0], nv[1])
            r = frozenset(sw | {(d[0] + ox, d[1] + oy) for ox, oy in b})
            self._R_rel[key] = r
        return r

    def R_pad_rel(self, vx: int, vy: int, a: Action, pad: int) -> Offsets | None:
        if pad <= 0:
            return self.R_rel(vx, vy, a)
        key = (vx, vy, a[0], a[1], pad)
        r = self._Rpad_rel.get(key)
        if r is None:
            base = self.R_rel(vx, vy, a)
            if base is None:
                return None
            r = frozenset((x + dx, y + dy) for x, y in base
                          for dx in range(-pad, pad + 1) for dy in range(-pad, pad + 1))
            self._Rpad_rel[key] = r
        return r

    # ---- absolute regions (cell ids; None if touching an obstacle) ----------
    def _absolute(self, px: int, py: int, rel: Offsets) -> frozenset[int] | None:
        W, H, P = self.W, self.H, self._passable
        out = []
        for ox, oy in rel:
            x, y = px + ox, py + oy
            if x < 0 or y < 0 or x >= W or y >= H or not P[y, x]:
                return None
            out.append(y * W + x)
        return frozenset(out)

    def sweep_cells(self, s: AgentState, a: Action) -> frozenset[int] | None:
        key = (0, s, a)
        if key in self._abs_cache:
            return self._abs_cache[key]
        rel = self.sweep_rel(s.vx, s.vy, a)
        r = None if rel is None else self._absolute(s.px, s.py, rel)
        self._abs_cache[key] = r
        return r

    def B_cells(self, s: AgentState) -> frozenset[int] | None:
        key = (1, s)
        if key in self._abs_cache:
            return self._abs_cache[key]
        r = self._absolute(s.px, s.py, self.B_rel(s.vx, s.vy))
        self._abs_cache[key] = r
        return r

    def R_cells(self, s: AgentState, a: Action) -> frozenset[int] | None:
        key = (2, s, a)
        if key in self._abs_cache:
            return self._abs_cache[key]
        rel = self.R_rel(s.vx, s.vy, a)
        r = None if rel is None else self._absolute(s.px, s.py, rel)
        self._abs_cache[key] = r
        return r

    def R_lookup_cells(self, s: AgentState, a: Action, pad: int) -> frozenset[int] | None:
        """R(s, a) dilated by ``pad`` cells, clipped to the map (neighbour lookup only)."""
        if pad <= 0:
            return self.R_cells(s, a)
        key = (4, s, a, pad)
        if key in self._abs_cache:
            return self._abs_cache[key]
        rel = self.R_pad_rel(s.vx, s.vy, a, pad)
        r = None
        if rel is not None:
            W, H = self.W, self.H
            r = frozenset((s.py + oy) * W + s.px + ox for ox, oy in rel
                          if 0 <= s.px + ox < W and 0 <= s.py + oy < H)
        self._abs_cache[key] = r
        return r

    def footprint_cells(self, s: AgentState) -> frozenset[int] | None:
        key = (3, s.px, s.py)
        if key in self._abs_cache:
            return self._abs_cache[key]
        r = self._absolute(s.px, s.py, self.F)
        self._abs_cache[key] = r
        return r

    def valid_actions(self, s: AgentState, safe: bool) -> list[Action]:
        """Actions within the velocity limit whose region avoids static obstacles.

        ``safe=True`` checks the reservation region R(s, a) (mode C, approved
        interpretation of §3.6); ``safe=False`` checks only the sweep (mode B).
        """
        out = []
        for a in self.actions:
            cells = self.R_cells(s, a) if safe else self.sweep_cells(s, a)
            if cells is not None:
                out.append(a)
        return out

    # ---- invariant ----------------------------------------------------------
    def invariant(self, Q: Config) -> bool:
        """I(Q) (§3.5, §12-1), or I_T(Q) in mode Ct (§12-16 Ct-4)."""
        if self.ct is not None:
            return self.ct.invariant(Q)
        return self.invariant_static(Q)

    def invariant_static(self, Q: Config) -> bool:
        """I(Q): braking regions pairwise disjoint and obstacle-free (§3.5, §12-1)."""
        seen: set[int] = set()
        for s in Q:
            b = self.B_cells(s)
            if b is None or not seen.isdisjoint(b):
                return False
            seen |= b
        return True


def apply_actions(model: MotionModel, Q: Config, actions: list[Action]) -> Config:
    out = []
    for s, a in zip(Q, actions):
        ns = model.step(s, a)
        assert ns is not None
        out.append(ns)
    return tuple(out)


def infer_actions(Q: Config, Q2: Config, kind: str = "accel") -> list[Action]:
    if kind == "unit":
        return [(b.px - a.px, b.py - a.py) for a, b in zip(Q, Q2)]
    return [(b.vx - a.vx, b.vy - a.vy) for a, b in zip(Q, Q2)]
