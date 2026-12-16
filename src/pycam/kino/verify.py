"""Independent validators (design doc §9.1, U5 and U7).

Deliberately re-implemented WITHOUT using ``motion.py`` so that the validators
and the generators do not share bugs: regions are rasterised into numpy masks
with explicit loops, braking is simulated directly from the §3.4 definition,
and U7 re-derives accelerations from cell positions and physical units only.
States are any 4-tuples (px, py, vx, vy).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

State = Sequence[int]


def _sgn(x: int) -> int:
    return 1 if x > 0 else (-1 if x < 0 else 0)


class RegionRaster:
    def __init__(self, passable: np.ndarray, footprint):
        self.P = np.asarray(passable, dtype=bool)
        self.H, self.W = self.P.shape
        self.F = list(footprint)

    def rect(self, mask: np.ndarray, xa: int, ya: int, xb: int, yb: int) -> bool:
        """OR the footprint-dilated axis-aligned rectangle into mask.
        Returns False if any covered cell is outside the map."""
        x0, x1 = min(xa, xb), max(xa, xb)
        y0, y1 = min(ya, yb), max(ya, yb)
        inside = True
        for fx, fy in self.F:
            cx0, cx1, cy0, cy1 = x0 + fx, x1 + fx, y0 + fy, y1 + fy
            if cx0 < 0 or cy0 < 0 or cx1 >= self.W or cy1 >= self.H:
                inside = False
            mask[max(cy0, 0) : max(cy1 + 1, 0), max(cx0, 0) : max(cx1 + 1, 0)] = True
        return inside

    def blank(self) -> np.ndarray:
        return np.zeros((self.H, self.W), dtype=bool)

    def sweep(self, s: State, s2: State) -> tuple[np.ndarray, bool]:
        m = self.blank()
        ok = self.rect(m, s[0], s[1], s2[0], s2[1])
        return m, ok

    def brake(self, s: State) -> tuple[np.ndarray, bool]:
        """B(s) by direct simulation: apply a = -sign(v) until v = 0."""
        m = self.blank()
        x, y, vx, vy = s[0], s[1], s[2], s[3]
        ok = self.rect(m, x, y, x, y)
        guard = 0
        while vx != 0 or vy != 0:
            nvx, nvy = vx - _sgn(vx), vy - _sgn(vy)
            nx, ny = x + vx + nvx, y + vy + nvy
            ok &= self.rect(m, x, y, nx, ny)
            x, y, vx, vy = nx, ny, nvx, nvy
            guard += 1
            assert guard < 1000
        return m, ok


def kinematic_ok(s: State, s2: State, kind: str, V: int) -> str | None:
    if kind == "unit":
        if s[2] or s[3] or s2[2] or s2[3]:
            return "unit model with nonzero velocity"
        if abs(s2[0] - s[0]) + abs(s2[1] - s[1]) > 1:
            return "unit move longer than one cell"
        return None
    if abs(s2[2] - s[2]) > 1 or abs(s2[3] - s[3]) > 1:
        return "acceleration level > 1"
    if abs(s2[2]) > V or abs(s2[3]) > V:
        return "velocity level > V"
    if s2[0] - s[0] != s[2] + s2[2] or s2[1] - s[1] != s[3] + s2[3]:
        return "displacement != v + v'"
    return None


def check_transition(
    passable: np.ndarray, footprint, Q: Sequence[State], Q2: Sequence[State],
    mode: str, kind: str = "accel", V: int = 3,
) -> str | None:
    """Return None if Q -> Q2 satisfies §3.6 for ``mode`` ('B' or 'C'), else a reason."""
    if len(Q) != len(Q2):
        return "length mismatch"
    rr = RegionRaster(passable, footprint)
    count = np.zeros((rr.H, rr.W), dtype=np.int32)
    for i, (s, s2) in enumerate(zip(Q, Q2)):
        why = kinematic_ok(s, s2, kind, V)
        if why:
            return f"agent {i}: {why}"
        m, inside = rr.sweep(s, s2)
        if mode == "C":
            b, inside_b = rr.brake(s2) if kind == "accel" else rr.sweep(s2, s2)
            m |= b
            inside &= inside_b
        if not inside or (m & ~rr.P).any():
            return f"agent {i}: region hits a static obstacle"
        count += m
    if (count > 1).any():
        return "regions of two agents overlap"
    return None


def check_invariant(passable: np.ndarray, footprint, Q: Sequence[State], kind: str = "accel") -> bool:
    rr = RegionRaster(passable, footprint)
    count = np.zeros((rr.H, rr.W), dtype=np.int32)
    for s in Q:
        b, inside = rr.brake(s) if kind == "accel" else rr.sweep(s, s)
        if not inside or (b & ~rr.P).any():
            return False
        count += b
    return not (count > 1).any()


def check_solution(passable, footprint, configs, mode: str, kind: str = "accel", V: int = 3) -> str | None:
    for t in range(len(configs) - 1):
        why = check_transition(passable, footprint, configs[t], configs[t + 1], mode, kind, V)
        if why:
            return f"t={t}: {why}"
    return None


# ---------------------------------------------------------------- U7 (physics)
def physical_replay(
    configs: Sequence[Sequence[State]], c: float, dt: float, a_max: float,
    accel_limit_mode: str = "per_axis", v_max: float | None = None, tol: float = 1e-9,
) -> dict:
    """Replay each agent as per-axis constant-acceleration segments.

    For every step the acceleration is re-derived from positions alone:
    a = 2 (x1 - x0 - u0 dt) / dt^2 with u0 the physical start velocity, and the
    end velocity u0 + a dt must equal the next state's velocity (continuity).
    Returns maxima and a list of violations (empty = OK).
    """
    viol: list[str] = []
    a_lim_axis = a_max if accel_limit_mode == "per_axis" else None
    max_a = 0.0
    max_v = 0.0
    n = len(configs[0]) if configs else 0
    for i in range(n):
        for t in range(len(configs) - 1):
            s, s2 = configs[t][i], configs[t + 1][i]
            acc = []
            for ax_ in (0, 1):
                x0, x1 = s[ax_] * c, s2[ax_] * c
                u0 = s[2 + ax_] * 2.0 * c / dt
                u1_claim = s2[2 + ax_] * 2.0 * c / dt
                a = 2.0 * (x1 - x0 - u0 * dt) / (dt * dt)
                u1 = u0 + a * dt
                if abs(u1 - u1_claim) > 1e-6:
                    viol.append(f"agent {i} t={t} axis {ax_}: velocity discontinuity")
                acc.append(a)
                vpk = max(abs(u0), abs(u1))  # constant accel => extreme at an end
                max_v = max(max_v, vpk)
                if v_max is not None and vpk > v_max + tol:
                    viol.append(f"agent {i} t={t} axis {ax_}: speed {vpk:.3f} > {v_max}")
                if a_lim_axis is not None and abs(a) > a_lim_axis + tol:
                    viol.append(f"agent {i} t={t} axis {ax_}: accel {a:.3f} > {a_lim_axis}")
            an = math.hypot(acc[0], acc[1])
            max_a = max(max_a, an if accel_limit_mode == "norm" else max(map(abs, acc)))
            if accel_limit_mode == "norm" and an > a_max + tol:
                viol.append(f"agent {i} t={t}: |a| {an:.3f} > {a_max}")
    return {"max_accel": max_a, "max_speed": max_v, "violations": viol}


def sample_positions(configs, samples_per_step: int = 8, kind: str = "accel") -> np.ndarray:
    """Continuous centre positions [cells], shape (T*samples+1, N, 2)."""
    out = []
    T = len(configs)
    for t in range(T - 1):
        for k in range(samples_per_step):
            tau = k / samples_per_step
            row = []
            for s, s2 in zip(configs[t], configs[t + 1]):
                if kind == "unit":
                    row.append((s[0] + (s2[0] - s[0]) * tau, s[1] + (s2[1] - s[1]) * tau))
                else:
                    # x(tau) = x0 + 2 v tau + (v' - v) tau^2   (tau in [0, 1])
                    row.append(tuple(
                        s[a] + 2 * s[2 + a] * tau + (s2[2 + a] - s[2 + a]) * tau * tau
                        for a in (0, 1)))
            out.append(row)
    out.append([(s[0], s[1]) for s in configs[-1]])
    return np.asarray(out, dtype=float)


def min_pairwise_distance(configs, cell_size: float, kind: str = "accel", samples_per_step: int = 8) -> float:
    pos = sample_positions(configs, samples_per_step, kind)
    if pos.shape[1] < 2:
        return float("inf")
    best = float("inf")
    for k in range(pos.shape[0]):
        p = pos[k]
        d = np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        best = min(best, float(d.min()))
    return best * cell_size


def accel_reversals(configs, kind: str = "accel") -> int:
    """Number of sign reversals of per-axis acceleration (zeros skipped)."""
    if len(configs) < 2:
        return 0
    # unit model has no velocity state: count reversals of displacement instead
    n = len(configs[0])
    total = 0
    for i in range(n):
        for ax_ in (0, 1):
            last = 0
            for t in range(len(configs) - 1):
                if kind == "unit":
                    a = configs[t + 1][i][ax_] - configs[t][i][ax_]
                else:
                    a = configs[t + 1][i][2 + ax_] - configs[t][i][2 + ax_]
                if a != 0:
                    if last != 0 and a != last:
                        total += 1
                    last = a
    return total
