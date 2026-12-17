"""Time-indexed validity, mode Ct (design doc §12-16).

Trajectories (Ct-1, Ct-2)
    Within step t an agent's centre moves per axis as
        x(τ) = c0 + c1 τ + c2 τ²,  τ ∈ [0, 1]
    with integer coefficients: c1 = 2v, c2 = v' - v on the "accel" model and
    c1 = x' - x, c2 = 0 on the "unit" model.  T(s, a) is one step with a, then
    β until standstill, then rest forever.  T(s, β(s)) = T_β(s).

Collision (Ct-3)
    Agents i, j collide at time t iff |x_i - x_j| < w_x - δ and |y_i - y_j| < w_y - δ,
    w = footprint width (+ clearance_cells).  Within one step the differences are
    quadratics in τ with integer coefficients; the set where each inequality holds
    is found from the roots of d(τ) = ±(w - δ), and the two sets are intersected by
    testing the midpoint of every sub-interval between consecutive breakpoints.

Broad phase (Ct-5)
    The static reservation region R(s, a) of §3.6 covers T(s, a) for all time
    (each step is monotone per axis, so the continuous footprint stays inside the
    dilated bounding rectangle).  Pairs with disjoint R (dilated by
    ceil(clearance_cells) when clearance > 0) never collide, so only pairs whose R
    overlap need the exact test.  Hence Ct is never stricter than mode C.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:  # pragma: no cover
    from .motion import Action, AgentState, MotionModel

DELTA = 1e-6  # [cells] numerical tolerance (Ct-3)

# a segment: (x0, x1coef, x2coef, y0, y1coef, y2coef), coordinates relative to the start
Seg = tuple[int, int, int, int, int, int]
Traj = tuple[tuple[Seg, ...], tuple[int, int]]  # segments, final rest position (relative)


def _sign(x: int) -> int:
    return (x > 0) - (x < 0)


def _axis_set_breaks(A: float, B: int, C: int, W: float, out: list[float]) -> None:
    """Append roots in (0, 1) of A + B τ + C τ² = ±W."""
    for rhs in (W, -W):
        a0 = A - rhs
        if C == 0:
            if B != 0:
                r = -a0 / B
                if 0.0 < r < 1.0:
                    out.append(r)
            continue
        disc = B * B - 4.0 * C * a0
        if disc < 0.0:
            continue
        sq = math.sqrt(disc)
        # numerically stable pair of roots
        q = -0.5 * (B + (sq if B >= 0 else -sq))
        roots = []
        if q != 0.0:
            roots.append(q / C)
            roots.append(a0 / q)
        else:
            roots.append(0.0)
        for r in roots:
            if 0.0 < r < 1.0:
                out.append(r)


def step_collides(Ax: float, Bx: int, Cx: int, Ay: float, By: int, Cy: int,
                  Wx: float, Wy: float) -> bool:
    """True iff ∃ τ ∈ [0, 1]: |Ax + Bx τ + Cx τ²| < Wx and |Ay + By τ + Cy τ²| < Wy."""
    # quick rejection: a lower bound of |d| over the whole step
    if abs(Ax) - abs(Bx) - abs(Cx) >= Wx or abs(Ay) - abs(By) - abs(Cy) >= Wy:
        return False
    br = [0.0, 1.0]
    _axis_set_breaks(Ax, Bx, Cx, Wx, br)
    _axis_set_breaks(Ay, By, Cy, Wy, br)
    br.sort()
    for k in range(len(br) - 1):
        a, b = br[k], br[k + 1]
        if b - a <= 0.0:
            continue
        t = 0.5 * (a + b)
        if abs(Ax + (Bx + Cx * t) * t) < Wx and abs(Ay + (By + Cy * t) * t) < Wy:
            return True
    return False


class TimeChecker:
    """Exact pairwise trajectory tests for one motion model (mode Ct)."""

    def __init__(self, model: "MotionModel", clearance: float = 0.0):
        self.m = model
        F = model.F
        xs = [dx for dx, _ in F]
        ys = [dy for _, dy in F]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        rect = {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
        if set(F) != rect:
            raise ValueError("mode Ct needs a rectangular footprint (Ct-1)")
        self.clearance = float(clearance)
        # all agents share one footprint: w = sum of the two half-widths = width
        self.Wx = (x1 - x0 + 1) + self.clearance - DELTA
        self.Wy = (y1 - y0 + 1) + self.clearance - DELTA
        self.pad = int(math.ceil(self.clearance - 1e-12)) if self.clearance > 0 else 0
        self._traj: dict[tuple[int, int, int, int], Traj] = {}
        self._pair: dict[tuple, bool] = {}
        self.pair_tests = 0  # exact tests actually evaluated (cache misses)
        self.pair_queries = 0

    # ------------------------------------------------------------ trajectories
    def traj_rel(self, vx: int, vy: int, a: "Action") -> Traj | None:
        key = (vx, vy, a[0], a[1])
        r = self._traj.get(key)
        if r is not None:
            return r
        m = self.m
        segs: list[Seg] = []
        x = y = 0
        cvx, cvy = vx, vy
        act = a
        first = True
        while first or cvx != 0 or cvy != 0:
            nv = m.next_v(cvx, cvy, act)
            if nv is None:
                return None
            d = m.disp(cvx, cvy, act)
            assert d is not None
            if m.kind == "unit":
                segs.append((x, d[0], 0, y, d[1], 0))
            else:
                segs.append((x, 2 * cvx, nv[0] - cvx, y, 2 * cvy, nv[1] - cvy))
            x, y = x + d[0], y + d[1]
            cvx, cvy = nv
            act = (-_sign(cvx), -_sign(cvy))
            first = False
            if m.kind == "unit":
                break
        r = (tuple(segs), (x, y))
        self._traj[key] = r
        return r

    def traj_collide(self, Ti: Traj, Tj: Traj, ox: int, oy: int) -> bool:
        """Do trajectories Ti (start at origin) and Tj (start at (ox, oy)) collide?"""
        si, (fxi, fyi) = Ti
        sj, (fxj, fyj) = Tj
        Wx, Wy = self.Wx, self.Wy
        ni, nj = len(si), len(sj)
        rest_i = (fxi, 0, 0, fyi, 0, 0)
        rest_j = (fxj, 0, 0, fyj, 0, 0)
        for t in range(max(ni, nj)):
            a = si[t] if t < ni else rest_i
            b = sj[t] if t < nj else rest_j
            if step_collides(ox + b[0] - a[0], b[1] - a[1], b[2] - a[2],
                             oy + b[3] - a[3], b[4] - a[4], b[5] - a[5], Wx, Wy):
                return True
        return abs(ox + fxj - fxi) < Wx and abs(oy + fyj - fyi) < Wy

    def collide(self, si: "AgentState", ai: "Action", sj: "AgentState", aj: "Action") -> bool:
        """Exact test of T(si, ai) against T(sj, aj) over t ∈ [0, ∞)."""
        self.pair_queries += 1
        key = (sj.px - si.px, sj.py - si.py, si.vx, si.vy, ai, sj.vx, sj.vy, aj)
        r = self._pair.get(key)
        if r is None:
            Ti = self.traj_rel(si.vx, si.vy, ai)
            Tj = self.traj_rel(sj.vx, sj.vy, aj)
            if Ti is None or Tj is None:
                raise ValueError("invalid action in trajectory test")
            r = self.traj_collide(Ti, Tj, key[0], key[1])
            self.pair_tests += 1
            if len(self._pair) > 400_000:
                self._pair.clear()
            self._pair[key] = r
        return r

    # ------------------------------------------------------------ broad phase
    def lookup_cells(self, s: "AgentState", a: "Action") -> frozenset[int] | None:
        """Cells to look up for neighbours of T(s, a): R(s, a), padded for clearance."""
        return self.m.R_lookup_cells(s, a, self.pad)

    # ------------------------------------------------------------ invariant
    def invariant(self, Q: Sequence["AgentState"]) -> bool:
        """I_T(Q) (Ct-4): every B obstacle-free and braking trajectories pairwise apart."""
        m = self.m
        own: dict[int, list[int]] = {}
        for i, s in enumerate(Q):
            if m.B_cells(s) is None:
                return False
            look = self.lookup_cells(s, m.beta(s))
            assert look is not None
            cand: set[int] = set()
            for c in look:
                l = own.get(c)
                if l:
                    cand.update(l)
            for j in cand:
                if self.collide(Q[j], m.beta(Q[j]), s, m.beta(s)):
                    return False
            for c in m.B_cells(s):  # type: ignore[union-attr]
                own.setdefault(c, []).append(i)
        return True

    def transition_ok(self, Q: Sequence["AgentState"], acts: Sequence["Action"]) -> bool:
        """Ct-5 with the generator's own (closed-form) test; used for assertions."""
        m = self.m
        own: dict[int, list[int]] = {}
        for i, (s, a) in enumerate(zip(Q, acts)):
            R = m.R_cells(s, a)
            if R is None:
                return False
            look = self.lookup_cells(s, a)
            cand: set[int] = set()
            for c in look:  # type: ignore[union-attr]
                l = own.get(c)
                if l:
                    cand.update(l)
            for j in cand:
                if self.collide(Q[j], acts[j], s, a):
                    return False
            for c in R:
                own.setdefault(c, []).append(i)
        return True
