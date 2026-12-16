"""Heuristic h_i(s) (design doc §5.3).

``exact``: minimum number of steps from s to (g_i, v = 0) ignoring other agents,
computed by a reverse BFS over the (p, v) state space.  A transition is valid
when its sweep avoids static obstacles (this makes h a lower bound for both
mode B and mode C).  The reverse graph is built once per map/model in CSR form
with numpy, and each goal's BFS is vectorised over the frontier.  Tables are
kept in an LRU cache keyed by goal cell.

``approx``: ceil(dist_BFS(p) / (2V)) + max(|vx|, |vy|) with dist_BFS a
4-connected BFS over footprint-feasible centres.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict, deque

import numpy as np

from .grid import shift_bool
from .motion import AgentState, MotionModel

INF = np.int32(1 << 29)


class HeuristicTable:
    def __init__(self, model: MotionModel, kind: str = "exact", capacity: int = 512):
        self.model = model
        self.kind = kind
        self.capacity = capacity
        self.V = model.V
        self.nv = 2 * self.V + 1
        self.H, self.W = model.H, model.W
        self.HW = self.H * self.W
        self._cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self.build_time = 0.0
        self.bfs_time_total = 0.0
        self.n_bfs = 0
        self.fp_ok = model.grid.footprint_ok_mask(model.F)
        if kind == "exact":
            self._build_reverse_graph()
        elif kind != "approx":
            raise ValueError(kind)

    # --------------------------------------------------------------- indexing
    def sidx(self, px: int, py: int, vx: int, vy: int) -> int:
        return ((vy + self.V) * self.nv + (vx + self.V)) * self.HW + py * self.W + px

    def _build_reverse_graph(self) -> None:
        t0 = time.perf_counter()
        m, V, nv, W, H, HW = self.model, self.V, self.nv, self.W, self.H, self.HW
        ys, xs = np.mgrid[0:H, 0:W]
        srcs, dsts = [], []
        vrange = range(-V, V + 1)
        for vy in vrange:
            for vx in vrange:
                for a in m.actions:
                    d = m.disp(vx, vy, a)
                    if d is None:
                        continue
                    nv_ = m.next_v(vx, vy, a)
                    # sweep obstacle-free <=> footprint-ok at every cell of bbox(0, d)
                    ok = np.ones((H, W), dtype=bool)
                    for qy in range(min(0, d[1]), max(0, d[1]) + 1):
                        for qx in range(min(0, d[0]), max(0, d[0]) + 1):
                            ok &= shift_bool(self.fp_ok, qx, qy)
                    if not ok.any():
                        continue
                    py, px = ys[ok], xs[ok]
                    base_s = ((vy + V) * nv + (vx + V)) * HW
                    base_d = ((nv_[1] + V) * nv + (nv_[0] + V)) * HW
                    srcs.append(base_s + py * W + px)
                    dsts.append(base_d + (py + d[1]) * W + (px + d[0]))
        src = np.concatenate(srcs).astype(np.int64)
        dst = np.concatenate(dsts).astype(np.int64)
        nS = nv * nv * HW
        order = np.argsort(dst, kind="stable")
        self.rev_indices = src[order].astype(np.int32)
        counts = np.bincount(dst, minlength=nS)
        self.rev_indptr = np.zeros(nS + 1, dtype=np.int64)
        np.cumsum(counts, out=self.rev_indptr[1:])
        self.nS = nS
        self.n_edges = int(src.size)
        self.build_time = time.perf_counter() - t0

    # ------------------------------------------------------------------ tables
    def table(self, goal: tuple[int, int]) -> np.ndarray:
        t = self._cache.get(goal)
        if t is not None:
            self._cache.move_to_end(goal)
            return t
        t0 = time.perf_counter()
        t = self._bfs_exact(goal) if self.kind == "exact" else self._bfs_pos(goal)
        self.bfs_time_total += time.perf_counter() - t0
        self.n_bfs += 1
        self._cache[goal] = t
        if len(self._cache) > self.capacity:
            self._cache.popitem(last=False)
        return t

    def _bfs_exact(self, goal: tuple[int, int]) -> np.ndarray:
        dist = np.full(self.nS, INF, dtype=np.int32)
        gx, gy = goal
        if not self.fp_ok[gy, gx]:
            return dist
        g = self.sidx(gx, gy, 0, 0)
        dist[g] = 0
        frontier = np.array([g], dtype=np.int64)
        d = 0
        indptr, indices = self.rev_indptr, self.rev_indices
        while frontier.size:
            starts = indptr[frontier]
            lens = indptr[frontier + 1] - starts
            total = int(lens.sum())
            if total == 0:
                break
            offs = np.arange(total) - np.repeat(np.cumsum(lens) - lens, lens)
            preds = indices[np.repeat(starts, lens) + offs]
            preds = preds[dist[preds] == INF]
            preds = np.unique(preds)
            d += 1
            dist[preds] = d
            frontier = preds.astype(np.int64)
        return dist

    def _bfs_pos(self, goal: tuple[int, int]) -> np.ndarray:
        dist = np.full(self.HW, INF, dtype=np.int32)
        gx, gy = goal
        if not self.fp_ok[gy, gx]:
            return dist
        dist[gy * self.W + gx] = 0
        q = deque([(gx, gy)])
        while q:
            x, y = q.popleft()
            dd = dist[y * self.W + x] + 1
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= nx < self.W and 0 <= ny < self.H and self.fp_ok[ny, nx]:
                    k = ny * self.W + nx
                    if dist[k] > dd:
                        dist[k] = dd
                        q.append((nx, ny))
        return dist

    def h(self, goal: tuple[int, int], s: AgentState) -> int:
        t = self.table(goal)
        if self.kind == "exact":
            if not (0 <= s.px < self.W and 0 <= s.py < self.H):
                return int(INF)
            return int(t[self.sidx(s.px, s.py, s.vx, s.vy)])
        d = int(t[s.py * self.W + s.px])
        if d >= INF:
            return int(INF)
        vmax = max(abs(s.vx), abs(s.vy))
        return math.ceil(d / max(1, 2 * self.V)) + vmax
