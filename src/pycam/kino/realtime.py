"""Real-time lifelong loop (design doc §8).

Pipeline: while the robots execute Q_k -> Q_{k+1}, the planner searches from the
committed Q_{k+1} and must commit Q_{k+2} within one cycle (1 / replan_hz).

* commit = next configuration of the best LaCAM solution, otherwise the root
  child with minimum h (§12-2), otherwise the generator itself; if even that
  fails (only possible with root constraints) or the cycle overran, β(Q_{k+1})
  for every agent, which is valid and keeps I by the lemma (§3.5).
* mode C: I(Q_{k+2}) is asserted every cycle; pure B is rejected (§8).
* a robot whose tracking error exceeds ``tracking_margin_cells`` is an anomaly:
  β is forced for it in the next commit and the event is logged.  In mode Ct
  (§12-16 Ct-8) agents may share space at different times, so β is also forced
  for every agent whose reservation region in the transition being executed
  overlaps that of a braking agent (transitive closure).
* delay injection (I3): extra wall time inside a planning cycle, and per-agent
  execution lag.  Delays are only measured, never compensated.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .generators import PlanContext, make_generator
from .grid import KGrid, parity_class, random_free_cells
from .heuristic import HeuristicTable
from .lacam import KinoLaCAM
from .motion import AgentState, Config, MotionModel, infer_actions
from .params import KinoParams
from . import verify


class InvariantViolation(RuntimeError):
    pass


@dataclass
class DelaySpec:
    plan_delay_s: dict[int, float] = field(default_factory=dict)  # step -> extra seconds
    agent_lag: list[tuple[int, int, int, float]] = field(default_factory=list)  # (i, k0, k1, lag [steps])


@dataclass
class StepRecord:
    k: int
    t_first_ms: float  # time until a valid next config was available
    t_cycle_ms: float  # whole cycle incl. injected delay
    overrun: bool
    source: str  # "solution" | "min_h_child" | "generator" | "beta"
    lowlevel: int
    deadends: int
    nodes: int
    anomalies: list[int]
    tasks_done: int
    violation: str | None = None
    t_house_ms: float = 0.0  # housekeeping after the commit (tree teardown, young-gen GC)
    forced: list[int] = field(default_factory=list)  # agents forced to β (anomalies + closure)


def _pos(s: AgentState, s2: AgentState, tau: float, kind: str) -> tuple[float, float]:
    if kind == "unit":
        return (s.px + (s2.px - s.px) * tau, s.py + (s2.py - s.py) * tau)
    return tuple(  # type: ignore[return-value]
        p + 2 * v * tau + (v2 - v) * tau * tau
        for p, v, v2 in ((s.px, s.vx, s2.vx), (s.py, s.vy, s2.vy)))


class RealTimeRunner:
    def __init__(self, grid: KGrid, params: KinoParams, n_agents: int, seed: int = 0,
                 delay: DelaySpec | None = None, verify_each_step: bool = True,
                 log_regions: bool = False, snapshot_dir: str | Path | None = None,
                 flg_star: bool = True, htab: HeuristicTable | None = None,
                 model: MotionModel | None = None):
        if params.generator == "B":
            raise ValueError("pure generator B gives no safe-stop guarantee and is not "
                             "allowed in the real-time loop (§8); use B_with_invariant")
        self.grid, self.p = grid, params
        self.m = model or MotionModel(grid, params)
        self.kind = self.m.kind
        self.htab = htab or HeuristicTable(self.m, params.heuristic, capacity=1024)
        self.rng = np.random.default_rng(seed)
        self.delay = delay or DelaySpec()
        self.verify_each_step = verify_each_step
        self.log_regions = log_regions
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        self.budget_s = 1.0 / params.replan_hz

        stations = list(grid.pickups) + list(grid.deliveries)
        if not stations:
            raise ValueError("map has no stations")
        par = parity_class(stations[0])
        if any(parity_class(c) != par for c in stations):
            raise ValueError("stations must share one parity class (rest-to-rest parity)")
        starts = random_free_cells(grid, params.footprint, n_agents, self.rng, parity=par)
        Q0: Config = tuple(AgentState(x, y) for x, y in starts)
        self.next_kind = [int(self.rng.integers(2)) for _ in range(n_agents)]  # 0 pickup, 1 delivery
        self.goals: list[tuple[int, int]] = [(0, 0)] * n_agents
        self.assigned_at = [0] * n_agents
        for i in range(n_agents):
            self._assign(i, Q0, k=0)
        # warm-up: one heuristic table per station (excluded from timing)
        t0 = time.perf_counter()
        for c in stations:
            self.htab.table(c)
        self.warmup_s = time.perf_counter() - t0

        self.ctx = PlanContext(self.m, self.htab, params, self.goals, self.rng)
        self.gen = make_generator(self.ctx, params.generator)
        self.lacam = KinoLaCAM(self.ctx, self.gen, flg_star=flg_star)
        self.history: list[Config] = [Q0, Q0]  # Q_0 (executing from) and committed Q_1
        self.records: list[StepRecord] = []
        self.anomaly_log: list[tuple[int, int, float]] = []  # (k, agent, error cells)
        self.region_log: list[list[tuple[frozenset[int], frozenset[int]]]] = []
        self.tasks_done = 0
        self.k = 0
        if not self.m.invariant(Q0):
            raise InvariantViolation("start configuration violates I")

    # ----------------------------------------------------------------- tasks
    def _assign(self, i: int, Q: Config, k: int) -> None:
        pool = self.grid.pickups if self.next_kind[i] == 0 else self.grid.deliveries
        taken = {g for j, g in enumerate(self.goals) if j != i}
        free = [c for c in pool if c not in taken and c != (Q[i].px, Q[i].py)]
        cand = free or [c for c in pool if c != (Q[i].px, Q[i].py)] or list(pool)
        self.goals[i] = cand[int(self.rng.integers(len(cand)))]
        self.next_kind[i] ^= 1
        self.assigned_at[i] = k

    def _update_tasks(self, Q: Config) -> None:
        for i, s in enumerate(Q):
            if s.vx == 0 and s.vy == 0 and (s.px, s.py) == self.goals[i]:
                self.tasks_done += 1
                self._assign(i, Q, self.k)

    # ------------------------------------------------------------- tracking
    def _lag_of(self, i: int, k: int) -> float:
        lag = 0.0
        for j, k0, k1, l in self.delay.agent_lag:
            if j == i and k0 <= k < k1:
                lag = max(lag, l)
        return lag

    def _tracking_errors(self) -> dict[int, float]:
        """Error between the plan and the lagging robot during Q_k -> Q_{k+1}."""
        out = {}
        H = self.history
        k = len(H) - 2
        for i in range(len(H[0])):
            lag = self._lag_of(i, self.k)
            if lag <= 0:
                continue
            err = 0.0
            for tau in np.linspace(0.0, 1.0, 9):
                t_plan, t_real = k + tau, max(0.0, k + tau - lag)
                a = self._plan_pos(i, t_plan)
                b = self._plan_pos(i, t_real)
                err = max(err, float(np.hypot(a[0] - b[0], a[1] - b[1])))
            out[i] = err
        return out

    def brake_closure(self, seeds: list[int]) -> list[int]:
        """Agents to brake with ``seeds``: transitive closure of "reservation regions
        overlap in the transition being executed" (Ct-8).  In mode C regions are
        disjoint, so this returns ``seeds``."""
        if not self.m.timed:
            return sorted(set(seeds))
        Qa, Qb = self.history[-2], self.history[-1]
        acts = infer_actions(Qa, Qb, self.kind)
        pad = self.m.ct.pad
        regs = [self.m.R_lookup_cells(s, a, pad) for s, a in zip(Qa, acts)]
        own: dict[int, list[int]] = {}
        for j, s in enumerate(Qa):
            for c in self.m.R_cells(s, acts[j]):
                own.setdefault(c, []).append(j)
        out = set(seeds)
        stack = list(seeds)
        while stack:
            i = stack.pop()
            for c in regs[i]:
                for j in own.get(c, ()):
                    if j not in out:
                        out.add(j)
                        stack.append(j)
        return sorted(out)

    def _plan_pos(self, i: int, t: float) -> tuple[float, float]:
        H = self.history
        j = min(int(np.floor(t)), len(H) - 2)
        return _pos(H[j][i], H[j + 1][i], t - j, self.kind)

    # ------------------------------------------------------------------ step
    def step(self) -> StepRecord:
        Q1 = self.history[-1]  # committed, planning root
        self._update_tasks(Q1)
        cyc0 = time.perf_counter()
        extra = self.delay.plan_delay_s.get(self.k, 0.0)
        if extra:
            time.sleep(extra)

        errs = self._tracking_errors()
        anomalies = [i for i, e in errs.items() if e > self.p.tracking_margin_cells]
        for i in anomalies:
            self.anomaly_log.append((self.k, i, errs[i]))
        forced = self.brake_closure(anomalies) if anomalies else []
        cons = {i: self.m.beta(Q1[i]) for i in forced}

        pri = [float(self.k - self.assigned_at[i]) for i in range(len(Q1))]
        L = self.lacam
        n0, l0, d0 = L.stats.nodes, L.stats.lowlevel, L.stats.deadends
        L.reset(Q1, cons, pri)
        deadline = cyc0 + self.budget_s * 0.9
        t_first = None
        while time.perf_counter() < deadline and L.OPEN and len(L.root.neighbors) == 0:
            L.search(deadline, max_lowlevel=1)
        if L.root.neighbors:
            t_first = time.perf_counter() - cyc0
        L.search(deadline)
        Q2 = None
        source = "beta"
        if L.N_goal is not None:
            Q2, source = L.next_config(), "solution"
        elif L.root.neighbors:
            Q2, source = L.next_config(), "min_h_child"
        if Q2 is None:
            Q2 = self.gen.generate(Q1, cons, L.root.order)
            source = "generator"
            if t_first is None and Q2 is not None:
                t_first = time.perf_counter() - cyc0
        t_cycle = time.perf_counter() - cyc0
        overrun = t_cycle > self.budget_s
        if Q2 is None or overrun:
            if Q2 is None and self.snapshot_dir is not None:
                self._snapshot(Q1, f"deadend_k{self.k:05d}.png")
            Q2 = tuple(self.m.step(s, self.m.beta(s)) for s in Q1)
            source = "beta"
        if t_first is None:
            t_first = t_cycle

        violation = None
        if self.kind == "accel" or self.verify_each_step:
            if not self.m.invariant(Q2):
                raise InvariantViolation(f"step {self.k}: committed configuration violates I")
        if self.verify_each_step:
            if self.m.timed:
                violation = verify.check_transition_time(
                    self.grid.passable, self.p.footprint, Q1, Q2, self.kind, self.m.V,
                    self.p.clearance_cells)
                inv_ok = violation is not None or verify.check_invariant_time(
                    self.grid.passable, self.p.footprint, Q2, self.kind, self.p.clearance_cells)
            else:
                violation = verify.check_transition(self.grid.passable, self.p.footprint, Q1, Q2,
                                                    "C", self.kind, self.m.V)
                inv_ok = violation is not None or verify.check_invariant(
                    self.grid.passable, self.p.footprint, Q2, self.kind)
            if not inv_ok:
                violation = "independent invariant check failed"
        if self.log_regions:
            acts = infer_actions(Q1, Q2, self.kind)
            self.region_log.append([(self.m.R_cells(s, a), self.m.B_cells(s))
                                    for s, a in zip(Q1, acts)])
        self.history.append(Q2)
        # housekeeping outside the planning cycle: break the search graph's cycles so
        # reference counting frees it, then a young-generation collection.  Automatic
        # GC is disabled in run(): a full collection over the region caches took up to
        # ~200 ms and would otherwise land inside a cycle.
        h0 = time.perf_counter()
        for N in L.EXPLORED.values():
            N.neighbors.clear()
            N.parent = None
            N.tree.clear()
        L.EXPLORED.clear()
        L.OPEN.clear()
        gc.collect(0)
        t_house = time.perf_counter() - h0
        rec = StepRecord(self.k, t_first * 1e3, t_cycle * 1e3, overrun, source,
                         L.stats.lowlevel - l0, L.stats.deadends - d0, L.stats.nodes - n0,
                         anomalies, self.tasks_done, violation, t_house * 1e3, forced)
        self.records.append(rec)
        self.k += 1
        return rec

    def run(self, steps: int) -> list[StepRecord]:
        was = gc.isenabled()
        gc.collect()
        gc.freeze()  # maps, heuristic tables and warm caches are long-lived
        gc.disable()
        try:
            for _ in range(steps):
                self.step()
        finally:
            if was:
                gc.enable()
        return self.records

    # --------------------------------------------------------------- output
    def _snapshot(self, Q: Config, name: str) -> None:
        from .viz import draw_config

        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        draw_config(self.grid, self.m, Q, goals=self.goals,
                    path=self.snapshot_dir / name, title=f"{self.p.generator} k={self.k}")

    def state_log(self) -> dict[str, np.ndarray]:
        """(p, v, a) per step and agent, as arrays for np.savez (§10)."""
        H = np.asarray([[tuple(s) for s in Q] for Q in self.history], dtype=np.int16)
        acts = np.asarray([infer_actions(self.history[t], self.history[t + 1], self.kind)
                           for t in range(len(self.history) - 1)], dtype=np.int8)
        return {"states": H, "actions": acts}

    def summary(self) -> dict:
        rec = self.records
        tf = np.array([r.t_first_ms for r in rec])
        tc = np.array([r.t_cycle_ms for r in rec])
        sim_s = len(rec) * self.p.step_dt
        return {
            "steps": len(rec),
            "agents": len(self.history[0]),
            "tasks_done": self.tasks_done,
            "throughput_per_min": 60.0 * self.tasks_done / sim_s if sim_s else 0.0,
            "t_first_p50_ms": float(np.percentile(tf, 50)),
            "t_first_p95_ms": float(np.percentile(tf, 95)),
            "t_cycle_p50_ms": float(np.percentile(tc, 50)),
            "t_cycle_p95_ms": float(np.percentile(tc, 95)),
            "t_house_p95_ms": float(np.percentile([r.t_house_ms for r in rec], 95)),
            "overruns": int(sum(r.overrun for r in rec)),
            "beta_fallbacks": int(sum(r.source == "beta" for r in rec)),
            "solution_commits": int(sum(r.source == "solution" for r in rec)),
            "deadends": int(sum(r.deadends for r in rec)),
            "nodes": int(sum(r.nodes for r in rec)),
            "lowlevel": int(sum(r.lowlevel for r in rec)),
            "anomalies": len(self.anomaly_log),
            "forced_beta": int(sum(len(r.forced) for r in rec)),
            "push_attempts": self.gen.stats.push_attempts,
            "push_success": self.gen.stats.push_success,
            "violations": int(sum(r.violation is not None for r in rec)),
            "min_dist_m": verify.min_pairwise_distance(self.history, self.p.cell_size, self.kind),
            "accel_reversals": verify.accel_reversals(self.history, self.kind),
            "warmup_s": self.warmup_s,
        }
