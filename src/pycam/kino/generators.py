"""Configuration generators (design doc §5.2 interface, §6, §7).

All generators implement ``generate(Q, constraints, order) -> Config | None``.

* ``BrakePIBT``         - generator C (§6).  On the "unit" motion model it is
                          also used for baseline A.
* ``ShortHorizonPIBT``  - generator B (§7.1), time-space reservations.
* ``ShortHorizonInvariantPIBT`` - mode ``B_with_invariant`` (§7.2): Brake-PIBT
                          whose candidate order comes from an L-step lookahead.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .grid import Cell
from .heuristic import HeuristicTable
from .motion import Action, AgentState, Config, MotionModel
from .params import KinoParams


@dataclass
class PlanContext:
    model: MotionModel
    htab: HeuristicTable
    params: KinoParams
    goals: list[Cell]
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    @property
    def goal_states(self) -> Config:
        return tuple(AgentState(g[0], g[1], 0, 0) for g in self.goals)

    def h(self, i: int, s: AgentState) -> int:
        return self.htab.h(self.goals[i], s)


@dataclass
class GenStats:
    calls: int = 0
    none: int = 0  # dead-ends (generator returned None)
    push_attempts: int = 0
    push_success: int = 0


class BrakePIBT:
    """Generator C: only produces configurations satisfying I (§3.5, §6.1)."""

    safe = True

    def __init__(self, ctx: PlanContext, beta_last: bool = False):
        self.ctx = ctx
        self.m = ctx.model
        self.beta_last = beta_last  # literal reading of §6.1 "move β to the end"
        self.stats = GenStats()

    # candidate actions for agent i at state s (constraint-free case)
    def candidates(self, i: int, s: AgentState) -> list[Action]:
        m, ctx = self.m, self.ctx
        rng = ctx.rng
        beta = m.beta(s)
        acts = m.valid_actions(s, safe=True)
        keyed = []
        for a in acts:
            if self.beta_last and a == beta:
                continue
            ns = m.step(s, a)
            keyed.append((ctx.h(i, ns), rng.random(), a))
        keyed.sort()
        out = [a for _, _, a in keyed]
        if beta not in out:  # β is always a candidate (last resort)
            out.append(beta)
        return out

    def generate(self, Q: Config, constraints: dict[int, Action], order: list[int]) -> Config | None:
        if self.m.ct is not None:
            return self._generate_time(Q, constraints, order)
        self.stats.calls += 1
        m = self.m
        n = len(Q)
        Bown: dict[int, int] = {}
        for j, s in enumerate(Q):
            b = m.B_cells(s)
            if b is None:
                raise ValueError(f"agent {j}: braking region hits an obstacle (I violated)")
            for c in b:
                Bown[c] = j
        resv: dict[int, int] = {}
        decided: list[Action | None] = [None] * n
        log: list[tuple[int, int]] = []  # (0, cell) reservation | (1, agent) decision
        stats = self.stats

        def undo(mark: int) -> None:
            while len(log) > mark:
                kind, x = log.pop()
                if kind == 0:
                    del resv[x]
                else:
                    decided[x] = None

        def pibt(i: int, parent: int | None) -> bool:
            s = Q[i]
            cands = [constraints[i]] if i in constraints else self.candidates(i, s)
            for a in cands:
                R = m.R_cells(s, a)
                if R is None:
                    continue
                if any(c in resv for c in R):
                    continue
                J = {Bown[c] for c in R if c in Bown}
                J.discard(i)
                J = {j for j in J if decided[j] is None}
                if any(Q[j].vx or Q[j].vy for j in J):
                    continue  # never push moving agents
                if len(J) > 1:
                    continue  # first version: push at most one agent
                if parent is not None and parent in J:
                    continue
                mark = len(log)
                for c in R:
                    resv[c] = i
                    log.append((0, c))
                decided[i] = a
                log.append((1, i))
                if J:
                    j = next(iter(J))
                    stats.push_attempts += 1
                    if not pibt(j, i):
                        undo(mark)
                        continue
                    stats.push_success += 1
                return True
            return False

        # constrained agents first: their fixed action must not be pre-empted
        seq = [i for i in order if i in constraints] + [i for i in order if i not in constraints]
        for i in seq:
            if decided[i] is not None:
                continue
            if not pibt(i, None):
                stats.none += 1
                self.last_fail = i
                return None
        return tuple(m.step(Q[i], decided[i]) for i in range(n))  # type: ignore[arg-type]


    def _generate_time(self, Q: Config, constraints: dict[int, Action],
                       order: list[int]) -> Config | None:
        """Brake-PIBT in mode Ct (§12-16 Ct-7).

        Same control flow as the static version; the conflict tests become
        trajectory tests (static R overlap is only the broad phase):
        * a decided agent k blocks action a of i iff T(Q_i, a) collides with T(Q_k, a_k);
        * J = undecided j whose braking trajectory T_β(Q_j) collides with T(Q_i, a).
        """
        self.stats.calls += 1
        m = self.m
        ct = m.ct
        n = len(Q)
        Bown: dict[int, list[int]] = {}
        betas = [m.beta(s) for s in Q]
        for j, s in enumerate(Q):
            b = m.B_cells(s)
            if b is None:
                raise ValueError(f"agent {j}: braking region hits an obstacle (I_T violated)")
            for c in b:
                Bown.setdefault(c, []).append(j)
        resv: dict[int, list[int]] = {}
        decided: list[Action | None] = [None] * n
        log: list[tuple[int, int]] = []  # (0, cell) reservation | (1, agent) decision
        stats = self.stats
        collide = ct.collide

        def undo(mark: int) -> None:
            while len(log) > mark:
                kind, x = log.pop()
                if kind == 0:
                    lst = resv[x]
                    lst.pop()
                    if not lst:
                        del resv[x]
                else:
                    decided[x] = None

        def pibt(i: int, parent: int | None) -> bool:
            s = Q[i]
            cands = [constraints[i]] if i in constraints else self.candidates(i, s)
            for a in cands:
                R = m.R_cells(s, a)
                if R is None:
                    continue
                look = ct.lookup_cells(s, a)
                near_dec: set[int] = set()
                near_und: set[int] = set()
                for c in look:
                    l = resv.get(c)
                    if l:
                        near_dec.update(l)
                    l = Bown.get(c)
                    if l:
                        near_und.update(l)
                if any(collide(Q[k], decided[k], s, a) for k in near_dec):  # type: ignore[arg-type]
                    continue
                near_und.discard(i)
                J = {j for j in near_und
                     if decided[j] is None and collide(Q[j], betas[j], s, a)}
                if any(Q[j].vx or Q[j].vy for j in J):
                    continue  # never push moving agents
                if len(J) > 1:
                    continue  # first version: push at most one agent
                if parent is not None and parent in J:
                    continue
                mark = len(log)
                for c in R:
                    resv.setdefault(c, []).append(i)
                    log.append((0, c))
                decided[i] = a
                log.append((1, i))
                if J:
                    j = next(iter(J))
                    stats.push_attempts += 1
                    if not pibt(j, i):
                        undo(mark)
                        continue
                    stats.push_success += 1
                return True
            return False

        seq = [i for i in order if i in constraints] + [i for i in order if i not in constraints]
        for i in seq:
            if decided[i] is not None:
                continue
            if not pibt(i, None):
                stats.none += 1
                self.last_fail = i
                return None
        return tuple(m.step(Q[i], decided[i]) for i in range(n))  # type: ignore[arg-type]


class _SequenceSource:
    """L-step action sequences per agent, sorted by h(terminal) + L (§7.1)."""

    def __init__(self, ctx: PlanContext, L: int, topk: int, first_safe: bool):
        self.ctx, self.L, self.topk, self.first_safe = ctx, L, topk, first_safe
        self.m = ctx.model
        self._cache: dict[tuple, list[tuple[tuple[Action, ...], tuple[AgentState, ...]]]] = {}

    def all_sequences(self, i: int, s: AgentState):
        key = (self.ctx.goals[i], s)
        r = self._cache.get(key)
        if r is not None:
            return r
        m, L = self.m, self.L
        seqs: list[tuple[int, float, tuple[Action, ...], tuple[AgentState, ...]]] = []

        def rec(st: AgentState, acts: tuple, states: tuple, depth: int) -> None:
            if depth == L:
                seqs.append((self.ctx.h(i, st) + L, self.ctx.rng.random(), acts, states))
                return
            for a in m.actions:
                ns = m.step(st, a)
                if ns is None:
                    continue
                ok = (m.R_cells(st, a) if (depth == 0 and self.first_safe) else m.sweep_cells(st, a))
                if ok is None:
                    continue
                rec(ns, acts + (a,), states + (ns,), depth + 1)

        rec(s, (), (s,), 0)
        seqs.sort(key=lambda x: (x[0], x[1]))
        r = [(acts, states) for _, _, acts, states in seqs]
        if len(self._cache) > 200000:
            self._cache.clear()
        self._cache[key] = r
        return r

    def top(self, i: int, s: AgentState):
        return self.all_sequences(i, s)[: self.topk]


class ShortHorizonInvariantPIBT(BrakePIBT):
    """B_with_invariant (§7.2): Brake-PIBT with lookahead-ordered first actions."""

    def __init__(self, ctx: PlanContext, beta_last: bool = False):
        super().__init__(ctx, beta_last)
        p = ctx.params
        self.src = _SequenceSource(ctx, p.horizon_L, p.topk_B, first_safe=True)

    def candidates(self, i: int, s: AgentState) -> list[Action]:
        beta = self.m.beta(s)
        out: list[Action] = []
        for acts, _ in self.src.top(i, s):
            a = acts[0]
            if a not in out and not (self.beta_last and a == beta):
                out.append(a)
        if beta not in out:
            out.append(beta)
        return out


class ShortHorizonPIBT:
    """Generator B (§7.1): time-space reservations over L steps, no safe stop."""

    safe = False

    def __init__(self, ctx: PlanContext):
        self.ctx = ctx
        self.m = ctx.model
        p = ctx.params
        self.L = p.horizon_L
        self.src = _SequenceSource(ctx, p.horizon_L, p.topk_B, first_safe=False)
        self.stats = GenStats()

    def generate(self, Q: Config, constraints: dict[int, Action], order: list[int]) -> Config | None:
        self.stats.calls += 1
        m, L = self.m, self.L
        n = len(Q)
        cur_own: dict[int, int] = {}
        for j, s in enumerate(Q):
            fp = m.footprint_cells(s)
            if fp is not None:
                for c in fp:
                    cur_own[c] = j
        resv: dict[tuple[int, int], int] = {}
        decided: list[Action | None] = [None] * n
        log: list[tuple[int, object]] = []
        stats = self.stats

        def undo(mark: int) -> None:
            while len(log) > mark:
                kind, x = log.pop()
                if kind == 0:
                    del resv[x]  # type: ignore[arg-type]
                else:
                    decided[x] = None  # type: ignore[index]

        def pibt(i: int, parent: int | None) -> bool:
            s = Q[i]
            if i in constraints:
                seqs = [sq for sq in self.src.all_sequences(i, s) if sq[0][0] == constraints[i]]
            else:
                seqs = self.src.top(i, s)
            for acts, states in seqs:
                tcells = []
                bad = False
                for t in range(L):
                    sw = m.sweep_cells(states[t], acts[t])
                    if sw is None or any((c, t) in resv for c in sw):
                        bad = True
                        break
                    tcells.append(sw)
                if bad:
                    continue
                J = {cur_own[c] for c in tcells[0] if c in cur_own}
                J.discard(i)
                J = {j for j in J if decided[j] is None}
                if len(J) > 1:
                    continue
                if parent is not None and parent in J:
                    continue
                mark = len(log)
                for t, cells in enumerate(tcells):
                    for c in cells:
                        resv[(c, t)] = i
                        log.append((0, (c, t)))
                decided[i] = acts[0]
                log.append((1, i))
                if J:
                    j = next(iter(J))
                    stats.push_attempts += 1
                    if not pibt(j, i):
                        undo(mark)
                        continue
                    stats.push_success += 1
                return True
            return False

        seq = [i for i in order if i in constraints] + [i for i in order if i not in constraints]
        for i in seq:
            if decided[i] is not None:
                continue
            if not pibt(i, None):
                stats.none += 1
                self.last_fail = i
                return None
        return tuple(m.step(Q[i], decided[i]) for i in range(n))  # type: ignore[arg-type]


def make_generator(ctx: PlanContext, name: str | None = None, beta_last: bool = False):
    name = name or ctx.params.generator
    if name in ("A", "C"):
        if name == "A" and ctx.model.kind != "unit":
            raise ValueError("generator A requires the unit motion model")
        return BrakePIBT(ctx, beta_last)
    if name == "B":
        return ShortHorizonPIBT(ctx)
    if name == "B_with_invariant":
        return ShortHorizonInvariantPIBT(ctx, beta_last)
    raise ValueError(name)
