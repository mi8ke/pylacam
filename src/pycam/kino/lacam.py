"""LaCAM* over (position, velocity) configurations (design doc §5).

Structure follows ``pycam.lacam`` (DFS high level, BFS low-level constraint
tree, Dijkstra rewiring for LaCAM*).  Changes required by §5.2:

* configurations are tuples of ``AgentState`` (hash includes velocity);
* goal = every agent at g_i with v = 0;
* a low-level constraint fixes agent i's *action* a_i (≤ 9 children);
* the edge cost counts agents that are not resting at their goal
  (an agent on its goal with v ≠ 0 counts as off-goal).

The same object is used for one-shot planning (``solve``) and as the anytime
search of the real-time loop (``reset`` / ``search`` / ``next_config``).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

from .generators import PlanContext
from .heuristic import INF
from .motion import Action, AgentState, Config

BIG = int(INF)


@dataclass
class LowNode:
    who: list[int] = field(default_factory=list)
    what: list[Action] = field(default_factory=list)
    depth: int = 0

    def child(self, i: int, a: Action) -> "LowNode":
        return LowNode(self.who + [i], self.what + [a], self.depth + 1)


class HighNode:
    __slots__ = ("Q", "order", "parent", "tree", "g", "h", "f", "neighbors")

    def __init__(self, Q: Config, order: list[int], parent: "HighNode | None", g: int, h: int):
        self.Q = Q
        self.order = order
        self.parent = parent
        self.tree: deque[LowNode] = deque([LowNode()])
        self.g = g
        self.h = h
        self.f = g + h
        self.neighbors: set[HighNode] = set()

    def __hash__(self) -> int:
        return hash(self.Q)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, HighNode) and self.Q == other.Q


@dataclass
class SearchStats:
    nodes: int = 0  # high-level nodes created
    lowlevel: int = 0  # low-level nodes popped (= generator calls)
    deadends: int = 0  # generator returned None


class KinoLaCAM:
    def __init__(self, ctx: PlanContext, generator, flg_star: bool = True):
        self.ctx = ctx
        self.gen = generator
        self.flg_star = flg_star
        self.m = ctx.model
        self.stats = SearchStats()
        self.priorities: list[float] | None = None
        self.root_constraints: dict[int, Action] = {}
        self.exp_time_est = 0.0  # running max-ish estimate of one low-level expansion [s]

    # ----------------------------------------------------------------- costs
    def h_value(self, Q: Config) -> int:
        tot = 0
        for i, s in enumerate(Q):
            c = self.ctx.h(i, s)
            if c >= BIG:
                return BIG
            tot += c
        return tot

    def edge_cost(self, Qf: Config, Qt: Config) -> int:
        G = self.goal_Q
        return sum(1 for i in range(len(Qf)) if not (Qf[i] == Qt[i] == G[i]))

    def get_order(self, Q: Config, is_root: bool = False) -> list[int]:
        n = len(Q)
        rng = self.ctx.rng
        pri = self.priorities or [0.0] * n
        keys = []
        for i in range(n):
            forced = 1 if (is_root and i in self.root_constraints) else 0
            keys.append((-forced, -pri[i], -self.ctx.h(i, Q[i]), rng.random(), i))
        keys.sort()
        return [k[-1] for k in keys]

    # ------------------------------------------------------------- lifecycle
    def reset(self, Q_root: Config, root_constraints: dict[int, Action] | None = None,
              priorities: list[float] | None = None) -> None:
        self.goal_Q = self.ctx.goal_states
        self.priorities = priorities
        self.root_constraints = dict(root_constraints or {})
        self.root = HighNode(Q_root, self.get_order(Q_root, True), None, 0, self.h_value(Q_root))
        self.OPEN: deque[HighNode] = deque([self.root])
        self.EXPLORED: dict[Config, HighNode] = {Q_root: self.root}
        self.N_goal: HighNode | None = None
        self.stats.nodes += 1

    def done(self) -> bool:
        return len(self.OPEN) == 0 or (self.N_goal is not None and not self.flg_star)

    def search(self, deadline: float, max_lowlevel: int | None = None) -> None:
        """Run the LaCAM* loop until ``time.perf_counter() >= deadline``."""
        n = len(self.root.Q)
        OPEN, EXPLORED = self.OPEN, self.EXPLORED
        m, gen = self.m, self.gen
        budget = max_lowlevel
        while OPEN:
            now = time.perf_counter()
            # stop early if one more expansion would likely overrun the deadline;
            # never before the root has produced a candidate for the next commit
            if now >= deadline or (now + self.exp_time_est >= deadline and self.root.neighbors):
                break
            if budget is not None:
                if budget <= 0:
                    break
                budget -= 1
            N = OPEN[0]
            if self.N_goal is None and N.Q == self.goal_Q:
                self.N_goal = N
                if not self.flg_star:
                    break
            if self.N_goal is not None and self.N_goal.g <= N.f:
                OPEN.popleft()
                continue
            if not N.tree:
                OPEN.popleft()
                continue
            C = N.tree.popleft()
            is_root = N is self.root
            if C.depth < n:
                i = N.order[C.depth]
                if is_root and i in self.root_constraints:
                    acts = [self.root_constraints[i]]
                else:
                    acts = m.valid_actions(N.Q[i], safe=gen.safe)
                    self.ctx.rng.shuffle(acts)
                for a in acts:
                    N.tree.append(C.child(i, a))
            cons = dict(zip(C.who, C.what))
            if is_root:
                for i, a in self.root_constraints.items():
                    if cons.setdefault(i, a) != a:
                        cons = None  # contradicts a forced action
                        break
            self.stats.lowlevel += 1
            Q_to = gen.generate(N.Q, cons, N.order) if cons is not None else None
            if Q_to is None:
                self.stats.deadends += 1
                self._note_time(now)
                continue
            if Q_to in EXPLORED:
                N_known = EXPLORED[Q_to]
                N.neighbors.add(N_known)
                OPEN.appendleft(N_known)
                D = deque([N])
                while D:
                    N_from = D.popleft()
                    for N_to in N_from.neighbors:
                        g = N_from.g + self.edge_cost(N_from.Q, N_to.Q)
                        if g < N_to.g:
                            N_to.g = g
                            N_to.f = g + N_to.h
                            N_to.parent = N_from
                            D.append(N_to)
                            if self.N_goal is not None and N_to.f < self.N_goal.g:
                                OPEN.appendleft(N_to)
            else:
                N_new = HighNode(Q_to, self.get_order(Q_to), N,
                                 N.g + self.edge_cost(N.Q, Q_to), self.h_value(Q_to))
                self.stats.nodes += 1
                N.neighbors.add(N_new)
                OPEN.appendleft(N_new)
                EXPLORED[Q_to] = N_new
            self._note_time(now)

    def _note_time(self, t0: float) -> None:
        dt = time.perf_counter() - t0
        # decay slowly, follow spikes immediately (conservative for deadlines)
        self.exp_time_est = max(dt, 0.95 * self.exp_time_est)

    # ---------------------------------------------------------------- output
    @staticmethod
    def backtrack(N: HighNode | None) -> list[Config]:
        out = []
        while N is not None:
            out.append(N.Q)
            N = N.parent
        out.reverse()
        return out

    def solve(self, starts: Config, time_limit_ms: float = 3000.0) -> list[Config]:
        self.reset(starts)
        self.search(time.perf_counter() + time_limit_ms / 1000.0)
        return self.backtrack(self.N_goal)

    def next_config(self) -> Config | None:
        """Next configuration after the root for the real-time loop (§8.1).

        Best solution's next configuration if a goal was reached; otherwise the
        root child with minimum h (approved interpretation, §12).  None if the
        root has not produced any child yet.
        """
        if self.N_goal is not None:
            path = self.backtrack(self.N_goal)
            if path and path[0] == self.root.Q:
                return path[1] if len(path) > 1 else path[0]
        kids = [k for k in self.root.neighbors if k is not self.root]
        if not kids:
            return None
        return min(kids, key=lambda k: (k.h, k.g)).Q
