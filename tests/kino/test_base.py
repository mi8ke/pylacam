"""M2: common base (§5) - U6 and heuristic correctness."""

from collections import deque

import numpy as np

from pycam.kino import AgentState, KinoParams, MotionModel, make_planner, open_grid
from pycam.kino.heuristic import INF, HeuristicTable

from .helpers import small_map


def test_U6_config_hash_includes_velocity():
    a = (AgentState(1, 2, 0, 0), AgentState(5, 5, 0, 0))
    b = (AgentState(1, 2, 1, 0), AgentState(5, 5, 0, 0))
    assert a != b
    assert hash(a) != hash(b)
    assert len({a, b}) == 2
    g = open_grid(12, 12)
    ctx, gen, L = make_planner(g, KinoParams(), [(1, 2), (5, 5)])
    L.reset(a)
    assert a in L.EXPLORED and b not in L.EXPLORED


def test_goal_requires_zero_velocity():
    g = open_grid(12, 12)
    ctx, gen, L = make_planner(g, KinoParams(), [(4, 4)])
    L.reset((AgentState(4, 4, 0, 0),))
    assert L.root.Q == L.goal_Q
    assert (AgentState(4, 4, 1, 0),) != L.goal_Q
    # moving agent on its goal counts as off-goal in the edge cost
    assert L.edge_cost((AgentState(4, 4, 0, 0),), (AgentState(4, 4, 0, 0),)) == 0
    assert L.edge_cost((AgentState(4, 4, 1, 0),), (AgentState(4, 4, 0, 0),)) == 1


def _forward_bfs_steps(model, s0, goal):
    target = AgentState(goal[0], goal[1], 0, 0)
    seen = {s0: 0}
    q = deque([s0])
    while q:
        s = q.popleft()
        if s == target:
            return seen[s]
        for a in model.actions:
            ns = model.step(s, a)
            if ns is None or model.sweep_cells(s, a) is None or ns in seen:
                continue
            seen[ns] = seen[s] + 1
            q.append(ns)
    return int(INF)


def test_heuristic_matches_forward_bfs():
    g = small_map(14, 12, seed=3)
    for kind_params in (KinoParams(V=2), KinoParams(generator="A")):
        m = MotionModel(g, kind_params)
        ht = HeuristicTable(m)
        rng = np.random.default_rng(0)
        V = m.V
        for _ in range(60):
            goal = (int(rng.integers(1, g.W - 1)), int(rng.integers(1, g.H - 1)))
            s = AgentState(int(rng.integers(1, g.W - 1)), int(rng.integers(1, g.H - 1)),
                           int(rng.integers(-V, V + 1)), int(rng.integers(-V, V + 1)))
            if m.footprint_cells(s) is None:
                continue
            assert ht.h(goal, s) == _forward_bfs_steps(m, s, goal)


def test_parity_rest_to_rest():
    """Rest-to-rest displacement is even per axis (see §12 note)."""
    m = MotionModel(open_grid(30, 30), KinoParams())
    ht = HeuristicTable(m)
    assert ht.h((15, 15), AgentState(13, 15)) < INF
    assert ht.h((15, 15), AgentState(14, 15)) >= INF
