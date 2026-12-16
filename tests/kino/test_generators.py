"""M3/M4: generators - U4, U5, I1."""

import numpy as np
import pytest

from pycam.kino import (AgentState, HeuristicTable, KinoParams, MotionModel, PlanContext,
                        make_generator, make_planner, open_grid, random_free_cells)
from pycam.kino.verify import check_invariant, check_solution, check_transition, physical_replay

from .helpers import PROP_N, random_invariant_config, small_map


def _ctxs(generator: str, n_maps: int = 4):
    out = []
    for k in range(n_maps):
        g = small_map(seed=k)
        p = KinoParams(generator=generator)
        m = MotionModel(g, p)
        ht = HeuristicTable(m)
        out.append((g, p, m, ht))
    return out


@pytest.mark.parametrize("generator", ["C", "B_with_invariant"])
def test_U4_brake_pibt_never_fails_without_constraints(generator):
    rng = np.random.default_rng(11)
    setups = _ctxs(generator)
    n_out = 0
    for k in range(PROP_N if generator == "C" else max(1, PROP_N // 10)):
        g, p, m, ht = setups[k % len(setups)]
        Q = random_invariant_config(m, int(rng.integers(2, 9)), rng)
        goals = [(int(rng.integers(0, g.W)), int(rng.integers(0, g.H))) for _ in Q]
        ctx = PlanContext(m, ht, p, goals, rng)
        gen = make_generator(ctx)
        order = list(rng.permutation(len(Q)))
        Q2 = gen.generate(Q, {}, order)
        assert Q2 is not None
        if k % 10 == 0:  # independent check on a subsample (U5 covers it fully)
            assert check_transition(g.passable, p.footprint, Q, Q2, "C", "accel", m.V) is None
            assert check_invariant(g.passable, p.footprint, Q2)
        n_out += 1
    assert n_out > 0


@pytest.mark.parametrize("generator,mode,kind", [
    ("C", "C", "accel"), ("B_with_invariant", "C", "accel"), ("B", "B", "accel"),
    ("A", "C", "unit"),
])
def test_U5_outputs_satisfy_validity(generator, mode, kind):
    rng = np.random.default_rng(5)
    setups = _ctxs(generator)
    n_valid = 0
    trials = max(200, PROP_N // 20)
    for k in range(trials):
        g, p, m, ht = setups[k % len(setups)]
        Q = random_invariant_config(m, int(rng.integers(2, 9)), rng)
        goals = [(int(rng.integers(0, g.W)), int(rng.integers(0, g.H))) for _ in Q]
        ctx = PlanContext(m, ht, p, goals, rng)
        gen = make_generator(ctx)
        cons = {}
        for i in range(len(Q)):
            if rng.random() < 0.2:
                acts = m.valid_actions(Q[i], safe=gen.safe)
                if acts:
                    cons[i] = acts[int(rng.integers(len(acts)))]
        Q2 = gen.generate(Q, cons, list(rng.permutation(len(Q))))
        if Q2 is None:
            continue
        for i, a in cons.items():
            assert Q2[i] == m.step(Q[i], a)
        why = check_transition(g.passable, p.footprint, Q, Q2, mode, kind, m.V)
        assert why is None, why
        if mode == "C":
            assert check_invariant(g.passable, p.footprint, Q2, kind)
        n_valid += 1
    assert n_valid > trials // 4


def _i1_instance(seed: int, generator: str):
    g = open_grid(24, 24)
    g.passable[11:13, 10:12] = False  # one pillar; pure B dead-ends on many instances (§12)
    p = KinoParams(generator=generator)
    rng = np.random.default_rng(seed)
    starts = random_free_cells(g, p.footprint, 10, rng, parity=(0, 0))
    goals = random_free_cells(g, p.footprint, 10, rng, parity=(0, 0))
    return g, p, starts, goals


@pytest.mark.parametrize("generator", ["A", "B", "C", "B_with_invariant"])
def test_I1_one_shot_small_map_10_agents(generator):
    g, p, starts, goals = _i1_instance(0, generator)
    ctx, gen, L = make_planner(g, p, goals, seed=0, flg_star=False)
    sol = L.solve(tuple(AgentState(x, y) for x, y in starts), time_limit_ms=30000)
    assert sol, f"no solution: {L.stats}"
    assert sol[-1] == ctx.goal_states
    mode = "B" if generator == "B" else "C"
    kind = L.m.kind
    assert check_solution(g.passable, p.footprint, sol, mode, kind, L.m.V) is None
    if kind == "accel":
        r = physical_replay(sol, p.cell_size, p.dt, p.a_max, p.accel_limit_mode,
                            v_max=p.v_level_max_phys)
        assert r["violations"] == []
