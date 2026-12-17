"""Mode Ct (design doc §12-16): U9, U3t, U4t, U5t, U8, I1t."""

import numpy as np
import pytest

from pycam.kino import (AgentState, HeuristicTable, KinoParams, MotionModel, PlanContext,
                        make_generator, make_planner, open_grid)
from pycam.kino.ct import TimeChecker
from pycam.kino.grid import KGrid
from pycam.kino.verify import (_trajectory, _widths, check_invariant, check_invariant_time,
                               check_solution_time, check_transition, check_transition_time,
                               physical_replay, trajectories_separated)

from .helpers import PROP_N, random_invariant_config, small_map

PT = KinoParams(validity="time")


def random_invariant_config_time(model: MotionModel, n: int, rng, max_tries: int = 3000,
                                 p_stop: float = 0.3, p_near: float = 0.6):
    """Random configuration satisfying I_T(Q); agents are often placed close to each
    other so that braking regions overlap (the case mode C forbids)."""
    ct = model.ct
    Q: list[AgentState] = []
    V = model.V
    for _ in range(max_tries):
        if len(Q) >= n:
            break
        if Q and rng.random() < p_near:
            base = Q[int(rng.integers(len(Q)))]
            px = base.px + int(rng.integers(-6, 7))
            py = base.py + int(rng.integers(-6, 7))
        else:
            px, py = int(rng.integers(0, model.W)), int(rng.integers(0, model.H))
        if rng.random() < p_stop or V == 0:
            vx = vy = 0
        else:
            vx, vy = (int(x) for x in rng.integers(-V, V + 1, size=2))
        s = AgentState(px, py, vx, vy)
        if model.B_cells(s) is None:
            continue
        if any(ct.collide(q, model.beta(q), s, model.beta(s)) for q in Q):
            continue
        Q.append(s)
    return tuple(Q)


def _ctxs(generator: str, n_maps: int = 4, **kw):
    out = []
    for k in range(n_maps):
        g = small_map(seed=k)
        p = KinoParams(generator=generator, validity="time", **kw)
        m = MotionModel(g, p)
        out.append((g, p, m, HeuristicTable(m)))
    return out


# ------------------------------------------------------------------ basics
def test_params_and_rect_footprint():
    with pytest.raises(ValueError):
        KinoParams(validity="sometimes")
    with pytest.raises(ValueError):
        KinoParams(clearance_cells=-1)
    plus = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
    with pytest.raises(ValueError):
        MotionModel(open_grid(20, 20), PT.with_(footprint=plus))


def test_trajectory_braking_equals_beta():
    """T(s, β(s)) = T_β(s) (Ct-2) and T ends at the §3.4 stopping point."""
    m = MotionModel(open_grid(100, 100), PT)
    ct = m.ct
    for vx in range(-3, 4):
        for vy in range(-3, 4):
            sx, sy = int(np.sign(vx)), int(np.sign(vy))
            segs, fin = ct.traj_rel(vx, vy, (-sx, -sy))
            assert len(segs) == max(abs(vx), abs(vy), 1)
            assert fin == (sx * vx * vx, sy * vy * vy)


def test_basic_cases():
    m = MotionModel(open_grid(40, 20), PT)
    ct, S = m.ct, AgentState
    assert not ct.collide(S(10, 10), (1, 0), S(13, 10), (1, 0))  # following in contact
    assert ct.collide(S(10, 10), (1, 0), S(13, 10), (0, 0))  # leader stays
    assert ct.collide(S(10, 10), (1, 0), S(13, 10), (-1, 0))  # head-on
    assert not ct.collide(S(10, 10), (0, 0), S(13, 13), (0, 0))  # corners touch
    assert ct.collide(S(10, 10), (0, 0), S(12, 10), (0, 0))  # overlap at rest
    # clearance: resting neighbours in contact are now too close
    mc = MotionModel(open_grid(40, 20), PT.with_(clearance_cells=0.5))
    assert mc.ct.collide(S(10, 10), (0, 0), S(13, 10), (0, 0))
    assert not mc.ct.collide(S(10, 10), (0, 0), S(14, 10), (0, 0))


# ------------------------------------------------------------------ U9
@pytest.mark.parametrize("kind,clearance", [("accel", 0.0), ("accel", 0.5), ("unit", 0.0)])
def test_U9_closed_form_matches_independent_verifier(kind, clearance):
    p = PT.with_(generator="A" if kind == "unit" else "C", clearance_cells=clearance)
    m = MotionModel(open_grid(200, 200), p)
    ct = m.ct
    Wx, Wy = _widths(p.footprint, clearance)
    rng = np.random.default_rng(9)
    V = m.V
    n_coll = n_free = 0
    trials = max(2000, PROP_N // 5)
    for _ in range(trials):
        si = AgentState(100, 100, *(int(x) for x in rng.integers(-V, V + 1, size=2)))
        r = 12 if kind == "accel" else 4
        sj = AgentState(100 + int(rng.integers(-r, r + 1)), 100 + int(rng.integers(-r, r + 1)),
                        *(int(x) for x in rng.integers(-V, V + 1, size=2)))
        ai = m.actions[int(rng.integers(len(m.actions)))]
        aj = m.actions[int(rng.integers(len(m.actions)))]
        si2, sj2 = m.step(si, ai), m.step(sj, aj)
        if si2 is None or sj2 is None:
            continue
        c = ct.collide(si, ai, sj, aj)
        sep = trajectories_separated(_trajectory(si, si2, kind), _trajectory(sj, sj2, kind), Wx, Wy)
        # the only tolerated disagreement is the verifier being conservative
        assert not (c and sep), (si, ai, sj, aj)
        assert c or sep, ("verifier could not prove a closed-form-free pair", si, ai, sj, aj)
        n_coll += c
        n_free += not c
    assert n_coll > trials // 20 and n_free > trials // 20


# ------------------------------------------------------------------ U3t
def test_U3t_lemma_property_time():
    """I_T(Q) ⇒ β(Q) valid in mode Ct and I_T(β(Q)) (Ct-6), checked independently."""
    rng = np.random.default_rng(3)
    models = [MotionModel(small_map(seed=s), PT) for s in range(4)]
    n_overlap = 0
    for k in range(PROP_N):
        m = models[k % len(models)]
        P = m.grid.passable
        Q = random_invariant_config_time(m, int(rng.integers(2, 7)), rng)
        assert m.invariant(Q)
        assert check_invariant_time(P, PT.footprint, Q)
        n_overlap += not m.invariant_static(Q)
        Qb = tuple(m.step(s, m.beta(s)) for s in Q)
        assert check_transition_time(P, PT.footprint, Q, Qb, "accel", m.V) is None
        assert check_invariant_time(P, PT.footprint, Qb)
        assert m.invariant(Qb)
    assert n_overlap > PROP_N // 20  # the property is exercised beyond mode C's I


# ------------------------------------------------------------------ U4t / U5t
@pytest.mark.parametrize("generator", ["C", "B_with_invariant"])
def test_U4t_brake_pibt_never_fails_without_constraints(generator):
    rng = np.random.default_rng(12)
    setups = _ctxs(generator)
    n = PROP_N if generator == "C" else max(1, PROP_N // 10)
    for k in range(n):
        g, p, m, ht = setups[k % len(setups)]
        Q = random_invariant_config_time(m, int(rng.integers(2, 9)), rng)
        goals = [(int(rng.integers(0, g.W)), int(rng.integers(0, g.H))) for _ in Q]
        gen = make_generator(PlanContext(m, ht, p, goals, rng))
        Q2 = gen.generate(Q, {}, list(rng.permutation(len(Q))))
        assert Q2 is not None
        if k % 10 == 0:
            assert check_transition_time(g.passable, p.footprint, Q, Q2, "accel", m.V) is None
            assert check_invariant_time(g.passable, p.footprint, Q2)


@pytest.mark.parametrize("generator,kind,clearance", [
    ("C", "accel", 0.0), ("B_with_invariant", "accel", 0.0), ("A", "unit", 0.0),
    ("C", "accel", 0.5),
])
def test_U5t_outputs_satisfy_time_validity(generator, kind, clearance):
    rng = np.random.default_rng(6)
    setups = _ctxs(generator, clearance_cells=clearance)
    trials = max(200, PROP_N // 20)
    n_valid = 0
    for k in range(trials):
        g, p, m, ht = setups[k % len(setups)]
        Q = random_invariant_config_time(m, int(rng.integers(2, 9)), rng)
        goals = [(int(rng.integers(0, g.W)), int(rng.integers(0, g.H))) for _ in Q]
        gen = make_generator(PlanContext(m, ht, p, goals, rng))
        cons = {}
        for i in range(len(Q)):
            if rng.random() < 0.2:
                acts = m.valid_actions(Q[i], safe=True)
                if acts:
                    cons[i] = acts[int(rng.integers(len(acts)))]
        Q2 = gen.generate(Q, cons, list(rng.permutation(len(Q))))
        if Q2 is None:
            continue
        for i, a in cons.items():
            assert Q2[i] == m.step(Q[i], a)
        why = check_transition_time(g.passable, p.footprint, Q, Q2, kind, m.V, clearance)
        assert why is None, why
        assert check_invariant_time(g.passable, p.footprint, Q2, kind, clearance)
        n_valid += 1
    assert n_valid > trials // 4


def test_Ct_never_stricter_than_C():
    """Every transition valid in mode C is valid in mode Ct (Ct-5)."""
    rng = np.random.default_rng(4)
    g = small_map(seed=1)
    mc = MotionModel(g, KinoParams())
    mt = MotionModel(g, PT)
    for _ in range(max(200, PROP_N // 50)):
        Q = random_invariant_config(mc, int(rng.integers(2, 9)), rng)
        acts = []
        for s in Q:
            va = mc.valid_actions(s, safe=True)
            acts.append(va[int(rng.integers(len(va)))])
        Q2 = tuple(mc.step(s, a) for s, a in zip(Q, acts))
        if check_transition(g.passable, KinoParams().footprint, Q, Q2, "C") is None:
            assert mt.ct.transition_ok(Q, acts)
            assert check_transition_time(g.passable, PT.footprint, Q, Q2) is None
            assert check_invariant(g.passable, PT.footprint, Q2)


# ------------------------------------------------------------------ U8
def _corridor(length: int = 40) -> KGrid:
    a = np.zeros((7, length), dtype=bool)
    a[2:5, :] = True  # one robot wide (footprint 3x3)
    return KGrid(a, name="corridor1")


@pytest.mark.parametrize("validity,expect_push", [("time", True), ("static", False)])
def test_U8_push_in_one_robot_wide_corridor(validity, expect_push):
    """Two resting robots in contact; the rear one wants to go forward.  In Ct the
    front robot is pushed and both advance in the same step; in mode C the rear
    robot cannot move (§12-6)."""
    g = _corridor()
    p = KinoParams(validity=validity)
    m = MotionModel(g, p)
    rear, front = AgentState(10, 3), AgentState(13, 3)
    goals = [(30, 3), (11, 3)]  # the front robot would rather move back towards the rear one
    ctx = PlanContext(m, HeuristicTable(m), p, goals, np.random.default_rng(0))
    gen = make_generator(ctx)
    Q2 = gen.generate((rear, front), {}, [0, 1])
    assert Q2 is not None
    if expect_push:
        assert Q2[0].vx == 1 and Q2[1].vx == 1, Q2
        assert gen.stats.push_success >= 1
        assert check_transition_time(g.passable, p.footprint, (rear, front), Q2) is None
    else:
        assert Q2[0] == rear
        assert gen.stats.push_success == 0


def test_U8_platoon_moves_together():
    """A queue of 4 robots in contact advances as a platoon in Ct (pushes chain step by
    step because each push recurses into the next robot)."""
    g = _corridor(60)
    p = KinoParams(validity="time")
    m = MotionModel(g, p)
    Q = tuple(AgentState(10 + 3 * k, 3) for k in range(4))
    goals = [(46, 3), (49, 3), (52, 3), (55, 3)]  # same parity as each start
    ctx = PlanContext(m, HeuristicTable(m), p, goals, np.random.default_rng(0))
    gen = make_generator(ctx)
    hist = [Q]
    for _ in range(6):
        Q = gen.generate(Q, {}, [0, 1, 2, 3])
        assert Q is not None
        hist.append(Q)
    assert all(s.px > s0.px for s, s0 in zip(hist[-1], hist[0]))
    assert check_solution_time(g.passable, p.footprint, hist) is None


# ------------------------------------------------------------------ I1t
@pytest.mark.parametrize("generator", ["A", "C", "B_with_invariant"])
def test_I1t_one_shot_small_map_10_agents(generator):
    from pycam.kino import random_free_cells

    g = open_grid(24, 24)
    g.passable[11:13, 10:12] = False
    p = KinoParams(generator=generator, validity="time")
    rng = np.random.default_rng(0)
    starts = random_free_cells(g, p.footprint, 10, rng, parity=(0, 0))
    goals = random_free_cells(g, p.footprint, 10, rng, parity=(0, 0))
    ctx, gen, L = make_planner(g, p, goals, seed=0, flg_star=False)
    sol = L.solve(tuple(AgentState(x, y) for x, y in starts), time_limit_ms=30000)
    assert sol, f"no solution: {L.stats}"
    assert sol[-1] == ctx.goal_states
    kind = L.m.kind
    assert check_solution_time(g.passable, p.footprint, sol, kind, L.m.V) is None
    if kind == "accel":
        r = physical_replay(sol, p.cell_size, p.dt, p.a_max, p.accel_limit_mode,
                            v_max=p.v_level_max_phys)
        assert r["violations"] == []
