"""M1: motion model (§3) - U1, U2, U3, U7."""

import numpy as np
import pytest

from pycam.kino.grid import open_grid
from pycam.kino.motion import AgentState, MotionModel
from pycam.kino.params import KinoParams
from pycam.kino.verify import check_invariant, check_transition, physical_replay

from .helpers import PROP_N, random_invariant_config, small_map

P = KinoParams()  # c=0.25, a_max=0.5 -> dt=1.0, V=3


def test_params_example_from_design_doc():
    assert P.dt == pytest.approx(1.0)
    assert P.level_speed == pytest.approx(0.5)
    assert P.V_eff == 3
    pn = P.with_(accel_limit_mode="norm")
    assert pn.a_axis == pytest.approx(0.5 / np.sqrt(2))
    assert pn.dt == pytest.approx(np.sqrt(2 * 0.25 / (0.5 / np.sqrt(2))))


@pytest.mark.parametrize("V", [1, 2, 3, 4, 5])
def test_U1_braking_displacement_is_k_squared(V):
    m = MotionModel(open_grid(200, 200), P.with_(V=V))
    for k in range(0, V + 1):
        for sgn in (1, -1):
            s = AgentState(100, 100, sgn * k, 0)
            x0 = s.px
            steps = 0
            while not m.is_stopped(s):
                s = m.step(s, m.beta(s))
                steps += 1
            assert steps == k
            assert abs(s.px - x0) == k * k
            assert s.py == 100


@pytest.mark.parametrize("V", [1, 3, 5])
def test_U2_R_of_brake_equals_B(V):
    m = MotionModel(open_grid(200, 200), P.with_(V=V))
    for vx in range(-V, V + 1):
        for vy in range(-V, V + 1):
            assert m.R_rel(vx, vy, m.beta(AgentState(0, 0, vx, vy))) == m.B_rel(vx, vy)
            s = AgentState(100, 100, vx, vy)
            assert m.R_cells(s, m.beta(s)) == m.B_cells(s)


def test_sweep_subset_properties():
    """sweep(s, β(s)) ⊆ B(s) and B(β(s)) ⊆ B(s) (lemma premises, §3.5)."""
    m = MotionModel(open_grid(200, 200), P)
    for vx in range(-3, 4):
        for vy in range(-3, 4):
            s = AgentState(100, 100, vx, vy)
            b = m.B_cells(s)
            assert m.sweep_cells(s, m.beta(s)) <= b
            assert m.B_cells(m.step(s, m.beta(s))) <= b


def test_U3_lemma_property():
    """I(Q) ⇒ β(Q) valid (mode C, independent checker) and I(β(Q))."""
    rng = np.random.default_rng(1)
    grids = [small_map(seed=s) for s in range(4)]
    models = [MotionModel(g, P) for g in grids]
    n_checked = 0
    for k in range(PROP_N):
        m = models[k % len(models)]
        Q = random_invariant_config(m, n=int(rng.integers(2, 7)), rng=rng)
        assert m.invariant(Q)
        assert check_invariant(m.grid.passable, P.footprint, Q)
        Qb = tuple(m.step(s, m.beta(s)) for s in Q)
        why = check_transition(m.grid.passable, P.footprint, Q, Qb, "C", "accel", m.V)
        assert why is None, why
        assert check_invariant(m.grid.passable, P.footprint, Qb)
        n_checked += 1
    assert n_checked == PROP_N


@pytest.mark.parametrize("mode", ["per_axis", "norm"])
def test_U7_physical_consistency_random_walks(mode):
    p = P.with_(accel_limit_mode=mode)
    m = MotionModel(open_grid(400, 400), p)
    rng = np.random.default_rng(7)
    for _ in range(200):
        s = AgentState(200, 200, 0, 0)
        seq = [(s,)]
        for _ in range(30):
            acts = [a for a in m.actions if m.step(s, a) is not None]
            s = m.step(s, acts[int(rng.integers(len(acts)))])
            seq.append((s,))
        r = physical_replay(seq, p.cell_size, p.dt, p.a_max, mode, v_max=p.v_level_max_phys)
        assert r["violations"] == [], r["violations"][:3]
        assert r["max_speed"] <= p.v_max + 1e-9


def test_U7_detects_euler_discretisation():
    """The checker must reject p' = p + v' (the forbidden Euler update, §3.2)."""
    seq = [((0, 0, 0, 0),), ((1, 0, 1, 0),), ((3, 0, 2, 0),)]
    r = physical_replay(seq, 0.25, 1.0, 0.5)
    assert r["violations"]
