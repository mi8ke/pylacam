"""M5: real-time lifelong loop - I2, I3, §8 rules, §10 logging."""

import os

import numpy as np
import pytest

from pycam.kino import KinoParams, MotionModel, open_grid, warehouse_map
from pycam.kino.realtime import DelaySpec, RealTimeRunner
from pycam.kino.verify import check_solution, physical_replay
from pycam.kino.viz import draw_config

I2_STEPS = int(os.environ.get("KINO_I2_STEPS", "1000"))


def test_pure_B_rejected_in_realtime_loop():
    with pytest.raises(ValueError):
        RealTimeRunner(open_grid(20, 20), KinoParams(generator="B"), 2)


def test_I2_realtime_mode_C_100_agents():
    g = warehouse_map()
    p = KinoParams(generator="C")
    R = RealTimeRunner(g, p, 100, seed=1)
    R.run(I2_STEPS)  # raises InvariantViolation if I fails on any commit
    s = R.summary()
    assert s["violations"] == 0
    assert s["tasks_done"] > 0
    # whole committed trajectory, independent checker and continuous-time replay
    assert check_solution(g.passable, p.footprint, R.history, "C", "accel", R.m.V) is None
    rep = physical_replay(R.history, p.cell_size, p.dt, p.a_max, p.accel_limit_mode,
                          v_max=p.v_level_max_phys)
    assert rep["violations"] == []
    assert s["min_dist_m"] >= 3 * p.cell_size - 1e-9  # footprints never overlap


def test_I3_delay_injection_overrun_forces_beta():
    g = warehouse_map()
    p = KinoParams(generator="C")
    budget = 1.0 / p.replan_hz
    delay = DelaySpec(plan_delay_s={15: budget * 1.5, 30: budget * 1.2},
                      agent_lag=[(0, 10, 40, 0.8), (3, 20, 50, 1.5)])
    R = RealTimeRunner(g, p, 30, seed=2, delay=delay)
    R.run(60)
    m = R.m
    for k in (15, 30):
        rec = R.records[k]
        assert rec.overrun and rec.source == "beta"
        Q1, Q2 = R.history[k + 1], R.history[k + 2]
        assert Q2 == tuple(m.step(s, m.beta(s)) for s in Q1)
    assert R.anomaly_log, "lag never detected"
    for k, i, err in R.anomaly_log:
        assert err > p.tracking_margin_cells
        Q1, Q2 = R.history[k + 1], R.history[k + 2]
        assert Q2[i] == m.step(Q1[i], m.beta(Q1[i]))
    assert {i for _, i, _ in R.anomaly_log} <= {0, 3}
    assert R.summary()["violations"] == 0


def test_logging_and_snapshot(tmp_path):
    g = open_grid(30, 30)
    g.pickups, g.deliveries = [(5, 5), (25, 5)], [(5, 25), (25, 25)]
    p = KinoParams(generator="B_with_invariant")
    R = RealTimeRunner(g, p, 4, seed=0, log_regions=True, snapshot_dir=tmp_path)
    R.run(20)
    log = R.state_log()
    assert log["states"].shape == (22, 4, 4)
    assert log["actions"].shape == (21, 4, 2)
    assert len(R.region_log) == 20
    for t, regs in enumerate(R.region_log):  # §3.6 mode C on the logged regions
        Rs = [r for r, _ in regs]
        for a in range(4):
            for b in range(a + 1, 4):
                assert Rs[a].isdisjoint(Rs[b])
    m = MotionModel(g, p)
    acts = log["actions"][-1].tolist()
    out = tmp_path / "snap.png"
    draw_config(g, m, R.history[-2], actions=[tuple(a) for a in acts], goals=R.goals, path=out)
    assert out.stat().st_size > 1000
