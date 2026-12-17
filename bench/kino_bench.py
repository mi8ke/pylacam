"""Benchmark for acceleration-limited LaCAM (design doc §9.3).

One-shot : generators A / B / C / B_with_invariant, first solution within a time limit.
Lifelong : A / C / B_with_invariant in the real-time loop (pure B is not allowed there, §8).
Maps     : warehouse (MAPF_compare layout, subdivided) and a narrow-corridor map.

Outputs <out>/oneshot.csv, <out>/lifelong.csv and plots (<out>/*.png).

    PYTHONPATH=src python bench/kino_bench.py --mode all --out bench/out
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pycam.kino import (AgentState, HeuristicTable, KinoParams, MotionModel,  # noqa: E402
                        corridor_map, make_planner, random_free_cells, warehouse_map)
from pycam.kino.grid import parity_class  # noqa: E402
from pycam.kino.realtime import InvariantViolation, RealTimeRunner  # noqa: E402
from pycam.kino import verify  # noqa: E402

MAPS = {"warehouse": warehouse_map, "corridor": corridor_map}
_CACHE: dict = {}


def _model(map_name: str, params: KinoParams):
    kind = "unit" if params.generator == "A" else "accel"
    key = (map_name, kind, params.validity)
    if key not in _CACHE:
        g = MAPS[map_name]()
        m = MotionModel(g, params)
        _CACHE[key] = (g, m, HeuristicTable(m, params.heuristic, capacity=1024))
    return _CACHE[key]


def run_oneshot(job: dict) -> dict:
    map_name, gen, n, seed, tl = job["map"], job["gen"], job["agents"], job["seed"], job["time_limit_s"]
    p = KinoParams(generator=gen, validity=job.get("validity", "static"))
    g, m, ht = _model(map_name, p)
    par = parity_class(g.pickups[0])
    rng = np.random.default_rng(seed)
    starts = random_free_cells(g, p.footprint, n, rng, parity=par)
    goals = random_free_cells(g, p.footprint, n, rng, parity=par)
    for c in goals:  # heuristic tables outside the timed region
        ht.table(c)
    ctx, genr, L = make_planner(g, p, goals, seed=seed, flg_star=False, model=m, htab=ht)
    gc.collect()
    t0 = time.perf_counter()
    sol = L.solve(tuple(AgentState(x, y) for x, y in starts), time_limit_ms=tl * 1000)
    t = time.perf_counter() - t0
    ok = bool(sol)
    row = dict(map=map_name, gen=gen, validity=p.validity, agents=n, seed=seed, success=int(ok),
               plan_time_ms=t * 1e3, nodes=L.stats.nodes, lowlevel=L.stats.lowlevel,
               deadends=L.stats.deadends, push_attempts=genr.stats.push_attempts,
               push_success=genr.stats.push_success, makespan_steps="", makespan_s="",
               sum_of_costs="", valid="", min_dist_m="", accel_reversals="", max_accel="")
    if ok:
        mode = "B" if gen == "B" else "C"
        if m.timed and gen != "B":
            why = verify.check_solution_time(g.passable, p.footprint, sol, m.kind, m.V,
                                             p.clearance_cells)
        else:
            why = verify.check_solution(g.passable, p.footprint, sol, mode, m.kind, m.V)
        soc = sum(max((t for t in range(len(sol)) if sol[t][i] != ctx.goal_states[i]), default=-1) + 1
                  for i in range(n))
        row.update(makespan_steps=len(sol) - 1, makespan_s=(len(sol) - 1) * p.step_dt,
                   sum_of_costs=soc, valid=int(why is None),
                   min_dist_m=verify.min_pairwise_distance(sol, p.cell_size, m.kind, 4),
                   accel_reversals=verify.accel_reversals(sol, m.kind))
        if m.kind == "accel":
            rep = verify.physical_replay(sol, p.cell_size, p.dt, p.a_max, p.accel_limit_mode,
                                         v_max=p.v_level_max_phys)
            row["max_accel"] = rep["max_accel"]
            row["valid"] = int(why is None and not rep["violations"])
    return row


def run_lifelong(job: dict) -> dict:
    map_name, gen, n, seed = job["map"], job["gen"], job["agents"], job["seed"]
    p = KinoParams(generator=gen, validity=job.get("validity", "static"))
    # equal simulated time for every generator (A's unit step is shorter than dt)
    steps = int(np.ceil(job["sim_seconds"] / p.step_dt))
    g, m, ht = _model(map_name, p)
    row = dict(map=map_name, gen=gen, validity=p.validity, agents=n, seed=seed, steps=steps,
               success=0, error="")
    try:
        R = RealTimeRunner(g, p, n, seed=seed, model=m, htab=ht, verify_each_step=True)
        R.run(steps)
        s = R.summary()
        row.update(s)
        row["success"] = int(s["violations"] == 0)
    except InvariantViolation as e:
        row["error"] = f"invariant: {e}"
    except ValueError as e:
        row["error"] = str(e)
    return row


def _write(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _plot(out: Path, oneshot: list[dict], lifelong: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def series(rows, gen, map_name, key, agg):
        xs = sorted({r["agents"] for r in rows if r["map"] == map_name})
        ys = []
        for x in xs:
            vals = [float(r[key]) for r in rows if r["gen"] == gen and r["map"] == map_name
                    and r["agents"] == x and r.get(key, "") not in ("", None)]
            ys.append(agg(vals) if vals else np.nan)
        return xs, ys

    maps = sorted({r["map"] for r in oneshot + lifelong})
    if oneshot:
        gens = [g for g in ("A", "B", "C", "B_with_invariant") if any(r["gen"] == g for r in oneshot)]
        specs = [("success", "success rate", np.mean),
                 ("plan_time_ms", "plan time p50 [ms] (successes)",
                  lambda v: np.percentile(v, 50)),
                 ("deadends", "dead-ends (mean)", np.mean)]
        fig, axes = plt.subplots(len(maps), len(specs), figsize=(4.2 * len(specs), 3.4 * len(maps)),
                                 squeeze=False)
        for r_, mp in enumerate(maps):
            for c_, (key, label, agg) in enumerate(specs):
                ax = axes[r_][c_]
                for gen in gens:
                    rows = oneshot if key != "plan_time_ms" else [r for r in oneshot if r["success"]]
                    xs, ys = series(rows, gen, mp, key, agg)
                    ax.plot(xs, ys, marker="o", label=gen)
                ax.set_title(f"one-shot / {mp}: {label}", fontsize=9)
                ax.set_xlabel("agents")
                if key == "plan_time_ms":
                    ax.set_yscale("log")
        axes[0][0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "oneshot.png", dpi=120)
        plt.close(fig)
    if lifelong:
        gens = [g for g in ("A", "C", "B_with_invariant") if any(r["gen"] == g for r in lifelong)]
        specs = [("throughput_per_min", "throughput [tasks/min]", np.mean),
                 ("t_first_p95_ms", "first valid commit p95 [ms]", np.max),
                 ("t_cycle_p95_ms", "cycle p95 [ms]", np.max),
                 ("accel_reversals", "accel sign reversals", np.mean)]
        fig, axes = plt.subplots(len(maps), len(specs), figsize=(4.2 * len(specs), 3.4 * len(maps)),
                                 squeeze=False)
        for r_, mp in enumerate(maps):
            for c_, (key, label, agg) in enumerate(specs):
                ax = axes[r_][c_]
                for gen in gens:
                    xs, ys = series([r for r in lifelong if r["success"]], gen, mp, key, agg)
                    ax.plot(xs, ys, marker="o", label=gen)
                if key.startswith("t_"):
                    ax.axhline(100, color="grey", ls="--", lw=0.8)
                ax.set_title(f"lifelong / {mp}: {label}", fontsize=9)
                ax.set_xlabel("agents")
        axes[0][0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "lifelong.png", dpi=120)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["oneshot", "lifelong", "all"], default="all")
    ap.add_argument("--maps", nargs="+", default=list(MAPS))
    ap.add_argument("--agents", nargs="+", type=int, default=[25, 50, 100])
    ap.add_argument("--oneshot-gens", nargs="+", default=["A", "B", "C", "B_with_invariant"])
    ap.add_argument("--lifelong-gens", nargs="+", default=["A", "C", "B_with_invariant"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--time-limit", type=float, default=10.0, help="one-shot limit [s]")
    ap.add_argument("--sim-seconds", type=float, default=200.0,
                    help="lifelong simulated time per run [s]")
    ap.add_argument("--lifelong-seeds", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--validity", choices=["static", "time"], default="static",
                    help="static = mode C (§3.6), time = mode Ct (§12-16)")
    ap.add_argument("--out", default="bench/out")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    oneshot, lifelong = [], []
    with ProcessPoolExecutor(a.jobs) as ex:
        if a.mode in ("oneshot", "all"):
            jobs = [dict(map=mp, gen=g, agents=n, seed=s, time_limit_s=a.time_limit,
                         validity=a.validity)
                    for mp in a.maps for g in a.oneshot_gens for n in a.agents for s in range(a.seeds)]
            for r in ex.map(run_oneshot, jobs):
                oneshot.append(r)
                print("oneshot", r["map"], r["gen"], r["agents"], r["seed"], r["success"],
                      f'{r["plan_time_ms"]:.0f}ms', flush=True)
            _write(out / "oneshot.csv", oneshot)
        if a.mode in ("lifelong", "all"):
            jobs = [dict(map=mp, gen=g, agents=n, seed=s, sim_seconds=a.sim_seconds,
                         validity=a.validity)
                    for mp in a.maps for g in a.lifelong_gens for n in a.agents
                    for s in range(a.lifelong_seeds)]
            for r in ex.map(run_lifelong, jobs):
                lifelong.append(r)
                print("lifelong", r["map"], r["gen"], r["agents"], r["seed"], r["success"],
                      r.get("throughput_per_min", ""), r.get("t_first_p95_ms", ""), r["error"], flush=True)
            _write(out / "lifelong.csv", lifelong)
    _plot(out, oneshot, lifelong)


if __name__ == "__main__":
    main()
