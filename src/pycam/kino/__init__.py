"""Acceleration-limited LaCAM for holonomic AMRs (design doc: docs/kino_lacam_design.md)."""

from __future__ import annotations

import numpy as np

from .generators import (
    BrakePIBT,
    PlanContext,
    ShortHorizonInvariantPIBT,
    ShortHorizonPIBT,
    make_generator,
)
from .grid import KGrid, corridor_map, open_grid, random_free_cells, warehouse_map
from .heuristic import HeuristicTable
from .lacam import KinoLaCAM
from .motion import AgentState, Config, MotionModel
from .params import KinoParams, load_params


def make_planner(grid: KGrid, params: KinoParams, goals, seed: int = 0, flg_star: bool = True,
                 model: MotionModel | None = None, htab: HeuristicTable | None = None,
                 beta_last: bool = False):
    """Build (ctx, generator, lacam) for ``params.generator``."""
    model = model or MotionModel(grid, params)
    htab = htab or HeuristicTable(model, params.heuristic)
    ctx = PlanContext(model, htab, params, list(goals), np.random.default_rng(seed))
    gen = make_generator(ctx, params.generator, beta_last=beta_last)
    return ctx, gen, KinoLaCAM(ctx, gen, flg_star=flg_star)


__all__ = [
    "AgentState", "Config", "MotionModel", "KinoParams", "load_params", "KGrid",
    "open_grid", "warehouse_map", "corridor_map", "random_free_cells", "HeuristicTable",
    "PlanContext", "BrakePIBT", "ShortHorizonPIBT", "ShortHorizonInvariantPIBT",
    "make_generator", "KinoLaCAM", "make_planner",
]
