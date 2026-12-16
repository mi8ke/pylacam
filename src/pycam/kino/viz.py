"""Visualisation of configurations with per-agent R and B regions (§10)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .motion import Config, MotionModel


def _mask(model: MotionModel, cells) -> np.ndarray:
    m = np.zeros((model.H, model.W), dtype=bool)
    for c in cells or ():
        m[c // model.W, c % model.W] = True
    return m


def draw_config(grid, model: MotionModel, Q: Config, actions=None, goals=None,
                show_B: bool = True, show_R: bool = True, path: str | Path | None = None,
                title: str = "", ax=None):
    """Draw obstacles, each agent's footprint, B(s) (light) and R(s, a) (outline)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    own = ax is None
    if own:
        scale = 0.12
        fig, ax = plt.subplots(figsize=(max(4, grid.W * scale), max(3, grid.H * scale)))
    ax.imshow(~grid.passable, cmap="Greys", origin="upper", interpolation="nearest")
    cmap = plt.get_cmap("tab20")
    for i, s in enumerate(Q):
        col = cmap(i % 20)
        if show_B:
            b = _mask(model, model.B_cells(s))
            ax.contourf(b, levels=[0.5, 1.5], colors=[col], alpha=0.25)
        if show_R and actions is not None:
            r = _mask(model, model.R_cells(s, actions[i]))
            ax.contour(r, levels=[0.5], colors=[col], linewidths=0.8)
        f = _mask(model, model.footprint_cells(s))
        ax.contourf(f, levels=[0.5, 1.5], colors=[col], alpha=0.9)
        if s.vx or s.vy:
            ax.arrow(s.px, s.py, s.vx, s.vy, color="k", width=0.05, head_width=0.4)
        if goals is not None:
            ax.plot(goals[i][0], goals[i][1], marker="x", color=col, ms=4)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    if own:
        fig.tight_layout()
        if path is not None:
            fig.savefig(path, dpi=120)
            plt.close(fig)
        return fig
    return ax
