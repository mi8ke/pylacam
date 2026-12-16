import os

import numpy as np

from pycam.kino.grid import KGrid
from pycam.kino.motion import AgentState, MotionModel

PROP_N = int(os.environ.get("KINO_PROP_N", "100000"))


def small_map(W: int = 24, H: int = 24, seed: int = 0) -> KGrid:
    rng = np.random.default_rng(seed)
    a = np.ones((H, W), dtype=bool)
    # a few rectangular obstacles
    for _ in range(4):
        x, y = rng.integers(0, W - 4), rng.integers(0, H - 4)
        a[y : y + rng.integers(1, 4), x : x + rng.integers(1, 4)] = False
    return KGrid(a, name="small")


def random_invariant_config(model: MotionModel, n: int, rng, max_tries: int = 2000,
                            p_stop: float = 0.3):
    """Random configuration satisfying I(Q) (may return fewer than n agents)."""
    used: set[int] = set()
    Q = []
    V = model.V
    for _ in range(max_tries):
        if len(Q) >= n:
            break
        px = int(rng.integers(0, model.W))
        py = int(rng.integers(0, model.H))
        if rng.random() < p_stop or V == 0:
            vx = vy = 0
        else:
            vx, vy = (int(x) for x in rng.integers(-V, V + 1, size=2))
        s = AgentState(px, py, vx, vy)
        b = model.B_cells(s)
        if b is None or not used.isdisjoint(b):
            continue
        used |= b
        Q.append(s)
    return tuple(Q)
