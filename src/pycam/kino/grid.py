"""Grid maps for the kinodynamic planner.

Coordinates follow the design doc: a cell is (px, py) = (x, y); the occupancy
array is indexed as ``passable[py, px]``.  Cell ids are ``py * W + px``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

Cell = tuple[int, int]  # (px, py)


@dataclass
class KGrid:
    passable: np.ndarray  # bool (H, W), True = free
    name: str = "grid"
    pickups: list[Cell] = field(default_factory=list)  # lifelong task stations
    deliveries: list[Cell] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.passable = np.asarray(self.passable, dtype=bool)
        self.H, self.W = self.passable.shape

    def in_bounds(self, px: int, py: int) -> bool:
        return 0 <= px < self.W and 0 <= py < self.H

    def free(self, px: int, py: int) -> bool:
        return 0 <= px < self.W and 0 <= py < self.H and bool(self.passable[py, px])

    def cid(self, px: int, py: int) -> int:
        return py * self.W + px

    def footprint_ok_mask(self, footprint) -> np.ndarray:
        """Mask of centre cells whose dilated footprint is entirely free."""
        ok = np.ones_like(self.passable)
        for dx, dy in footprint:
            ok &= shift_bool(self.passable, -dx, -dy)
        return ok


def shift_bool(a: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """out[y, x] = a[y + dy, x + dx] (False outside)."""
    H, W = a.shape
    out = np.zeros_like(a)
    ys0, ys1 = max(0, -dy), min(H, H - dy)
    xs0, xs1 = max(0, -dx), min(W, W - dx)
    if ys0 < ys1 and xs0 < xs1:
        out[ys0:ys1, xs0:xs1] = a[ys0 + dy : ys1 + dy, xs0 + dx : xs1 + dx]
    return out


def open_grid(W: int, H: int) -> KGrid:
    return KGrid(np.ones((H, W), dtype=bool), name=f"open{W}x{H}")


def warehouse_map(
    rows: int = 19, cols: int = 40, shelf_depth: int = 4, scale: int = 4
) -> KGrid:
    """MAPF_compare warehouse layout, enlarged and subdivided.

    All stations lie on one parity class (odd, odd) because rest-to-rest motion
    of the §3.1 model only changes each coordinate by an even number of cells.

    Coarse layout (1 coarse cell = 1 m, as in MAPF_compare/mapf_rtlacam_compare.py):
    shelf columns at even coarse columns in the top ``shelf_depth`` rows and the
    bottom ``shelf_depth`` rows, open floor in between; pickups on the first open
    row, deliveries on the last open row.  Each coarse cell becomes
    ``scale x scale`` fine cells (c = 1 m / scale).
    """
    coarse = np.ones((rows, cols), dtype=bool)
    for r in list(range(0, shelf_depth)) + list(range(rows - shelf_depth, rows)):
        for c in range(0, cols, 2):
            coarse[r, c] = False
    fine = np.kron(coarse, np.ones((scale, scale), dtype=bool)).astype(bool)
    off = scale // 2 - (1 if scale % 2 == 0 else 0)  # centre-ish fine cell

    def centre(r: int, c: int) -> Cell:
        return (c * scale + off, r * scale + off)

    pickups = [centre(shelf_depth, c) for c in range(cols)]
    deliveries = [centre(rows - shelf_depth - 1, c) for c in range(cols)]
    return KGrid(fine, name=f"warehouse{rows}x{cols}s{scale}", pickups=pickups,
                 deliveries=deliveries)


def corridor_map(
    room_w: int = 24, room_h: int = 40, corridor_len: int = 24, corridor_w: int = 3,
    n_corridors: int = 3,
) -> KGrid:
    """Two rooms joined by ``n_corridors`` one-robot-wide corridors (fine cells)."""
    W = 2 * room_w + corridor_len
    H = room_h
    a = np.zeros((H, W), dtype=bool)
    a[:, :room_w] = True
    a[:, room_w + corridor_len :] = True
    gap = H // (n_corridors + 1)
    for k in range(1, n_corridors + 1):
        y0 = k * gap - corridor_w // 2
        a[y0 : y0 + corridor_w, room_w : room_w + corridor_len] = True
    # stations on the even/even lattice: rest-to-rest motion of the §3.1 model
    # only reaches cells of the same parity (see §12 note in docs)
    pickups = [(2 + 2 * (i % 2), y) for i, y in enumerate(range(2, H - 2, 4))]
    deliveries = [(W - 4 - 2 * (i % 2), y) for i, y in enumerate(range(2, H - 2, 4))]
    return KGrid(a, name=f"corridor{W}x{H}", pickups=pickups, deliveries=deliveries)


def save_map(grid: KGrid, path: str | Path) -> None:
    """Write in the MAPF benchmark .map format (readable by pycam.get_grid)."""
    with open(path, "w") as f:
        f.write(f"type octile\nheight {grid.H}\nwidth {grid.W}\nmap\n")
        for y in range(grid.H):
            f.write("".join("." if grid.passable[y, x] else "@" for x in range(grid.W)) + "\n")


def load_map(path: str | Path) -> KGrid:
    from ..mapf_utils import get_grid

    return KGrid(get_grid(path), name=Path(path).stem)


def parity_class(cell: Cell) -> tuple[int, int]:
    return (cell[0] % 2, cell[1] % 2)


def random_free_cells(grid: KGrid, footprint, n: int, rng, parity: tuple[int, int] | None = None,
                      region: np.ndarray | None = None, tries: int = 50) -> list[Cell]:
    """n centre cells with pairwise-disjoint, obstacle-free footprints.

    Greedy random placement, restarted up to ``tries`` times (dense maps)."""
    for _ in range(tries - 1):
        try:
            return _random_free_cells_once(grid, footprint, n, rng, parity, region)
        except ValueError:
            pass
    return _random_free_cells_once(grid, footprint, n, rng, parity, region)


def _random_free_cells_once(grid, footprint, n, rng, parity, region) -> list[Cell]:
    ok = grid.footprint_ok_mask(footprint)
    if region is not None:
        ok &= region
    ys, xs = np.nonzero(ok)
    cand = [(int(x), int(y)) for x, y in zip(xs, ys)
            if parity is None or parity_class((int(x), int(y))) == parity]
    rng.shuffle(cand)
    used: set[tuple[int, int]] = set()
    out: list[Cell] = []
    for x, y in cand:
        cells = {(x + dx, y + dy) for dx, dy in footprint}
        if used.isdisjoint(cells):
            used |= cells
            out.append((x, y))
            if len(out) == n:
                break
    if len(out) < n:
        raise ValueError(f"could only place {len(out)} of {n} agents")
    return out
