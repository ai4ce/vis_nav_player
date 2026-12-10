"""Stage 11: plan a route on the map (pipeline code: ``map.npz`` only).

The maze is a lattice of 0.2 m cells; free cells are corridor centres, 0.2 m from the wall planes
on either side, so a route through cell centres keeps the robot as far from the walls as it can
be. The route is searched over (cell, facing) states with costs in ticks, the unit the score
counts: one cell forward is 0.2 / 0.03 = 6.7 ticks, a quarter turn in place 90 / 3.44 = 26.2.

    cells = Cells.from_npz(np.load("map.npz"))
    route = plan(cells, start_pose, goal_xy, goal_heading)
    route.waypoints   # (n, 2) metres: the start, every corner, the goal
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

CELL = 0.2  # m
TICK_M = 0.03  # m per FORWARD tick (simulator constant, measured)
TICK_RAD = 0.06  # rad per LEFT / RIGHT tick (simulator constant, stage 0)
FORWARD_TICKS = CELL / TICK_M
QUARTER_TICKS = (np.pi / 2) / TICK_RAD
# facing index -> unit step (dc, dr) and heading; +x is column, +y is row (cell (r, c) is centred
# at (0.2 c, 0.2 r) m)
STEPS = ((1, 0), (0, 1), (-1, 0), (0, -1))
HEADINGS = (0.0, np.pi / 2, np.pi, -np.pi / 2)


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def turn_ticks(a: float) -> float:
    """Ticks to turn in place by the angle ``a`` (radians, any sign)."""
    return abs(float(wrap(a))) / TICK_RAD


@dataclass
class Cells:
    """Which lattice cells the robot may stand in: ``free[r, c]`` for the cell centred at
    ``((c0 + c) * 0.2, (r0 + r) * 0.2)``."""

    r0: int
    c0: int
    free: np.ndarray
    blocked: set = field(default_factory=set)  # absolute (r, c) found blocked while driving

    @classmethod
    def from_npz(cls, z) -> Cells:
        """Free: not a wall cell, decided by the map, and its centre in the configuration space.
        The map decides edge cells and posts (stage 7); a room cell (both indices odd) is never
        a wall, so the configuration space alone says whether it was seen to be free."""
        r0, c0 = (int(v) for v in z["cells_origin"])
        walls = z["wall_cells"].astype(bool)
        observed = z["observed_cells"].astype(bool)
        R, C = np.indices(walls.shape)
        room = ((R + r0) % 2 == 1) & ((C + c0) % 2 == 1)
        free = ~walls & (observed | room)
        cs = z["cspace"].astype(bool)
        res, org = float(z["resolution"]), np.asarray(z["origin"], float)
        rr, cc = np.nonzero(free)
        x, y = (c0 + cc) * CELL, (r0 + rr) * CELL
        ix = np.floor((x - org[0]) / res).astype(int)
        iy = np.floor((y - org[1]) / res).astype(int)
        inside = (ix >= 0) & (ix < cs.shape[1]) & (iy >= 0) & (iy < cs.shape[0])
        ok = np.zeros(len(rr), bool)
        ok[inside] = cs[iy[inside], ix[inside]]
        free[rr[~ok], cc[~ok]] = False
        return cls(r0, c0, free)

    def centre(self, rc) -> np.ndarray:
        r, c = rc
        return np.array([c * CELL, r * CELL], float)

    def cell_of(self, xy) -> tuple[int, int]:
        return int(round(xy[1] / CELL)), int(round(xy[0] / CELL))

    def is_free(self, rc) -> bool:
        r, c = rc[0] - self.r0, rc[1] - self.c0
        if not (0 <= r < self.free.shape[0] and 0 <= c < self.free.shape[1]):
            return False
        return bool(self.free[r, c]) and tuple(rc) not in self.blocked

    def nearest_free(self, xy, max_cells: int = 3) -> tuple[int, int] | None:
        """The free cell nearest to ``xy`` within ``max_cells`` (None if there is none)."""
        r, c = self.cell_of(xy)
        best, bd = None, np.inf
        for dr in range(-max_cells, max_cells + 1):
            for dc in range(-max_cells, max_cells + 1):
                q = (r + dr, c + dc)
                if self.is_free(q):
                    d = float(np.hypot(*(self.centre(q) - np.asarray(xy, float))))
                    if d < bd:
                        best, bd = q, d
        return best


@dataclass
class Route:
    cells: list  # absolute (r, c), start to goal
    waypoints: np.ndarray  # (n, 2) metres: the corners and the goal (the start is not included)
    ticks: float  # planned cost
    goal_xy: np.ndarray
    goal_heading: float


def facing_of(theta: float) -> int:
    return int(np.round(wrap(theta) / (np.pi / 2))) % 4


def plan(cells: Cells, start_pose, goal_xy, goal_heading: float) -> Route | None:
    """The cheapest route in ticks from ``start_pose`` (x, y, theta) to ``goal_xy``, arriving
    with ``goal_heading``; None when the goal cannot be reached on the free cells."""
    sx, sy, sth = (float(v) for v in start_pose)
    start = cells.nearest_free((sx, sy))
    goal = cells.nearest_free(goal_xy)
    if start is None or goal is None:
        return None
    entry = float(np.hypot(*(cells.centre(start) - (sx, sy)))) / TICK_M
    dist, prev = {}, {}
    heap = []
    for f in range(4):
        s = (start, f)
        d = entry + turn_ticks(HEADINGS[f] - sth)
        dist[s] = d
        heapq.heappush(heap, (d, start, f))
    best_goal, best_cost = None, np.inf
    while heap:
        d, rc, f = heapq.heappop(heap)
        if d > dist.get((rc, f), np.inf) or d >= best_cost:
            continue
        if rc == goal:
            last = d + float(np.hypot(*(cells.centre(goal) - np.asarray(goal_xy)))) / TICK_M
            last += turn_ticks(goal_heading - HEADINGS[f])
            if last < best_cost:
                best_goal, best_cost = (rc, f), last
        nxt = [((rc[0] + STEPS[f][1], rc[1] + STEPS[f][0]), f, FORWARD_TICKS)]
        nxt += [(rc, (f + k) % 4, QUARTER_TICKS * (1 if k != 2 else 2)) for k in (1, 2, 3)]
        for q, g, cost in nxt:
            if not cells.is_free(q):
                continue
            nd = d + cost
            if nd < dist.get((q, g), np.inf):
                dist[(q, g)] = nd
                prev[(q, g)] = (rc, f)
                heapq.heappush(heap, (nd, q, g))
    if best_goal is None:
        return None
    states = [best_goal]
    while states[-1] in prev:
        states.append(prev[states[-1]])
    states.reverse()
    path = [states[0][0]]
    for rc, _ in states[1:]:
        if rc != path[-1]:
            path.append(rc)
    wps = corners(cells, path, goal_xy)
    if entry * TICK_M > 0.03:  # off the start cell's centre: go there first, not diagonally
        wps = np.vstack([cells.centre(start), wps])
    return Route(path, wps, best_cost, np.asarray(goal_xy, float), float(goal_heading))


def corners(cells: Cells, path: list, goal_xy) -> np.ndarray:
    """The cell centres where the route changes direction, then the goal itself."""
    pts = []
    for i in range(1, len(path) - 1):
        a = np.subtract(path[i], path[i - 1])
        b = np.subtract(path[i + 1], path[i])
        if (a != b).any():
            pts.append(cells.centre(path[i]))
    if len(path) > 1:
        pts.append(cells.centre(path[-1]))
    pts.append(np.asarray(goal_xy, float))
    out = [pts[0]]
    for p in pts[1:]:
        if np.hypot(*(p - out[-1])) > 1e-6:
            out.append(p)
    return np.array(out)


def path_length(route: Route) -> float:
    pts = np.vstack([route.waypoints])
    return float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) > 1 else 0.0
