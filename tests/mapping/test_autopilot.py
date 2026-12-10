"""Stage 11: the planner on synthetic mazes, the tracker's prediction, compass and scan updates,
the controller driven in closed loop on perfect kinematics, and rule 1 leakage."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2] / "source"
sys.path.insert(0, str(SRC / "mapping"))
sys.path.insert(0, str(SRC))
import autopilot as ap  # noqa: E402
import planner as pl  # noqa: E402

# a small maze: row r is y = 0.2 r, column c is x = 0.2 c
MAZE = [
    "#########",
    "#.......#",
    "#.#####.#",
    "#.#...#.#",
    "#.#.#.#.#",
    "#...#...#",
    "#########",
]


def fake_npz(rows=MAZE, res=0.05):
    walls = np.array([[ch == "#" for ch in r] for r in rows])
    h, w = walls.shape
    nx, ny = int(round(w * 0.2 / res)), int(round(h * 0.2 / res))
    origin = np.array([-0.1, -0.1])
    xs = origin[0] + (np.arange(nx) + 0.5) * res
    ys = origin[1] + (np.arange(ny) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    cr = np.clip(np.round(Y / 0.2).astype(int), 0, h - 1)
    cc = np.clip(np.round(X / 0.2).astype(int), 0, w - 1)
    cspace = ~walls[cr, cc]
    return {
        "cells_origin": np.array([0, 0]),
        "wall_cells": walls,
        "observed_cells": np.ones_like(walls),
        "cspace": cspace,
        "resolution": np.float64(res),
        "origin": origin,
        "wall_segments": maze_segments(walls),
    }


def maze_segments(walls):
    """Wall cells as 0.2 m pieces between neighbouring wall-cell centres."""
    segs = []
    h, w = walls.shape
    for r in range(h):
        for c in range(w):
            if not walls[r, c]:
                continue
            if c + 1 < w and walls[r, c + 1]:
                segs.append([0.2 * c, 0.2 * r, 0.2 * (c + 1), 0.2 * r])
            if r + 1 < h and walls[r + 1, c]:
                segs.append([0.2 * c, 0.2 * r, 0.2 * c, 0.2 * (r + 1)])
    return np.array(segs, float)


# --------------------------------------------------------------------------------- planner


def test_cells_room_cells_count_as_free_when_the_cspace_says_so():
    z = fake_npz()
    z["observed_cells"] = np.zeros_like(z["wall_cells"])  # the map decided nothing
    cells = pl.Cells.from_npz(z)
    assert cells.is_free((1, 1)) and cells.is_free((3, 3))  # both indices odd: room cells
    assert not cells.is_free((1, 2))  # an edge cell needs the map's decision
    assert not cells.is_free((0, 0))


def test_plan_straight_corridor_costs_forward_ticks_only():
    cells = pl.Cells.from_npz(fake_npz())
    route = pl.plan(cells, (0.2, 0.2, 0.0), (1.4, 0.2), 0.0)
    assert route.cells[0] == (1, 1) and route.cells[-1] == (1, 7)
    assert np.isclose(route.ticks, 6 * pl.FORWARD_TICKS)
    assert np.allclose(route.waypoints, [[1.4, 0.2]])


def test_plan_counts_turns_and_the_final_heading():
    cells = pl.Cells.from_npz(fake_npz())
    # down the left column, along the bottom row, facing +x at the end
    route = pl.plan(cells, (0.2, 0.2, 0.0), (0.6, 1.0), 0.0)
    assert route.cells[:5] == [(1, 1), (2, 1), (3, 1), (4, 1), (5, 1)]
    turns = pl.QUARTER_TICKS * 2  # face +y at the start, then +x at the corner
    assert np.isclose(route.ticks, 6 * pl.FORWARD_TICKS + turns)
    assert np.allclose(route.waypoints, [[0.2, 1.0], [0.6, 1.0]])


def test_plan_avoids_blocked_cells_and_reports_unreachable_goals():
    cells = pl.Cells.from_npz(fake_npz())
    first = pl.plan(cells, (0.2, 0.2, 0.0), (1.4, 1.0), np.pi / 2)
    assert (1, 4) in first.cells  # across the top
    cells.blocked.add((1, 4))
    second = pl.plan(cells, (0.2, 0.2, 0.0), (1.4, 1.0), np.pi / 2)
    assert (1, 4) not in second.cells and second.ticks > first.ticks
    cells.blocked.add((5, 2))
    assert pl.plan(cells, (0.2, 0.2, 0.0), (1.4, 1.0), np.pi / 2) is None


def test_plan_goes_to_the_start_cell_centre_first_when_off_it():
    cells = pl.Cells.from_npz(fake_npz())
    route = pl.plan(cells, (0.2, 0.27, 0.0), (1.4, 0.2), 0.0)
    assert np.allclose(route.waypoints[0], [0.2, 0.2])


# --------------------------------------------------------------------------------- tracker


def test_predict_moves_by_the_nominal_ticks():
    t = ap.Tracker((0.0, 0.0, 0.0))
    t.predict(ap.FORWARD, 10)
    assert np.allclose(t.x, [0.3, 0.0, 0.0])
    t.predict(ap.LEFT, 25)
    assert np.isclose(t.x[2], 25 * pl.TICK_RAD)
    t2 = ap.Tracker((0.0, 0.0, 0.0))
    t2.predict(ap.FORWARD | ap.RIGHT, 5)
    assert t2.x[0] > 0.14 and t2.x[1] < 0 and np.isclose(t2.x[2], -5 * pl.TICK_RAD)
    assert t2.P[0, 0] > ap.Tracker((0, 0, 0)).P[0, 0]


def test_compass_corrects_small_errors_and_refuses_45_degree_ones():
    t = ap.Tracker((0.0, 0.0, np.radians(92.0)), sd=(0.01, 0.01, np.radians(3.0)))
    assert t.update_heading(0.0)  # 92 deg is 2 deg off the 90 deg branch
    assert abs(np.degrees(t.x[2]) - 90.0) < 0.5
    before = t.x[2]
    assert not t.update_heading(40.0)  # valid and wrong by about 45 degrees
    assert t.x[2] == before


def test_compass_reanchors_after_consistent_rejections():
    t = ap.Tracker((0.0, 0.0, 0.0), sd=(0.01, 0.01, np.radians(0.5)))
    # a collision turned the robot by 30 degrees without the prediction knowing
    results = [t.update_heading(30.0) for _ in range(ap.PSI_REANCHOR)]
    assert results[:-1] == [False] * (ap.PSI_REANCHOR - 1) and results[-1]
    assert abs(np.degrees(t.x[2]) - 30.0) < 0.5


def corridor_scan(pose, segs, n=160, fov_deg=120.0, max_range=2.4):
    """Ray-cast a scan (robot frame) against segments."""
    x, y, th = pose
    pts = []
    for b in np.radians(np.linspace(-fov_deg / 2, fov_deg / 2, n)):
        d = np.array([np.cos(th + b), np.sin(th + b)])
        best = np.inf
        for x0, y0, x1, y1 in segs:
            e = np.array([x1 - x0, y1 - y0])
            M = np.array([d, -e]).T
            if abs(np.linalg.det(M)) < 1e-12:
                continue
            t, s = np.linalg.solve(M, np.array([x0 - x, y0 - y]))
            if t > 0 and 0 <= s <= 1:
                best = min(best, t)
        if best < max_range:
            pts.append([best * np.cos(b), best * np.sin(b)])
    return np.array(pts)


def test_scan_update_converges_where_the_walls_constrain():
    segs = np.array([[0, 0, 3, 0], [0, 0.4, 3, 0.4], [2.0, 0, 2.0, 0.4]], float)
    truth = (1.0, 0.2, 0.0)
    xy = corridor_scan(truth, segs)
    t = ap.Tracker((1.04, 0.23, np.radians(2.0)), sd=(0.05, 0.05, np.radians(3.0)))
    assert t.update_scan(segs, xy, np.full(len(xy), 0.005))
    assert np.abs(t.x - truth).max() < 0.005


def test_scan_update_leaves_the_unconstrained_direction_to_the_prior():
    segs = np.array([[-5, 0, 5, 0], [-5, 0.4, 5, 0.4]], float)  # an endless corridor
    truth = (1.0, 0.2, 0.0)
    xy = corridor_scan(truth, segs)
    t = ap.Tracker((1.04, 0.23, np.radians(2.0)), sd=(0.05, 0.05, np.radians(3.0)))
    assert t.update_scan(segs, xy, np.full(len(xy), 0.005))
    assert abs(t.x[1] - 0.2) < 0.005 and abs(t.x[2]) < np.radians(0.3)
    assert abs(t.x[0] - 1.04) < 0.01  # along the corridor nothing is measured
    assert t.P[0, 0] > 10 * t.P[1, 1]


def test_scan_update_refuses_a_confident_prediction_the_scan_contradicts():
    segs = np.array([[0, 0, 3, 0], [0, 0.4, 3, 0.4], [1.4, 0, 1.4, 0.4]], float)
    xy = corridor_scan((1.0, 0.2, 0.0), segs)
    # a tight prediction 8 cm from the truth, with a wall 0.4 m ahead that says so: the prior
    # wins the fit, the wall stays unexplained, and the update is refused (counts as lost)
    t = ap.Tracker((1.08, 0.2, 0.0), sd=(0.005, 0.005, np.radians(0.3)))
    assert not t.update_scan(segs, xy, np.full(len(xy), 0.005))
    assert t.last_misfit > ap.SCAN_MISFIT_MAX
    assert t.scan_rejected == 1 and np.allclose(t.x, (1.08, 0.2, 0.0))
    # a small error is simply corrected
    t = ap.Tracker((1.02, 0.2, 0.0), sd=(0.005, 0.005, np.radians(0.3)))
    assert t.update_scan(segs, xy, np.full(len(xy), 0.005)) and t.last_misfit < 0.05


def test_tracker_learns_a_speed_bias_from_the_scan():
    """The robot moves 0.7 times the nominal speed down a corridor whose end wall it can see;
    the scan fits pull the speed scale towards 0.7 and the pose stays on the truth. (With the
    end out of range the error grows unseen; past ``SCAN_DMAX`` it is not corrected: see the
    stage 11 report.)"""
    segs = np.array([[0, 0, 4, 0], [0, 0.4, 4, 0.4], [2.4, 0, 2.4, 0.4]], float)
    t = ap.Tracker((0.2, 0.2, 0.0))
    truth = np.array([0.2, 0.2, 0.0])
    for _ in range(25):
        t.predict(ap.FORWARD, 4)
        truth[0] += 0.7 * 4 * pl.TICK_M
        xy = corridor_scan(truth, segs)
        t.update_scan(segs, xy, np.full(len(xy), 0.005))
    assert abs(t.scales[0] - 0.7) < 0.05
    assert abs(t.x[0] - truth[0]) < 0.02


def test_ping_usable_forgives_only_the_tick_mismatch_of_a_turn_bias():
    from types import SimpleNamespace as NS

    mismatch = "compass 361 deg vs 292 deg from the ticks"
    good = NS(confidence=0.25, reliable=False, warnings=[mismatch])
    assert ap.ping_usable(good, 1.23)
    assert not ap.ping_usable(good, None)  # the implied turn scale is not plausible
    low = NS(confidence=0.03, reliable=False, warnings=[])
    assert not ap.ping_usable(low, 1.0)
    other = NS(confidence=0.3, reliable=False, warnings=["compass valid on only 4 of 105 frames"])
    assert not ap.ping_usable(other, 1.0)
    assert ap.ping_usable(NS(confidence=0.3, reliable=True, warnings=[]), None)


def test_turn_scale_of_a_sweep():
    from types import SimpleNamespace as NS

    frames = [NS(psi=0.0)] * 86
    sweep = NS(frames=frames, ticks=85, turned_deg=361.0)
    assert abs(ap.turn_scale_of(sweep) - 361.0 / (85 * np.degrees(pl.TICK_RAD))) < 1e-9
    assert ap.turn_scale_of(NS(frames=frames, ticks=85, turned_deg=200.0)) is None
    assert ap.turn_scale_of(NS(frames=[NS(psi=np.nan)] * 86, ticks=85, turned_deg=361.0)) is None


# --------------------------------------------------------------------------------- control


def test_controller_reaches_the_goal_on_perfect_kinematics():
    """Closed loop with an empty scan: the tracker's prediction is the truth."""
    z = fake_npz()
    goal = np.array([1.4, 1.0, np.pi / 2])
    pilot = ap.Autopilot(z, None, goal, start_pose=np.array([0.2, 0.2, 0.0]), ping_when_lost=False)
    planned = pilot.route.ticks
    empty = ap.FrameObs(np.zeros((0, 2)), np.zeros(0), np.nan)
    ticks = 0
    for _ in range(500):
        out = pilot._control(empty)
        if out == ap.CHECKIN:
            break
        pilot.tracker.predict(*out)
        ticks += out[1]
    else:
        raise AssertionError("never checked in")
    x, y, th = pilot.tracker.x
    assert np.hypot(x - goal[0], y - goal[1]) < 0.03
    assert abs(np.degrees(pl.wrap(th - goal[2]))) <= ap.ALIGN_DEG
    assert ticks <= planned + 10


# --------------------------------------------------------------------------------- leakage


def _code(path: Path) -> str:
    body = path.read_text().split('"""', 2)[-1]
    return "\n".join(ln for ln in body.splitlines() if not ln.strip().startswith("#"))


def test_planner_and_autopilot_do_not_touch_ground_truth():
    forbidden = re.compile(
        r"gt\.json|poses\.json|truth|camera_fit|record_gt|vis_nav_sim|Scene\(|occupancy\(|"
        r"\.simulator|\.pose\(\)|distance_heading|shortest_path|oracle"
    )
    for name in ("planner.py", "autopilot.py"):
        assert not forbidden.search(_code(SRC / "mapping" / name)), name
    agent = _code(SRC / "my_agent.py")
    assert ".simulator" not in agent and ".pose()" not in agent
