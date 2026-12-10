"""Stage 11: drive to the goal on the map (pipeline code: camera frames, the map, the goal
estimate and the commanded actions; never the simulator's pose).

* ``Tracker``: the robot's pose and covariance. Every run starts at the spawn, the map's anchor,
  so the first pose is known. Each commanded tick moves the prediction by the simulator's nominal
  motion (0.03 m, 0.06 rad); each frame then corrects it twice:
  - the compass (heading modulo 90 degrees, stage 3), gated, because it is sometimes valid and
    wrong by about 45 degrees;
  - the frame's virtual scan matched to the map's wall segments, a Gauss-Newton fit with the
    prediction as a prior, so a corridor that constrains only one direction moves only that one.
* ``Autopilot.act(image)``: one step of the loop. It follows the planned route (``planner``) with
  a carrot on the route, turns in place at corners, aligns with the goal heading and checks in.
  When the scan has disagreed with the map for a while it pings (stage 10) and replans from the
  result. A wall seen ahead where the map has none blocks that cell and replans.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import heading as hd
import numpy as np
import ping
import planner as pl
import scan as sc
import segment as sg
import vo
import vp

FORWARD, BACKWARD, LEFT, RIGHT = 1, 2, 4, 8  # vis_nav_sdk.Action values
CHECKIN = "checkin"
SPAWN = np.array([0.2, 2.6, 0.0])  # every run starts here: the map's anchor (stage 6)
START_SD = (0.005, 0.005, float(np.radians(0.5)))
RESET_SD = (0.02, 0.02, float(np.radians(1.0)))  # after a reliable ping (stage 10: mm, 0.2 deg)

# motion noise per tick (the simulator's default is 0.3 and 0.1 of the commanded speeds; the
# floors cover the small drift of a straight drive)
SD_ALONG = 0.3 * pl.TICK_M
SD_TURN = 0.1 * pl.TICK_RAD
SD_FLOOR = np.array([0.002, 0.002, np.radians(0.15)])
# speed and turn scales: prior (a run's motion bias; nominal 1), random walk per tick, bounds
SCALE_SD = (0.3, 0.2)
SCALE_WALK = 0.002
SCALE_RANGE = (0.4, 1.8)
# compass
PSI_SD_DEG = 1.0
PSI_GATE_DEG = 8.0
PSI_REANCHOR = 4  # rejected readings in a row with one offset: take it (a collision turned us)
PSI_REANCHOR_SPREAD_DEG = 3.0
# scan to map
SCAN_DMAX = 0.12  # m: a point farther than this from every wall segment is not associated
SCAN_HUBER = 0.02  # m: robust weight scale
SCAN_SD_FLOOR = 0.01  # m, added to each point's own noise
SCAN_INFLATE = 6.0  # neighbouring columns are correlated (vo.COV_SCALE)
SCAN_MIN_POINTS = 25
SCAN_GATE_CHI2 = 16.0  # Mahalanobis distance of the correction from the prediction
SCAN_REACH = 2.6  # m: wall segments farther than this from the robot are not considered
SCAN_MISFIT_M = 0.04  # m: a point farther than this from every wall is not explained by the map
# fraction of unexplained points above which the update is refused. Dev (seeds 7 gt4, 8 local,
# 248 frames of successful runs): median 0.01, max 0.13; a confident pose 8 cm short of a wall
# 0.4 m ahead gives 0.36 (test)
SCAN_MISFIT_MAX = 0.3
LOST_FRAMES = 12  # consecutive rejected scan updates after which the robot pings
LOST_SD = 0.3  # m: ... or when the position's standard deviation grows past this
# control
CARROT_M = 0.2
ARRIVE_M = 0.02  # along the route, closer than this to a waypoint counts as there
TURN_IN_PLACE_DEG = 8.0
ARC_DEG = 2.5
FORWARD_REPEAT_MAX = 4
OFF_ROUTE_M = 0.14
ALIGN_DEG = 1.8  # final heading tolerance before checking in
BLOCK_AHEAD_M = 0.25  # a wall closer than this straight ahead, where the route goes on
BLOCK_POINTS = 6
MAX_PINGS = 4


def turn_scale_of(sweep) -> float | None:
    """The run's turn scale measured by a sweep: the compass turn over the nominal ticks
    (None when the compass did not see enough of the spin)."""
    valid = sum(np.isfinite(f.psi) for f in sweep.frames)
    if sweep.ticks < 30 or valid < ping.MIN_VALID or sweep.turned_deg < ping.TARGET_DEG - 5:
        return None
    k = sweep.turned_deg / (sweep.ticks * ping.TICK_DEG)
    return float(k) if SCALE_RANGE[0] <= k <= SCALE_RANGE[1] else None


def ping_usable(res, turn_scale: float | None) -> bool:
    """A ping the autopilot may trust. Stage 10 flags a sweep whose compass turn disagrees
    with the nominal ticks; under a per-run turn bias it always does (a 1.23 turn scale gives
    360 against 292 degrees), while the placement itself is fine. So that one warning is
    forgiven when the turn scale it implies is plausible; any other keeps the ping out."""
    if res.confidence < ping.PING_CONF_MIN:
        return False
    other = [w for w in res.warnings if not (w.startswith("compass ") and " from the ticks" in w)]
    return not other and (res.reliable or turn_scale is not None)


def _turn_repeat(err: float) -> int:
    return int(max(1, min(60, round(abs(np.degrees(err)) / np.degrees(pl.TICK_RAD)))))


@dataclass
class FrameObs:
    xy: np.ndarray  # (n, 2) robot frame (forward, left), metres
    sigma: np.ndarray
    psi: float  # compass, degrees modulo 90; NaN where invalid


def observe(img: np.ndarray, lsd=None, cam=None) -> FrameObs:
    cam = cam or sc.camera_config()
    seg = sg.segment(img)
    status = sc.scan_from_segmentation(seg, cam).status
    p = vo.scan_points(seg.rows, seg.top_rows, status, cam)
    h = hd.heading_from_segmentation(seg, lsd)
    return FrameObs(p.xy, p.sigma, h.psi if h.valid else np.nan)


class Tracker:
    """State ``(x, y, theta, speed scale, turn scale)``: the scales multiply the nominal tick
    motion and are learned from the corrections (a run may carry a motion bias; stage 4b saw
    0.44 to 1.29 times the nominal speed between drives)."""

    def __init__(self, pose=SPAWN, sd=START_SD, scale_sd=SCALE_SD) -> None:
        self.s = np.r_[np.array(pose, float), 1.0, 1.0]
        self.P = np.diag(np.square(np.r_[sd, scale_sd]))
        self._psi_rejected: list[float] = []
        self.scan_rejected = 0
        self.last_scan_ok = False
        self.last_scan_n = 0
        self.last_misfit = 0.0

    @property
    def x(self) -> np.ndarray:
        """The pose ``(x, y, theta)``: a view, so ``x[2] = ...`` writes through."""
        return self.s[:3]

    @x.setter
    def x(self, pose) -> None:
        self.s[:3] = pose

    @property
    def scales(self) -> np.ndarray:
        return self.s[3:]

    def reset(self, pose, sd=RESET_SD) -> None:
        """A new pose (a ping): the learned scales are kept, their correlations dropped."""
        self.s[:3] = np.array(pose, float)
        P = np.zeros((5, 5))
        P[:3, :3] = np.diag(np.square(sd))
        P[3:, 3:] = np.diag(np.diag(self.P)[3:])
        self.P = P
        self._psi_rejected.clear()
        self.scan_rejected = 0

    def set_turn_scale(self, k: float, sd: float = 0.03) -> None:
        """A measured turn scale (a ping's compass turn over its ticks)."""
        self.s[4] = k
        self.P[4, :] = 0.0
        self.P[:, 4] = 0.0
        self.P[4, 4] = sd**2

    @property
    def pos_sd(self) -> float:
        return float(np.sqrt(max(np.linalg.eigvalsh(self.P[:2, :2]))))

    # ---------------------------------------------------------------- prediction
    def predict(self, action: int, repeat: int = 1) -> None:
        v = pl.TICK_M * ((1 if action & FORWARD else 0) - (1 if action & BACKWARD else 0))
        sgn = -1 if action & BACKWARD else 1  # BACKWARD inverts the steering
        w = pl.TICK_RAD * sgn * ((1 if action & LEFT else 0) - (1 if action & RIGHT else 0))
        fa, ft = abs(v) / pl.TICK_M, abs(w) / pl.TICK_RAD
        q = np.diag([(SD_ALONG * fa) ** 2, (SD_TURN * ft) ** 2])
        for _ in range(int(repeat)):
            kv, kw = self.s[3], self.s[4]
            ve, we = kv * v, kw * w
            th = self.s[2] + we / 2
            c, s = np.cos(th), np.sin(th)
            self.s[:3] += (ve * c, ve * s, we)
            self.s[2] = float(pl.wrap(self.s[2]))
            F = np.eye(5)
            F[0, 2], F[1, 2] = -ve * s, ve * c
            F[0, 3], F[1, 3] = v * c, v * s
            F[2, 4] = w
            G = np.zeros((5, 2))
            G[0, 0], G[1, 0], G[2, 1] = c, s, 1.0
            Q = G @ q @ G.T
            Q[:3, :3] += np.diag(SD_FLOOR**2)
            Q[3, 3] += (SCALE_WALK * fa) ** 2
            Q[4, 4] += (SCALE_WALK * ft) ** 2
            self.P = F @ self.P @ F.T + Q

    # ---------------------------------------------------------------- the compass
    def update_heading(self, psi_deg: float) -> bool:
        if not np.isfinite(psi_deg):
            return False
        z = np.radians(psi_deg)
        z = z + np.round((self.s[2] - z) / (np.pi / 2)) * np.pi / 2
        y = float(pl.wrap(z - self.s[2]))
        R = np.radians(PSI_SD_DEG) ** 2
        S = self.P[2, 2] + R
        limit = max(PSI_GATE_DEG, 3.0 * np.degrees(np.sqrt(self.P[2, 2])))
        if abs(np.degrees(y)) > limit:
            self._psi_rejected.append(np.degrees(y))
            r = self._psi_rejected[-PSI_REANCHOR:]
            if len(r) == PSI_REANCHOR and np.ptp(r) < PSI_REANCHOR_SPREAD_DEG:
                self.s[2] = float(pl.wrap(self.s[2] + np.radians(np.mean(r))))
                self.P[2, 2] = max(self.P[2, 2], np.radians(3.0) ** 2)
                self._psi_rejected.clear()
                return True
            return False
        self._psi_rejected.clear()
        R = R * max(1.0, y * y / S)  # heavy tail: a large innovation counts for less
        S = self.P[2, 2] + R
        K = self.P[:, 2] / S
        self.s = self.s + K * y
        self.s[2] = float(pl.wrap(self.s[2]))
        self.s[3:] = np.clip(self.s[3:], *SCALE_RANGE)
        self.P = self.P - np.outer(K, self.P[2, :])
        self.P = 0.5 * (self.P + self.P.T)
        return True

    # ---------------------------------------------------------------- the scan
    def update_scan(self, segments: np.ndarray, xy: np.ndarray, sigma: np.ndarray) -> bool:
        """Fit the frame's scan to the map's wall segments with the prediction (pose and
        scales) as a prior; the scales move through their correlation with the pose."""
        self.last_scan_ok, self.last_scan_n = False, 0
        if len(xy) < SCAN_MIN_POINTS:
            self.scan_rejected += 1
            return False
        s0 = self.s.copy()
        mid = (segments[:, :2] + segments[:, 2:]) / 2
        segs = segments[np.hypot(*(mid - s0[:2]).T) < SCAN_REACH + 0.3]
        if len(segs) == 0:
            self.scan_rejected += 1
            return False
        Pinv = np.linalg.inv(self.P)
        w0 = 1.0 / (SCAN_INFLATE * (np.maximum(sigma, 0.0) + SCAN_SD_FLOOR) ** 2)
        p = s0.copy()
        H = Pinv
        n_keep = 0
        a, b = segs[:, :2], segs[:, 2:]
        ab = b - a
        ab2 = np.maximum((ab * ab).sum(-1), 1e-12)
        idx = np.arange(len(xy))

        def nearest(p):
            c, s = np.cos(p[2]), np.sin(p[2])
            wx = p[0] + c * xy[:, 0] - s * xy[:, 1]
            wy = p[1] + s * xy[:, 0] + c * xy[:, 1]
            q = np.c_[wx, wy][:, None, :]
            t = np.clip(((q - a) * ab).sum(-1) / ab2, 0, 1)
            diff = q - (a + t[..., None] * ab)
            d = np.hypot(diff[..., 0], diff[..., 1])
            j = d.argmin(1)
            return d[idx, j], diff[idx, j], c, s

        def delta_of(p):
            dp = p - s0
            dp[2] = float(pl.wrap(dp[2]))
            return dp

        for _ in range(8):
            dist, diff, c, s = nearest(p)
            keep = dist < SCAN_DMAX
            n_keep = int(keep.sum())
            if n_keep < SCAN_MIN_POINTS:
                break
            nrm = diff[keep] / np.maximum(dist[keep], 1e-9)[:, None]
            r = dist[keep]
            px, py = xy[keep, 0], xy[keep, 1]
            dth = np.c_[-s * px - c * py, c * px - s * py]
            J = np.zeros((n_keep, 5))
            J[:, 0], J[:, 1], J[:, 2] = nrm[:, 0], nrm[:, 1], (nrm * dth).sum(1)
            W = w0[keep] / (1 + (r / SCAN_HUBER) ** 2)
            H = J.T @ (J * W[:, None]) + Pinv
            g = J.T @ (W * r) + Pinv @ delta_of(p)
            delta = -np.linalg.solve(H, g)
            p = p + delta
            if np.abs(delta[:2]).max() < 1e-4 and abs(delta[2]) < 1e-4:
                break
        self.last_scan_n = n_keep
        # points the map does not explain at the fitted pose: a wall where the map has none,
        # or a wall the fit had to ignore (a confident prediction that is wrong)
        self.last_misfit = float((nearest(p)[0] > SCAN_MISFIT_M).mean())
        if n_keep < SCAN_MIN_POINTS or self.last_misfit > SCAN_MISFIT_MAX:
            self.scan_rejected += 1
            return False
        dp = delta_of(p)
        if float(dp[:3] @ np.linalg.inv(self.P[:3, :3]) @ dp[:3]) > SCAN_GATE_CHI2:
            self.scan_rejected += 1
            return False
        p[2] = float(pl.wrap(p[2]))
        p[3:] = np.clip(p[3:], *SCALE_RANGE)
        self.s = p
        P = np.linalg.inv(H)
        self.P = 0.5 * (P + P.T)
        self.scan_rejected = 0
        self.last_scan_ok = True
        return True


@dataclass
class StepLog:
    action: object
    repeat: int
    pose: np.ndarray
    mode: str
    scan_ok: bool
    note: str = ""


@dataclass
class Autopilot:
    """``act(image)`` returns ``(action, repeat)``, or ``CHECKIN``."""

    map_npz: object
    mf: object  # goal.MapField (for the ping)
    goal_pose: np.ndarray
    start_pose: np.ndarray = field(default_factory=lambda: SPAWN.copy())
    ping_when_lost: bool = True

    def __post_init__(self) -> None:
        self.cells = pl.Cells.from_npz(self.map_npz)
        self.segments = np.asarray(self.map_npz["wall_segments"], float)
        self.tracker = Tracker(self.start_pose)
        self.lsd = vp.make_lsd()
        self.cam = sc.camera_config()
        self.goal_pose = np.asarray(self.goal_pose, float)
        self.route: pl.Route | None = None
        self.wp = 0
        self.mode = "drive"
        self.last: tuple[int, int] | None = None
        self.sweep = ping.Sweep()
        self.pings: list = []
        self.log: list[StepLog] = []
        self.replans = 0
        self.notes: list[str] = []
        self._replan()

    # ---------------------------------------------------------------- planning
    def _replan(self) -> bool:
        self.route = pl.plan(self.cells, self.tracker.x, self.goal_pose[:2], self.goal_pose[2])
        if self.route is None and self.cells.blocked:
            # the cells blocked while driving may have been seen from a wrong pose: forget them
            self.notes.append(f"no route: unblocking {len(self.cells.blocked)} cell(s)")
            self.cells.blocked.clear()
            self.route = pl.plan(self.cells, self.tracker.x, self.goal_pose[:2], self.goal_pose[2])
        self.wp = 0
        self._leg_start = self.tracker.x[:2].copy()
        self.replans += 1
        if self.route is None:
            self.notes.append("no route to the goal on the map")
        return self.route is not None

    def start(self) -> None:
        """Take over from here (after someone else drove): plan from the tracked pose."""
        self.mode = "drive"
        self._replan()

    def note_ping(self, res) -> None:
        """A ping made outside the autopilot (the P key): take its pose if it is reliable."""
        if res is not None and res.reliable:
            self.tracker.reset(res.pose)
        self.last = None

    def _segment(self):
        """The current route leg: from the previous waypoint (or the pose at planning) to the
        current one."""
        wps = self.route.waypoints
        b = wps[self.wp]
        a = wps[self.wp - 1] if self.wp > 0 else self._leg_start
        return a, b

    # ---------------------------------------------------------------- the loop
    def track(self, image: np.ndarray) -> FrameObs:
        """Move the pose by the last commanded action, then correct it with this frame. Also
        used while someone else drives: set ``last`` to what they sent."""
        if self.last is not None:
            self.tracker.predict(*self.last)
        self.last = None
        obs = observe(image, self.lsd, self.cam)
        self.obs = obs
        self.tracker.update_heading(obs.psi)
        self.tracker.update_scan(self.segments, obs.xy, obs.sigma)
        return obs

    def act(self, image: np.ndarray):
        if self.mode == "ping":
            out = self._ping_step(image)
            if out is not None:
                return self._emit(out, "ping")
        obs = self.track(image)
        if self.ping_when_lost and len(self.pings) < MAX_PINGS and (
            self.tracker.scan_rejected >= LOST_FRAMES or self.tracker.pos_sd > LOST_SD
        ):
            self.notes.append(
                f"lost (scan rejected {self.tracker.scan_rejected}, "
                f"sd {self.tracker.pos_sd:.2f} m): ping"
            )
            self.mode = "ping"
            self.sweep.start()
            self.sweep.add(image)
            return self._emit((LEFT, 1), "ping")
        return self._emit(self._control(obs), self.mode)

    def _emit(self, out, mode: str):
        t = self.tracker
        if out == CHECKIN:
            self.last = None
            self.log.append(StepLog(CHECKIN, 0, self.tracker.x.copy(), mode, t.last_scan_ok))
            return CHECKIN
        self.last = (int(out[0]), int(out[1]))
        self.log.append(StepLog(out[0], out[1], t.x.copy(), mode, t.last_scan_ok))
        return out

    def _ping_step(self, image):
        self.sweep.add(image)
        if self.sweep.active:
            return (LEFT, 1)
        try:
            res = ping.locate(self.mf, self.sweep)
        except Exception as exc:  # noqa: BLE001 - a failed ping must not end the run
            self.notes.append(f"ping failed: {exc}")
            res = None
        self.pings.append(res)
        k = turn_scale_of(self.sweep)
        if res is not None and ping_usable(res, k):
            self.tracker.reset(res.pose)
            if k is not None:
                self.tracker.set_turn_scale(k)
            self.notes.append(
                f"ping: {np.round(res.pose, 3).tolist()} conf {res.confidence:.2f}"
                + (f", turn scale {k:.2f}" if k is not None else "")
            )
        else:
            # keep the tracked pose, turned by the sweep's measured spin
            turned = np.radians(self.sweep.turned_deg)
            self.tracker.x[2] = float(pl.wrap(self.tracker.x[2] + turned))
            self.tracker.scan_rejected = 0
            self.tracker.P[:3, :3] += np.diag([0.05**2, 0.05**2, np.radians(5) ** 2])
            self.notes.append("ping not reliable: keeping the tracked pose")
        self.mode = "drive"
        self.last = None
        self._replan()
        return None

    def _control(self, obs: FrameObs):
        x, y, th = self.tracker.x
        if self.route is None and not self._replan():
            return (LEFT, 4)  # nothing to follow: look around (the scan may recover)
        wps = self.route.waypoints
        # advance past reached waypoints
        while self.wp < len(wps):
            a, b = self._segment()
            u = b - a
            L = float(np.hypot(*u))
            if L < 1e-6:
                self.wp += 1
                continue
            u = u / L
            along = float((b - (x, y)) @ u)
            if along < ARRIVE_M:
                self.wp += 1
                continue
            break
        if self.wp >= len(wps):
            self.mode = "align"
            err = float(pl.wrap(self.goal_pose[2] - th))
            if abs(np.degrees(err)) > ALIGN_DEG:
                return (LEFT if err > 0 else RIGHT, _turn_repeat(err))
            self.mode = "done"
            return CHECKIN
        self.mode = "drive"
        a, b = self._segment()
        u = (b - a) / np.hypot(*(b - a))
        rel = np.array([x, y]) - a
        cross = float(u[0] * rel[1] - u[1] * rel[0])
        along_from_a = float(rel @ u)
        remaining = float((b - (x, y)) @ u)
        if abs(cross) > OFF_ROUTE_M:
            self.notes.append(f"off the route by {cross:.2f} m: replan")
            self._replan()
            return self._control(obs)
        carrot = a + u * min(along_from_a + CARROT_M, along_from_a + remaining)
        bearing = float(np.arctan2(carrot[1] - y, carrot[0] - x))
        err = float(pl.wrap(bearing - th))
        if abs(np.degrees(err)) > TURN_IN_PLACE_DEG:
            return (LEFT if err > 0 else RIGHT, _turn_repeat(err))
        if self._blocked_ahead(obs, remaining):
            return self._control(obs)
        if abs(np.degrees(err)) > ARC_DEG:
            return (FORWARD | (LEFT if err > 0 else RIGHT), 1)
        n = int(np.clip(np.floor(remaining / pl.TICK_M), 1, FORWARD_REPEAT_MAX))
        return (FORWARD, n)

    def _blocked_ahead(self, obs: FrameObs, remaining: float) -> bool:
        """A wall straight ahead, closer than the route's next stop: block the cell behind it."""
        if len(obs.xy) == 0 or not self.tracker.last_scan_ok:
            return False  # only a pose the scan agrees with may block a cell
        ahead = (np.abs(obs.xy[:, 1]) < 0.05) & (obs.xy[:, 0] > 0.02)
        lim = min(BLOCK_AHEAD_M, remaining - 0.05)
        hit = ahead & (obs.xy[:, 0] < lim)
        if hit.sum() < BLOCK_POINTS:
            return False
        x, y, th = self.tracker.x
        d = float(np.median(obs.xy[hit, 0]))
        wall = np.array([x + d * np.cos(th), y + d * np.sin(th)])  # walls lie on cell centres
        cell = self.cells.cell_of(wall)
        if cell in self.cells.blocked:
            return False
        self.cells.blocked.add(cell)
        self.notes.append(f"wall ahead at {d:.2f} m: cell {cell} blocked, replan")
        self._replan()
        return True
