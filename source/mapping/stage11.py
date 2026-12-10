"""Stage 11 evaluation: the autopilot driven to the goal in the local simulator (evaluation code:
it reads the simulator's true pose to score the tracking; the autopilot never sees it).

    uv run python source/mapping/stage11.py run 7 8 --map gt4 --runs 3 --tag dev
    uv run python source/mapping/stage11.py report --tag dev

``--map gt4`` uses ``cache/mapping/build/gt4-<seed>/map.npz`` (exploration data rendered like the
server's) and drives with ``msaa=4``; ``--map local`` uses ``local-<seed>`` and ``msaa=1`` (what
``my_agent.py --local`` does). Frames go through JPEG like the server's unless ``--raw``. Each run
has its own motion seed, so the noise differs between runs. Test seeds are refused without
``--allow-test``; holdout seeds always.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import autopilot as ap  # noqa: E402
import goal  # noqa: E402
import ping  # noqa: E402
import vis_nav_sim  # noqa: E402
from vis_nav_sdk.local import LocalSession, score  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "cache" / "mapping" / "stage11"
SEEDS = json.loads((Path(__file__).with_name("seeds.json")).read_text())
ACTION_NAMES = {1: "F", 2: "B", 4: "L", 8: "R", 5: "FL", 9: "FR"}


def check_seeds(seeds, allow_test: bool) -> None:
    for s in seeds:
        if s in SEEDS["holdout"]:
            raise SystemExit(f"seed {s} is a holdout seed: never here")
        if s in SEEDS["test"] and not allow_test:
            raise SystemExit(f"seed {s} is a test seed: ask the user, then pass --allow-test")
        if s not in SEEDS["dev"] and s not in SEEDS["test"]:
            raise SystemExit(f"seed {s} is not in seeds.json: a fresh seed counts as a test")


def run_episode(seed: int, map_kind: str, motion_seed: int, jpeg: bool = True,
                max_steps: int = 4000, ping_when_lost: bool = True, bias=None,
                start_offset=None) -> dict:
    """One drive. ``bias``: the simulator's motion-bias sigmas (speed scale, turn scale,
    curvature rad/m), drawn once per run, which a plain local session does not have.
    ``start_offset``: (dx, dy, dtheta) added to the pose the autopilot believes it starts at
    (a robot that does not start where it thinks: the ping must recover it)."""
    map_dir = ROOT / "cache" / "mapping" / "build" / f"{map_kind}-{seed}"
    z = np.load(map_dir / "map.npz", allow_pickle=True)
    mf = goal.load_map(z)
    msaa = 4 if map_kind == "gt4" else 1
    sess = LocalSession(seed, msaa=msaa, motion_seed=motion_seed)
    if bias is not None:
        sim = sess.simulator
        world = type(sim)(vis_nav_sim.Textures.find(download=False), seed,
                          motion_noise=vis_nav_sim.DEFAULT_NOISE, motion_bias=tuple(bias),
                          motion_seed=motion_seed, msaa=msaa)
        sess.simulator = world
        sess.initial_observation = type(sess.initial_observation)(
            world.initial_frame(), step=0, steps_left=sess.initial_observation.steps_left)
    est = goal.place(mf, list(sess.info.targets))
    start = ap.SPAWN.copy()
    if start_offset is not None:
        start = start + np.asarray(start_offset, float)
    pilot = ap.Autopilot(z, mf, est.pose, start_pose=start, ping_when_lost=ping_when_lost)
    obs = sess.initial_observation
    truth, track, compute, misfit, scan_ok = [], [], [], [], []
    result = None
    while True:
        img = ping.encode_jpeg(obs.image) if jpeg else obs.image
        t0 = time.perf_counter()
        out = pilot.act(img)
        compute.append(time.perf_counter() - t0)
        # the tracker after ``act`` holds the pose at this frame (corrected by it)
        if pilot.mode != "ping":
            truth.append(sess.pose())
            track.append(pilot.tracker.x.copy())
            misfit.append(pilot.tracker.last_misfit)
            scan_ok.append(pilot.tracker.last_scan_ok)
        if out == ap.CHECKIN:
            result = sess.checkin()
            break
        if sess.simulator.steps + out[1] > max_steps:
            break
        obs = sess.step(out[0], out[1])
    dist, head = sess.distance_heading() if result is None else (
        result.arrival.distance_m if result.arrival else sess.simulator.distance_heading()[0],
        result.arrival.heading_deg if result.arrival else sess.simulator.distance_heading()[1],
    )
    steps = sess.simulator.steps
    oracle = sess.simulator.oracle_steps
    tier, points, _ = score(dist, head, oracle / max(steps, oracle))
    T, E = np.array(truth), np.array(track)
    # the log's pose is the one the action was chosen from; compare the tracker after each step
    pos_err = np.hypot(*(E[:, :2] - T[:, :2]).T) if len(T) else np.zeros(1)
    th_err = np.degrees(np.abs(ap.pl.wrap(E[:, 2] - T[:, 2]))) if len(T) else np.zeros(1)
    goal_err = float(np.hypot(*(est.pose[:2] - np.array(sess.simulator.target[:2]))))
    return {
        "seed": seed, "map": map_kind, "motion_seed": motion_seed, "checked_in": result is not None,
        "tier": tier, "points": points, "distance_m": float(dist), "heading_deg": float(head),
        "steps": int(steps), "oracle_steps": int(oracle), "spl": float(oracle / max(steps, oracle)),
        "planned_ticks": float(pilot.route.ticks) if pilot.route else None,
        "goal_est_err_m": goal_err, "goal_conf": float(est.confidence),
        "track_err_median_m": float(np.median(pos_err)), "track_err_max_m": float(pos_err.max()),
        "track_err_final_m": float(pos_err[-1]), "track_head_err_max_deg": float(th_err.max()),
        "bias": list(bias) if bias is not None else None,
        "drawn_bias": list(sess.simulator.drawn_bias()) if bias is not None else None,
        "start_offset": list(start_offset) if start_offset is not None else None,
        "pings": len(pilot.pings), "replans": pilot.replans, "notes": pilot.notes[:30],
        "compute_median_ms": 1000 * float(np.median(compute)),
        "compute_max_ms": 1000 * float(np.max(compute)),
        "misfit": np.round(misfit, 3).tolist(), "scan_ok": scan_ok,
        "truth": T.round(4).tolist(), "track": E.round(4).tolist(),
        "goal_est": est.pose.round(4).tolist(), "goal_true": list(sess.simulator.target),
        "route": pilot.route.waypoints.round(3).tolist() if pilot.route else [],
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("seeds", type=int, nargs="+")
    r.add_argument("--map", default="gt4", choices=["gt4", "local", "gt"])
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--first", type=int, default=0, help="first run index (motion seed 1000 s + k)")
    r.add_argument("--tag", default="dev")
    r.add_argument("--raw", action="store_true")
    r.add_argument("--no-ping", action="store_true")
    r.add_argument("--allow-test", action="store_true")
    r.add_argument("--bias", type=float, nargs=3, help="motion-bias sigmas: speed turn curvature")
    r.add_argument("--start-offset", type=float, nargs=3, help="dx dy dtheta(deg) of the belief")
    q = sub.add_parser("report")
    q.add_argument("--tag", default="dev")
    f = sub.add_parser("figure")
    f.add_argument("--tag", default="dev")
    f.add_argument("--runs", nargs="+", help="file stems, e.g. dev_gt4_7_0 (default: run 0s)")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "run":
        check_seeds(a.seeds, a.allow_test)
        for s in a.seeds:
            for k in range(a.first, a.first + a.runs):
                ms = 1000 * s + k
                t0 = time.time()
                off = None
                if a.start_offset:
                    off = (a.start_offset[0], a.start_offset[1], np.radians(a.start_offset[2]))
                res = run_episode(s, a.map, ms, jpeg=not a.raw, ping_when_lost=not a.no_ping,
                                  bias=a.bias, start_offset=off)
                res["wall_s"] = time.time() - t0
                f = OUT / f"{a.tag}_{a.map}_{s}_{k}.json"
                f.write_text(json.dumps(res))
                print(summary_line(res), flush=True)
    elif a.cmd == "report":
        rows = [json.loads(f.read_text()) for f in sorted(OUT.glob(f"{a.tag}_*.json"))]
        for res in rows:
            print(summary_line(res))
        print_table(rows)
    else:
        stems = a.runs or sorted({f.stem for f in OUT.glob(f"{a.tag}_*_0.json")})
        for stem in stems:
            out = ROOT / "reports" / "figures" / f"stage11_{stem}.png"
            figure(json.loads((OUT / f"{stem}.json").read_text()), out)
            print(out)


def print_table(rows: list) -> None:
    """Per seed and overall: the report's table rows (markdown)."""
    groups = {}
    for r in rows:
        groups.setdefault(r["seed"], []).append(r)
    groups["all"] = rows
    print("| seed | runs | reached | perfect | points | distance, median / max (cm) | "
          "heading, median / max (deg) | steps / oracle | SPL, min | tracking error, "
          "median / max (cm) | pings | ms per step |")
    print("|" + "---|" * 12)
    for k, g in groups.items():
        d = np.array([r["distance_m"] for r in g]) * 100
        h = np.array([r["heading_deg"] for r in g])
        print(
            f"| {k} | {len(g)} | {sum(r['tier'] != 'failed' for r in g)} | "
            f"{sum(r['tier'] == 'perfect' for r in g)} | {np.mean([r['points'] for r in g]):.1f} | "
            f"{np.median(d):.1f} / {d.max():.1f} | {np.median(h):.1f} / {h.max():.1f} | "
            f"{np.mean([r['steps'] / r['oracle_steps'] for r in g]):.3f} | "
            f"{min(r['spl'] for r in g):.2f} | "
            f"{100 * np.median([r['track_err_median_m'] for r in g]):.1f} / "
            f"{100 * max(r['track_err_max_m'] for r in g):.1f} | {sum(r['pings'] for r in g)} | "
            f"{np.median([r['compute_median_ms'] for r in g]):.0f} |"
        )


def figure(r: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gt = json.loads((ROOT / "data" / f"{r['map']}-{r['seed']}" / "gt.json").read_text())
    z = np.load(ROOT / "cache" / "mapping" / "build" / f"{r['map']}-{r['seed']}" / "map.npz",
                allow_pickle=True)
    fig, ax = plt.subplots(figsize=(8, 8))
    for i, row in enumerate(gt["grid"]):
        for j, ch in enumerate(row):
            if ch == "#":
                ax.add_patch(plt.Rectangle((0.2 * j - 0.1, 0.2 * i - 0.1), 0.2, 0.2,
                                           color="#e6e6e6", lw=0, zorder=0))
    for x0, y0, x1, y1 in z["wall_segments"]:
        ax.plot([x0, x1], [y0, y1], color="k", lw=0.8, zorder=1)
    route = np.array([[0.2, 2.6], *r["route"]]) if r["route"] else None
    T, E = np.array(r["truth"]), np.array(r["track"])
    if route is not None:
        ax.plot(route[:, 0], route[:, 1], "-", color="#9ecae1", lw=6, alpha=0.7, zorder=2,
                label="ruta planeada (al final)")
    ax.plot(T[:, 0], T[:, 1], "-", color="#08519c", lw=1.6, zorder=3, label="camino real")
    ax.plot(E[:, 0], E[:, 1], "--", color="#e6550d", lw=1.2, zorder=4, label="camino estimado")
    ax.plot(*gt["spawn"][:2], "k*", ms=13, zorder=5, label="salida")
    ax.plot(*r["goal_true"][:2], "y*", ms=16, mec="k", zorder=5, label="meta real")
    ax.plot(*r["goal_est"][:2], "o", color="#d62728", ms=5, zorder=6, label="meta estimada")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    ax.set_title(
        f"Semilla {r['seed']} ({r['map']}): {r['tier']}, {r['points']:.0f}/10 pts\n"
        f"llegada a {100 * r['distance_m']:.1f} cm y {r['heading_deg']:.1f} grados; "
        f"{r['steps']} ticks (ruta óptima {r['oracle_steps']})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def summary_line(r: dict) -> str:
    return (
        f"seed {r['seed']} {r['map']} ms {r['motion_seed']}: {r['tier']:8s} "
        f"{r['points']:.0f} pts | dist {100 * r['distance_m']:.1f} cm "
        f"head {r['heading_deg']:.1f} deg | steps {r['steps']} / oracle {r['oracle_steps']} "
        f"(spl {r['spl']:.2f}) | goal est err {100 * r['goal_est_err_m']:.1f} cm | "
        f"track med {100 * r['track_err_median_m']:.1f} max {100 * r['track_err_max_m']:.1f} cm | "
        f"pings {r['pings']} replans {r['replans']} | {r['compute_median_ms']:.0f} ms/step"
        + (f" | bias drawn {np.round(r['drawn_bias'], 3).tolist()}" if r.get("drawn_bias") else "")
    )


if __name__ == "__main__":
    main()
