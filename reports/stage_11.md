# Stage 11: planner and autopilot

Plan revision in force: **revision 11** (read from disk; added at the user's request, 2026-12-02).

Status: **built; every dev criterion passes, including under a strong per-run motion bias and a wrong start belief. 48 of 48 final runs reach the goal, all within 2.4 cm and 1.8°. On the test seeds (scored once, at the user's request): 50 of 50 reach the goal, 25 of 25 normal runs perfect.** The course server was never used.

- **Normal conditions** (challenge motion noise, JPEG frames, `msaa=4`, maps built from `gt4` data): 20 of 20 runs score the full 10 points; arrival median 0.9 cm and 1.0°, worst 2.2 cm and 1.5°; 0.99 of the oracle's ticks; tracking error median 4 mm; 46 ms per step; no ping.
- **Strong motion bias** (speed scale drawn with σ 0.3, turn scale σ 0.15, curvature σ 0.05 rad/m; drawn speeds 0.25× to 1.37×): 20 of 20 reach the goal within 2.4 cm; 9.0 points on average. The points lost are SPL: a robot at 0.25× speed needs four times the ticks, and the oracle's count assumes none. No ping was needed: the tracker learns the speed and turn scales.
- **Wrong start belief** (0.2 m off, or 30° off): 8 of 8 recover (6 by a ping, 2 by the scan alone) and reach the goal within 2.4 cm; 7.8 points on average (a ping costs about 110 ticks).
- **The real SDK loop**, `my_agent.py --local 7 --data data/gt4-7 --auto` on SDL's dummy display: PERFECT 10/10, 0.00 m, 1°, 842 steps, SPL 1.00, 47 ms per step (before the bias work; the normal-condition numbers did not change with it).
- **Failed: the `local-7` map** (built from the msaa 1 recording). Its drive 2 took a wrong 90° heading branch, so the map has corridors through real walls and the goal is placed 2.6 m off; the autopilot fails there. `--local 7` without `--data data/gt4-7` uses that map. The fault is in the map (stages 4 to 7 on msaa 1 frames), not in this stage; it is not fixed here.

## What was built

| file | what |
|---|---|
| `source/mapping/planner.py` (new, pipeline) | `Cells.from_npz` (free lattice cells), `plan` (Dijkstra over cell × facing, costs in ticks), `corners` |
| `source/mapping/autopilot.py` (new, pipeline) | `Tracker` (pose plus speed and turn scales; prediction, gated compass, scan-to-map fit with the prediction as a prior), `Autopilot` (`track`, `act`, ping when lost, wall-ahead blocking), `ping_usable`, `turn_scale_of` |
| `source/my_agent.py` | A toggles the autopilot, `--auto` starts with it; the pose is tracked during keyboard driving too; route, tracked pose and learned motion scales shown; P's ping resets the tracker |
| `source/mapping/stage11.py` (evaluation) | episodes in the local simulator, `--bias`, `--start-offset`, `--first`, report table, figures; test seeds refused without `--allow-test`, holdout always |
| `tests/mapping/test_autopilot.py` | 16 tests: planner costs, blocked cells, room cells, prediction, compass gate and re-anchor, scan fit (constrained and unconstrained directions, refusal), speed-scale learning, ping acceptance, turn scale of a sweep, closed-loop control on perfect kinematics, leakage |
| `data/gt4-9`, `data/gt4-10`, `cache/mapping/build/gt4-{7,8,9,10}/` | dev recordings (server rendering) and their maps, built with `build_map.py` |

Reproduce (at most about 6 simulators at once: 16 in parallel ran out of GPU memory):
```
uv run python source/mapping/stage11.py run 7 8 9 10 --map gt4 --runs 5 --tag final
uv run python source/mapping/stage11.py run 7 8 9 10 --map gt4 --runs 5 --first 10 --tag finalbias --bias 0.3 0.15 0.05
uv run python source/mapping/stage11.py run 7 8 9 10 --map gt4 --runs 1 --first 10 --tag finalkidxy --start-offset 0.2 0 0
uv run python source/mapping/stage11.py run 7 8 9 10 --map gt4 --runs 1 --first 11 --tag finalkidth --start-offset 0 0 30
uv run python source/mapping/stage11.py report --tag final
uv run python source/mapping/stage11.py figure --tag final
```

## Method

- **Planner.** The maze is a lattice of 0.2 m cells and a free cell's centre is 0.2 m from the wall planes on either side, so a route through cell centres is as far from the walls as possible. Free: not a wall cell, decided by the map (stage 7 decides edge cells and posts) or a room cell (both indices odd, never a wall), and its centre in the configuration space. Dijkstra over (cell, facing) with costs in ticks, the unit SPL counts: a cell forward 6.7, a quarter turn 26.2, plus the final turn to the goal heading. On the seed 8 map the planned route costs 649 ticks against the oracle's 650.
- **Tracking.** Every run starts at the spawn, the map's anchor, so the first pose is known. The state is the pose plus a speed scale and a turn scale (prior 1 ± 0.3 and 1 ± 0.2, a slow random walk). Each commanded tick moves the prediction by the nominal motion (0.03 m, 0.06 rad, measured) times the scales; each frame is then corrected by the compass (gated at 8° or 3σ, re-anchored after 4 consistent refusals, as in stage 4) and by its virtual scan fitted to the map's wall segments (Gauss-Newton with the prediction as a prior). The scales move through their correlation with the pose, so a corridor's end wall measures the speed and the compass measures the turn rate. An update is refused if it moves the pose beyond χ² = 16 of the prediction or if more than 30 % of the scan points are unexplained by the map at the fitted pose.
- **Control.** A carrot 0.2 m ahead on the current leg; turn in place beyond 8° of heading error, one arc tick between 2.5° and 8°, otherwise up to 4 forward ticks. At the goal it turns to the goal heading within 1.8° and checks in.
- **When things go wrong.** 12 refused scan updates in a row, or a position s.d. above 0.3 m, start a ping (stage 10). The autopilot uses a ping whose confidence clears stage 10's 0.10 and whose only warning, if any, is the compass-versus-ticks mismatch with a plausible turn scale (0.4 to 1.8): under a turn bias stage 10 always raises that warning while the placement is fine. The ping's compass turn over its ticks also sets the turn scale. A wall seen straight ahead closer than the leg's end blocks that cell and replans, only when the scan agrees with the pose; if no route remains the blocks are forgotten.

**Tuned on dev:** `SCAN_MISFIT_MAX` = 0.3, from 248 frames of two successful runs (seed 7 `gt4`, seed 8 `local`; unexplained fraction median 0.01, max 0.13) and the synthetic case of a confident pose 8 cm short of a wall (0.36). The bias handling (scale states, ping acceptance, blocking only on a good scan, `LOST_SD` 0.15 → 0.3) was developed on the biased runs with motion seeds `1000 s + 0, 1` and the wrong-start runs with `1000 s + 0`; **the final tables use fresh motion seeds** (`1000 s + 10` to `+ 14`) for the bias and wrong-start cases. The normal-condition table reuses `1000 s + 0` to `+ 4`, the seeds of the first evaluation; its numbers are identical to that evaluation's to the millimetre on seeds 7 and 9, so the bias work did not change normal behaviour.

## Results (dev seeds; final code)

**Normal conditions** (5 runs per seed, a different motion seed per run):

| seed | runs | reached | perfect | points | distance, median / max (cm) | heading, median / max (deg) | steps / oracle | SPL, min | tracking error, median / max (cm) | pings | ms per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 5 | 5 | 5 | 10.0 | 1.8 / 2.0 | 0.5 / 1.4 | 0.995 | 1.00 | 0.3 / 1.8 | 0 | 42 |
| 8 | 5 | 5 | 5 | 10.0 | 0.6 / 2.1 | 1.0 / 1.2 | 0.986 | 1.00 | 0.3 / 1.3 | 0 | 51 |
| 9 | 5 | 5 | 5 | 10.0 | 1.9 / 2.2 | 1.4 / 1.5 | 0.998 | 0.99 | 0.4 / 2.7 | 0 | 35 |
| 10 | 5 | 5 | 5 | 10.0 | 0.5 / 1.6 | 1.0 / 1.2 | 0.985 | 1.00 | 0.4 / 4.3 | 0 | 49 |
| **all** | **20** | **20** | **20** | **10.0** | **0.9 / 2.2** | **1.0 / 1.5** | **0.991** | **0.99** | **0.4 / 4.3** | 0 | 46 |

**Strong motion bias** (5 runs per seed, fresh motion seeds):

| seed | runs | reached | perfect | points | distance, median / max (cm) | heading, median / max (deg) | steps / oracle | SPL, min | tracking error, median / max (cm) | pings | ms per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 5 | 5 | 5 | 9.0 | 1.6 / 2.4 | 0.7 / 1.3 | 1.113 | 0.68 | 0.3 / 1.7 | 0 | 38 |
| 8 | 5 | 5 | 5 | 8.8 | 1.0 / 1.4 | 0.2 / 1.8 | 1.175 | 0.78 | 0.4 / 2.4 | 0 | 49 |
| 9 | 5 | 5 | 5 | 9.6 | 0.4 / 2.0 | 1.6 / 1.6 | 1.021 | 0.81 | 0.4 / 3.4 | 0 | 42 |
| 10 | 5 | 5 | 5 | 8.6 | 0.7 / 1.7 | 1.2 / 1.7 | 1.324 | 0.42 | 0.4 / 46.2 | 0 | 48 |
| **all** | **20** | **20** | **20** | **9.0** | **1.0 / 2.4** | **0.9 / 1.8** | **1.158** | 0.42 | 0.4 / 46.2 | 0 | 43 |

The lowest SPL (0.42, seed 10) is a run drawn at 0.25× speed; the 46 cm tracking maximum is from the same run, early, before the speed scale was learned, and it was corrected without a ping.

**Wrong start belief** (one run per seed and case, fresh motion seeds):

| case | runs | reached | points | distance, median / max (cm) | pings | SPL, min |
|---|---|---|---|---|---|---|
| believes it is 0.2 m along x from the spawn | 4 | 4 | 7.8 | 1.3 / 2.1 | 3 | 0.69 |
| believes its heading is 30° off | 4 | 4 | 7.8 | 1.8 / 2.4 | 3 | 0.67 |

Figures: `figures/stage11_final_gt4_<seed>_0.png` (one per seed), `figures/stage11_finalbias_gt4_10_11.png` (0.25× speed), `figures/stage11_finalkidth_gt4_9_11.png` (30° off at the start: lost, ping, recovered).

![seed 7](figures/stage11_final_gt4_7_0.png)

![wrong start](figures/stage11_finalkidth_gt4_9_11.png)

Criteria (revision 11): every run reaches the goal ✔ (48 / 48); median arrival within 0.1 m and 10° ✔; SPL ≥ 0.95 on runs without a ping ✔ under normal conditions (with a bias the oracle's count is not reachable by a slow robot); tracking median < 2 cm ✔; < 100 ms per step ✔.

## Test seeds (scored once, with the user's go-ahead, 2026-12-02)

The user said to run them. Code frozen before recording (md5 of `autopilot.py` `c63eedfb…`, `planner.py` `8ae4e2c0…`, `stage11.py` `53dc4945…`, checked again before scoring). `data/gt4-21` to `gt4-25` were recorded (`record_gt.py --msaa 4`) and their maps built with `build_map.py`, as for dev. 5 normal runs and 5 biased runs (fresh motion seeds `1000 s + 10` to `+ 14`) per seed, run once.

**Normal conditions:**

| seed | runs | reached | perfect | points | distance, median / max (cm) | heading, median / max (deg) | steps / oracle | SPL, min | tracking error, median / max (cm) | pings |
|---|---|---|---|---|---|---|---|---|---|---|
| 21 | 5 | 5 | 5 | 10.0 | 1.1 / 1.6 | 1.3 / 1.7 | 0.993 | 1.00 | 0.3 / 1.7 | 0 |
| 22 | 5 | 5 | 5 | 10.0 | 0.3 / 1.9 | 1.0 / 1.5 | 0.990 | 1.00 | 0.4 / 1.2 | 0 |
| 23 | 5 | 5 | 5 | 10.0 | 2.0 / 2.3 | 1.0 / 1.8 | 0.985 | 1.00 | 0.3 / 1.6 | 0 |
| 24 | 5 | 5 | 5 | 10.0 | 0.5 / 1.8 | 0.8 / 1.6 | 0.985 | 0.99 | 0.4 / 1.2 | 0 |
| 25 | 5 | 5 | 5 | 10.0 | 1.1 / 2.1 | 0.9 / 1.8 | 0.982 | 1.00 | 0.3 / 2.5 | 0 |
| **all** | **25** | **25** | **25** | **10.0** | **1.1 / 2.3** | **1.0 / 1.8** | **0.987** | **0.99** | **0.3 / 2.5** | 0 |

**Strong motion bias** (σ 0.3, 0.15, 0.05):

| seed | runs | reached | perfect | points | distance, median / max (cm) | heading, median / max (deg) | steps / oracle | SPL, min | tracking error, median / max (cm) | pings |
|---|---|---|---|---|---|---|---|---|---|---|
| 21 | 5 | 5 | 5 | 9.4 | 1.3 / 2.4 | 0.3 / 0.8 | 1.058 | 0.77 | 0.4 / 1.8 | 0 |
| 22 | 5 | 5 | 5 | 9.8 | 1.3 / 3.6 | 1.0 / 1.2 | 1.024 | 0.87 | 0.4 / 1.8 | 0 |
| 23 | 5 | 5 | 5 | 9.4 | 0.5 / 1.5 | 0.9 / 1.6 | 1.031 | 0.87 | 0.3 / 1.6 | 0 |
| 24 | 5 | 5 | 5 | 8.6 | 1.5 / 2.8 | 1.4 / 1.9 | 1.275 | 0.53 | 0.4 / 72.7 | 3 |
| 25 | 5 | 5 | 5 | 9.0 | 1.6 / 1.8 | 1.1 / 1.5 | 1.125 | 0.76 | 0.3 / 2.5 | 0 |
| **all** | **25** | **25** | **25** | **9.2** | **1.3 / 3.6** | **0.9 / 1.9** | **1.102** | 0.53 | 0.3 / 72.7 | 3 |

50 of 50 reach the goal; all 50 within 3.6 cm and 1.9°. Two biased seed 24 runs pinged: one with a 1.5× turn scale, whose first ping was refused (the tracked pose was kept, the second ping was used); one with a 1.74× speed, lost once and recovered by its ping.

**Compute per step on test: 169 ms median (not < 100 ms as on dev).** Not the test mazes: a dev seed 7 run made right afterwards with the same code took 138 ms per step, against 43 ms earlier. The laptop was on battery (33 %) and OneDrive was syncing the project folder, which holds the new recordings and maps. Per frame on that machine state: `observe` 91 ms, `update_scan` 106 ms. The criterion is met on the earlier, unthrottled measurements only; re-measure on mains power with OneDrive paused.

## What failed, and limits

1. **First version under bias: 2 of 8 reached the goal** (motion seeds `+0, +1`). Two causes, both fixed: the tracker assumed the nominal speed, so it drifted along corridors faster than the gates allowed; and every ping it made was refused, because stage 10 flags any sweep whose compass turn disagrees with the ticks by more than 40°, which a turn scale of 1.23 always does (360° against 292°), although the four placements had confidence 0.24 to 0.31 (correct pings in stage 10: ≥ 0.19). The cells it then blocked from a wrong pose made it worse.
2. **First version, wrong start: 1 of 2 recovered.** The same refused-ping cause.
3. **A corridor with no visible end.** The speed is learned from walls across the direction of travel. If the robot drives more than about 2.5 m (the scan's range) without seeing one and the speed is far off, the error can exceed the 0.12 m association distance; the scan then refuses the update and the robot pings. Shown by a synthetic test; not seen in the 48 runs.
4. **16 simulators at once ran out of GPU memory** (`wgpu error: Out of Memory`); the runs were redone at 5 at a time. Not a code fault.
5. **The `local-7` map** (status line above).

## Not run, waiting for the user

- **A maze larger than 31 × 31:** not tried (a fresh maze counts as a test).
- **The course server:** never run (it spends an attempt). Whether a server run carries a motion bias is not known; the autopilot handles both.
