# Drake tasks with C3

Three tasks run in Drake instead of RoboSimStudio, with dairlib's
contact-implicit controllers as tools: `examples/block_ramp` (a Franka
pushes a cube up a ramp), `examples/jack` (a TriFinger reorients a jack) and
`examples/wuji` (a Wuji hand turns a cube on its palm). They come from
dairlib's `eric/LLM_C3` branch, where an LLM proposes samples and subgoals
for C3; here a GaP policy written by the agent does all of that.

## Running one

```bash
uv sync --python 3.12                    # this package and graph-as-policy; RoboSimStudio is the rss extra
controllers/build.sh                     # the server, against dairlib's eric/LLM_C3 head
uv run asl-run --config examples/block_ramp/config.yaml   # rebuilds first if the branch has moved
uv run asl-log outputs/block_ramp/<timestamp>        # the training log, also written after every iteration
```

A config selects the backend with `execution.backend: drake`; the loop,
the feedback conditions and the reports are the same as for any task. Video
is not recorded, so the `visual` feedback form is refused.

## With and without the skill

Each example has a second config, `configs/no_skill.yaml`: the base pipeline,
the same task, brief, tools (C3 and LCSFactory included), Drake simulation,
episodes and evaluator, with no skill library offered. Its runs go to
`outputs/<task>_no_skill/`, and `report.json` records `"skills"` either way,
so the two conditions compare directly.

```bash
uv run asl-run --config examples/block_ramp/config.yaml              # with the contact-implicit-control skill
uv run asl-run --config examples/block_ramp/configs/no_skill.yaml    # without it
```

## Watching episodes

With `execution.visualize: N` (the examples use 6) the first N episodes of
every batch each draw to their own Meshcat, Drake's browser viewer, on a
free localhost port from 7000, with the goal pose marked (a translucent green
box and an x/y/z triad). Watch them side by side:

```bash
uv run asl-watch          # http://localhost:8800: one to four per row; new episodes appear as they start
```

The dashboard lists every live viewer on the machine, training and held-out,
across parallel runs; filter by task, iteration or batch, and open any pane
in its own tab from its title. A viewer shows the simulation as it is
computed (Drake's step rate, not wall-clock time). `execution.record_replay:
true` also saves each visualized episode as `<episode>/replay.html`, a
standalone page to scrub through afterwards (5 to 7 MB each). On a remote
machine, forward port 8800 and the viewer ports (7000 up) to your browser.

To watch Wuji episodes after they ran, replay their captures in one Meshcat
on port 7000 (pydrake is not a dependency, hence `--with drake`):

```bash
uv run --with drake asl-replay outputs/wuji/<timestamp>                 # the delivered iterate's training episodes
uv run --with drake asl-replay outputs/rollout/wuji --episode 22        # an asl-rollout batch
uv run --with drake asl-replay <episode or batch dir> --html out.html   # a standalone page instead
```

Held-out batches in a run are not captured; record them with `asl-rollout`.

## What the agent gets

| | |
|---|---|
| `TASK.md` | The final goal and how it is scored, the robot and its limits, the object and obstacle models and where obstacles are welded, the state in Drake's order, and how to define the contact pairs. Nothing about stages or subgoals. |
| `models/` | The task's models, from the dairlib branch as built. |
| `defaults/` | The reference parameter files from the branch (C3 and LCSFactory options, OSC gains), and this repository's C3 controller switches. |
| `controllers_src/` | The controllers' source, to read. |
| `TOOLS.md` | The tools below. |
| `SKILLS.md`, `skills/` | The `contact-implicit-control` skill (`skill_library/`): how LCSFactory, C3 and the OSC form a receding-horizon loop, the parameters, and C3's limitations, with a loop node to adapt. Offered, never required. |

The tools are the same names on every task:

| Tool | |
|---|---|
| `sim.get_state`, `sim.get_object_pose` | Read the measured state |
| `sim.advance` | Run on with the current OSC target |
| `task.get_goal` | This episode's goal pose and the tolerance |
| `scene.describe`, `scene.signed_distance` | Names, contact group names and sizes, limits; distances at the measured object pose (on the hand, for a whole joint posture) |
| `lcs.make` | LCSFactory at the current state |
| `c3.solve` | C3 toward a target on an LCS; extra linear constraints (`constraints`) |
| `osc.track` | Track a C3 plan, or waypoints the policy writes, for a duration |

No tool reports contacts. The contact pairs exist only to build the LCS:
- `lcs.make` resolves each group to its closest pairs at the measured state
  and keeps which ones it chose to itself.
- `scene.describe` gives each group's name and number of candidate pairs,
  which is all `resolve_contacts_to_lists` needs.
- `c3.solve` reports the planned force per group, not per pair.

The simulation's true contacts reach only the recording, which the feedback
reads after the batch.

The agent may edit only `workflow/`, its parameter files included
(`workflow/params/`); see `controllers/README.md` for how the controllers
stay fixed.

## Trying subgraphs while writing

With `agent.trials` above 0 (the examples set 20), the session also gets
`./try.sh`. It runs subgraphs of the policy alone in Drake, in the order
named, before the training batch:

```bash
./try.sh push                                   # a subgraph alone; its inputs from --inputs
./try.sh locate push --episode 3 --seconds 10   # inputs bound from earlier subgraphs
./try.sh push --inputs '{"goal": {"position": {...}, "rotation": {...}}}'
```

Each run prints, for that one episode:
- what `FEEDBACK.md` would say about it, under the run's own feedback
  condition;
- the last subgraph's exit label;
- any error and its traceback;
- the number of C3 solves and their simulated time;
- the end of what the policy's scripts printed.

This lets the agent tune C3 on one push and see how the controller behaves
before the whole policy is committed to a batch.

- **Episodes.** Trial episodes are drawn by the task's own sampler with ids
  from 100000 up, so they are never training or held-out episodes. By
  default each trial uses a new one; `--episode N` repeats one.
- **Limits.** Each agent round gets `agent.trials` runs, of at most
  `agent.trial_seconds` simulated seconds each (0 means the episode's length).
  One trial runs at a time. Trials use the agent's turns, which is why the
  examples raise `max_turns` to 120.
- **The same rules as a batch.** The policy must pass `./validate.sh` before a
  trial starts. It runs without credentials, with the same tools, parameter
  files and solve latency. With `execution.visualize`, it is drawn live for
  `asl-watch`.
- **Records.** Every trial is kept in
  `iterations/kNNN/agent/roundR/trials/NNN/` with its request, the policy
  snapshot it ran, its batch and capture, and `report.md`. The ledger's
  `agent` event counts them (`trials`).

Trials do not count toward the training batch, and the agent sees nothing
of the held-out episodes either way. They do break with the paper's
protocol, in which the agent saw the simulator only through each
iteration's training batch. For runs comparable to the paper, set
`agent.trials: 0`.

## Episodes

Each task's document (`examples/<task>/task/<task>/base.yaml`, which the
agent never reads) draws every episode's start from its id: the object's
position and yaw jittered around the reference simulation's own start, and
its mass and friction scaled by 0.85 to 1.15. block_ramp's goal is the top platform with the start orientation;
the jack's is one of its stable orientations other than its start, with a
random yaw, near the centre; the hand's is the start turned 180° about the
vertical. Every task is scored on the settled scene: within 0.02 m and
0.1 rad of the goal pose. An object that falls off ends the episode.

Each episode also draws one level of object pose measurement noise: none,
low or high. This follows dairlib's `ObjectPoseNoise`, which adds Gaussian
noise to the object state the controller receives:
- **Position:** a standard deviation on each of x, y and z.
- **Orientation:** a small rotation, with a standard deviation on each of
  roll, pitch and yaw, composed onto the true orientation.
- **Timing:** the noise is drawn independently for each moment of simulated
  time, so two reads at the same moment agree.

The noise is on what the policy and C3 receive, never on the simulation:
- **Noisy:** every object pose a tool returns, the object entries of `q` and
  `lcs_state`, the state `lcs.make` linearizes about (so its contact
  resolution follows the measurement, as LCSFactory's does in dairlib), and
  `scene.signed_distance`, which measures to the object at its measured pose.
- **Exact:** velocities and the robot's state.
- **True state:** the tape, the feedback and the scoring use the true poses.

The levels are in each task document's `pose_noise`:

| Task | Low | High | Source |
|---|---|---|---|
| block_ramp | 2 mm, 2° | 5 mm, 4° | The branch's benchmark |
| jack | 1.3 mm, 2° | 3.3 mm, 4° | The branch's benchmark |
| Wuji | 1 mm, 2° | 2.5 mm, 4° | block_ramp's levels with position scaled to the 4 cm cube; the branch has no Wuji levels yet |

`TASK.md` tells the agent the levels but not which one an episode drew. The
feedback doesn't show it either; `training_log.md` does, in its
`pose_noise` column. Remove `pose_noise` from a task document to turn the
noise off.

## Feedback and logs

A Drake batch is written in RoboSimStudio's batch layout and capture format
(`asl/drake/capture.py`), so every feedback condition reads it. The
evaluator's `pose/<object>` metrics are a goal family of their own: the
feedback grades distance and angle to the goal pose at every step.
`training_log.md` lists, per iteration, the train and held-out success, per
episode the final and closest errors, when the goal was first reached, how
many C3 solves ran and how long the episode took in simulated and wall-clock
seconds (`sim_s`, `wall_s`; with each batch's median and longest), and the
agent's own diagnosis of what needed to change (`agent.diagnosis: true` asks
it for one).

## Solve time

By default a C3 solve takes simulated time, as dairlib's controller runs on
the robot (`execution.c3_latency: measured`): `c3.solve` measures how long
the linearization and the solve took (wall clock), runs the simulation on
for that long with the controller's previous target, and returns when the
plan is ready. The plan is timed from the state it was made from, offset by
the filtered solve time (`solve_time_filter_alpha`); with
`use_predicted_x0_c3` (block_ramp's defaults), `lcs.make` starts each plan
from where the previous plan puts the robot when the new one begins,
clamped by `nominal_ee_accel`, as `LLMC3Controller` does. On this machine a
solve takes about 20 ms on block_ramp and 60 ms on the jack and the hand,
more when episodes compete for the CPU, so results depend somewhat on the
machine and its load. `c3_latency: 0.05` makes every solve take a fixed
0.05 s (reproducible); `off` makes the simulation wait for every solve.

## Known differences from the reference
- No repositioning controller: moving the robot to a starting point without
  disturbing the object is the policy's job (`osc.track` waypoints, with
  `scene.signed_distance` to check them).
- One trifinger detail: waypoints are re-stamped every 0.1 s so the OSC,
  which drops references older than `max_plan_age`, keeps following a long
  waypoint path. C3 plans age as in the reference.
