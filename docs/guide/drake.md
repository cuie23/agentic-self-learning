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
| `sim.get_state`, `sim.get_object_pose`, `sim.get_contacts` | Read the simulation |
| `sim.advance` | Run on with the current OSC target |
| `task.get_goal` | This episode's goal pose and the tolerance |
| `scene.describe`, `scene.signed_distance` | Names, contact groups, limits; distances (on the hand, for a whole joint posture) |
| `lcs.make` | LCSFactory at the current state |
| `c3.solve` | C3 toward a target on an LCS; extra linear constraints (`constraints`) |
| `osc.track` | Track a C3 plan, or waypoints the policy writes, for a duration |

The agent may edit only `workflow/`, its parameter files included
(`workflow/params/`); see `controllers/README.md` for how the controllers
stay fixed.

## Episodes

Each task's document (`examples/<task>/task/<task>/base.yaml`, which the
agent never reads) draws every episode's start from its id: the object's
position and yaw jittered around the reference simulation's own start, and
its mass and friction scaled by 0.85 to 1.15. block_ramp's goal is the top platform with the start orientation;
the jack's is one of its stable orientations other than its start, with a
random yaw, near the centre; the hand's is the start turned 180° about the
vertical. Every task is scored on the settled scene: within 0.02 m and
0.1 rad of the goal pose. An object that falls off ends the episode.

## Feedback and logs

A Drake batch is written in RoboSimStudio's batch layout and capture format
(`asl/drake/capture.py`), so every feedback condition reads it. The
evaluator's `pose/<object>` metrics are a goal family of their own: the
feedback grades distance and angle to the goal pose at every step.
`training_log.md` lists, per iteration, the train and held-out success, per
episode the final and closest errors, when the goal was first reached and
how many C3 solves ran, and the agent's own diagnosis of what needed to
change (`agent.diagnosis: true` asks it for one).

## Known differences from the reference

- Lockstep: a C3 solve takes no simulated time (the reference's plans arrive
  after the solve's wall-clock time).
- No repositioning controller: moving the robot to a starting point without
  disturbing the object is the policy's job (`osc.track` waypoints, with
  `scene.signed_distance` to check them).
- One trifinger detail: waypoints are re-stamped every 0.1 s so the OSC,
  which drops references older than `max_plan_age`, keeps following a long
  waypoint path. C3 plans age as in the reference.
