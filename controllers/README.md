# The controller server

`asl_c3_server` runs one Drake task with its controllers: the simulation, the
task's operational-space controller (OSC), LCSFactory and C3. The Drake
backend (`asl/drake/`) starts one server per episode and talks to it over
JSON lines on stdin/stdout; every GaP tool of a Drake task is one call.

The code is dairlib's and c3's, from the head of dairlib's `eric/LLM_C3`
branch (`DAIRLIB_BRANCH`): the server is built against that branch, so a
change pushed there reaches the next run. c3 (with dairlib's patches),
Drake and Bazel are what that commit's `MODULE.bazel` and this directory's
`.bazelversion` (8.4.0) pin. `build/server.json` records the commit each
build used, and every run's ledger records it too.

| Task | Simulation | OSC | Planning model and contact groups |
|---|---|---|---|
| `block_ramp` | `examples/sampling_c3/franka_sim.cc`'s plant | `franka_osc_controller.cc`'s diagram, without LCM | `franka_LLM_c3_controller.cc`: EE sphere, `cube_controller.sdf`, the ramp |
| `jack` | `examples/trifinger_LLM/trifinger_sim.cc`'s plant | `trifinger_llm::Control` | `trifinger_llm::ReducedModel` |
| `wuji` | `examples/wuji/wuji_sim.cc`'s plant, configured as `wuji_LLM_sim.pmd` | `wuji::WujiControl` (joint OSC QP, torque feedforward) | `WujiC3Controller`'s (joint space, URDF link meshes, palm tiles, filleted cube mesh) |

`lcs.make` and `c3.solve` are the C3-mode path of dairlib's
`LLMC3Controller::ComputePlan`, split in two (`src/c3_pipeline.cc`; the
contact resolution, cost matrices, quaternion-norm rollout, constraints and
execution trajectory are the reference's). Left out is everything around a
single solve: the reposition/C3 mode switching, the LLM sample handling,
progress tracking. A policy composes those itself.

## Lockstep

The reference runs the simulation, the OSC and C3 as separate processes over
LCM in real time. Here the simulation advances only inside `osc.track` and
`sim.advance`: at every simulation step (or every controller period) the OSC
reads the measured state and its command is held for the step, as
`LcmDrivenLoop` would run it on each state message. A C3 solve takes
simulated time (`--c3-latency measured`, the default): its measured
wall-clock time (with the linearization's), during which the simulation runs
on with the previous target, as on the robot. Plans are timed and started as
`LLMC3Controller` does (filtered solve time, predicted start state). With
`--c3-latency off` a solve takes no simulated time, and with a number of
seconds a fixed time, so the same policy gives the same episode on any
machine.

## Build

```bash
controllers/build.sh                       # fetch the branch head into controllers/.dairlib and build there
controllers/build.sh --check               # has the branch moved since the last build?
DAIRLIB_DIR=/path/to/dairlib controllers/build.sh   # build in your own checkout, as it is (local changes too)
```

The server is built inside the dairlib checkout's Bazel workspace (injected
with `--inject_repository`). The first build compiles Drake; later ones are
incremental. The build writes `build/server.json` (the binary, the checkout
it runs from, the commit, the binary's SHA-256) and stages from the checkout
the source the agent may read (`build/source/<task>/`) and each task's models
and default parameter files (`build/tasks/<task>/`), which the examples
point at. The checkout needs dairlib's own build prerequisites (its README).

Before each run, `asl-run` checks the branch head and rebuilds when it has
moved (`execution.controllers_update: auto`, the default; `check` only
reports; `off`). A server built from your own checkout is never rebuilt.
The server never changes during a run, and every batch checks the binary
against `server.json` before it starts.

What follows the branch automatically: the controllers' code, the reference
parameter files the agent starts from, the models, each robot's initial
pose and the objects' start, mass and friction (episodes are drawn around
the reference's own values). What does not: the task briefs
(`examples/<task>/TASK.md`, whose numbers describe the models and the
contact groups), each task's goal, and the flags the reference's procman
files pass (mirrored in `src/*_task.cc`); update those by hand when they
change.

## Protocol

```
{"id": 7, "method": "c3.solve", "args": {...}}  ->  {"id": 7, "ok": true, "result": {...}}
                                                    {"id": 7, "ok": false, "error": "..."}
```

Methods: `describe`, `reset`, `sim.get_state`, `sim.advance`,
`scene.signed_distance`, `osc.track`, `lcs.make`, `c3.solve`, `tape.dump`,
`validate`, `ping`, `shutdown`. Everything else the process prints goes to
stderr. `asl_c3_server --task T --validate KIND PATH` loads a parameter file
(`c3`, `osc` or `c3_controller`) with the controllers' own YAML structs and,
for `c3`, makes a trial solve; the policy check (`asl.check`) runs exactly
this.

`reset` takes an optional `pose_noise` argument,
`{position_std, orientation_std_deg, seed}`. It turns on dairlib's
`ObjectPoseNoise` arithmetic for the measurement:
- The replies of `reset`, `sim.get_state`, `sim.advance` and `osc.track`
  carry the object poses with noise.
- `lcs.make` linearizes about the noisy pose, and `scene.signed_distance`
  measures to it.
- The simulation and the tape stay exact. `sim.get_state` with
  `true_state: true` returns the true poses, which the batch runner uses for
  scoring.

## What a policy can change

Only parameter files. The server takes them as absolute paths, which the
connector resolves inside the policy (`params/...`) or the task's
`defaults/`; the agent's file tools may read but not write the controllers'
source, this directory, the dairlib checkout and Bazel's output base; the
policy check refuses scripts that import the controllers (`pydrake`, `pyc3`,
`pydairlib`, `asl`, ...); and the runner checks the server's hash before
every batch. As for the rest of this repository, these are rules, not a
sandbox: see `docs/guide/agents.md`.
