---
name: contact-implicit-control
description: >-
  Move an object through contact with C3, a contact-implicit MPC: LCSFactory
  linearizes the contact dynamics about the current state, C3 plans the
  robot's motion and contact forces toward an object target over a short
  horizon, and the OSC tracks that plan; repeated as a receding-horizon loop
  in one node until the target is reached or progress stops.
gap:
  allowed_tools: [sim.get_state, sim.advance, lcs.make, c3.solve, osc.track]
  exit_conditions:
    reached: the objects are within the node's tolerance of the target
    stalled: the objects stopped making progress toward the target
    timeout: the node's time budget ran out
    solver_failed: C3 returned non-finite plans repeatedly
---

# Contact-implicit control with LCSFactory, C3 and the OSC

C3 (consensus complementarity control) plans *through* contact: it decides
where and how hard the robot pushes, and how the object will move in
response, without a contact schedule given in advance. Three tools make one
control step; a script node repeats them.

## The pipeline

1. **`lcs.make(params)`: linearize.** LCSFactory takes the *planning model*
   (the robot reduced to what touches the object, plus the object's planning
   model and the fixed environment) at the current state and builds a linear
   complementarity system (LCS) over the horizon:
   `x[k+1] = A x[k] + B u[k] + D λ[k] + d`, with
   `0 <= λ[k] ⊥ E x[k] + F λ[k] + H u[k] + c >= 0` (a contact force is
   nonzero only when its gap closes). Each contact group is first resolved
   to its closest candidate pairs, as many per group as
   `resolve_contacts_to_lists` says, at the measured state (the pairs are
   internal to the LCS and not reported). Contacts outside these pairs do not
   exist for the plan.
2. **`c3.solve(lcs_id, params, target)`: plan.** C3 minimizes the
   deviation from the target over `N` knots, `dt` apart, subject to the LCS,
   by alternating a QP over the whole horizon with a projection of each knot
   onto the complementarity constraints (C3+, ADMM). The target is the
   objects' poses plus a target for the robot (`end_effector`, `fingertips`
   or `joints`, task-dependent). The result is a `plan_id`, the planned
   robot coordinates per knot (`actor_plan`), the predicted object pose at
   the end of the horizon, and the peak planned force per contact group.
   The solve takes time, as on the robot: the simulation runs on while C3
   solves (the robot tracking the previous plan), and `c3.solve` returns
   when the plan is ready, at time `t`, `latency_s` after the state the LCS
   was made from. The plan is timed accordingly; with
   `use_predicted_x0_c3`, `lcs.make` starts it from where the previous plan
   puts the robot when the new one begins (`predicted_x0`).
3. **`osc.track(plan_id, duration)`: execute.** The OSC tracks the plan's
   robot positions (and its planned forces or torques as feedforward) at
   1 kHz, in simulation time, for `duration` seconds.
4. **Repeat** from 1 with the new state. Re-linearizing each time keeps the
   contact geometry current; tracking only the first part of each plan is
   what makes it receding-horizon.

`scripts/c3_track.py` is such a node: it gives C3 one target and runs the
loop until the objects reach it, progress stops, C3 fails, or the node's
time runs out, and returns which. Copy it into `workflow/scripts/` and adapt
its stopping logic to the stage it runs in.

Since a solve already takes simulated time, replan as soon as each plan is
ready (`osc.track` with a `duration` of 0 hands the plan over); a longer
`duration` executes more of each plan open-loop. Slow solves mean coarse
replanning: a solve's time is part of how the controller behaves.

## What the parameters do

The C3 options file (`params` of both `lcs.make` and `c3.solve`) holds:

- **Horizon**: `N` (knots) and `planning_dt_pose` / `planning_dt_position`
  (seconds per knot) for the two phases (`phase` of `lcs.make`: `pose`
  tracks position and orientation, `position` mainly position, with the
  `_position` cost set).
- **Costs**: `w_Q * q_vector` on the state error (one weight per planning
  state entry; `lcs.make` lists their names), `w_R * r_vector` on the
  input, `gamma` a per-knot discount. With
  `use_quaternion_dependent_cost`, the orientation error is costed by angle
  (`q_quaternion_dependent_weight`). `ee_acceleration_cost` penalizes
  changes of the robot's velocities.
- **ADMM**: `w_G` with the `g_*` lists and `w_U` with the `u_*` lists weight
  the consensus between the QP and the projection per variable kind
  (state, input, contact force, slack); `admm_iter`, `rho_scale`,
  `qp_projection_alpha`.
- **Contacts**: `resolve_contacts_to_lists`, `mu_per_pair_type`,
  `num_friction_directions`, `contact_model`.
- **Limits** (as linear constraints in C3): `workspace_limits` (rows
  `[a_x, a_y, a_z, lower, upper]` on the robot's points and the objects'
  positions, widened by `workspace_margins`), `end_effector_workspace_limits`
  (per end effector), `u_horizontal_limits` / `u_vertical_limits` (input
  bounds), `ee_velocity_limits`. The controller file
  (`c3.solve`'s `controller`) switches the position, velocity and joint-limit
  constraints on and off.

Any further limit goes in `c3.solve`'s `constraints`: a list of
`{"name", "variable": "state"|"input"|"force"|"stage", "coeffs": {name:
coefficient}, "lower", "upper"}`, each applied at every knot. A joint limit
is `{"variable": "state", "coeffs": {"r_index_finger_pip": 1}, "lower": 0,
"upper": 1.2}`; a wall is a row of the object's or robot's position
coordinates. `stage` rows (C3+ only) couple one knot's state, force, input
and slack with the next knot's state; give them as a full `A` row.

The OSC file sets the tracking gains. The defaults are the reference's
tuned values; change one thing at a time and watch its effect in the
feedback.

When the workspace has `./try.sh`, run the subgraph that holds this loop on
its own, with the parameters you are tuning, before the training batch.
Have the loop's script print what you want to watch (per solve, for
example, the object's error and the predicted error at the horizon).

## Limitations of C3

These follow from how C3 works; plan the stages around them.

- **Short horizon.** C3 sees only `N * dt` seconds ahead (a fraction of a
  second). It starts a motion only if the benefit shows within that window.
  If useful contact, or the payoff of a maneuver, lies beyond it, repeated
  solves keep preferring inaction or an easier, unproductive motion.
  Give it targets whose first required motion is visible and rewarding
  within the horizon; a distant target does not make it discover a detour.
- **Local linearization.** The LCS is a linearization at the current state.
  During a large motion the closest feature, the contact normal, the lever
  arm and the support can all change; the plan does not know. Replanning
  refreshes the geometry but does not guarantee that C3 finds a useful new
  contact or escapes a new local stall.
- **Nearest-feature contact.** C3 contacts the closest feature among the
  configured pairs. Placing the robot near one face and expecting C3 to go
  around it to another does not work; place the robot so that the feature
  it should push is the nearest one, robustly to small errors.
- **Only modeled contacts exist.** Pairs outside the resolved groups, and
  links the planning model leaves out, are invisible to the plan but real in
  the simulation. Too many candidate pairs can make the QPs infeasible.
- **Unilateral contact and friction.** C3 cannot pull, and tangential force
  is limited by friction. A push that needs either is not available.
- **Stable intermediate targets.** Use targets where the object rests
  without the robot holding it (supported, under gravity, not precarious);
  C3 has no notion of the object falling after it lets go. Stages may pass
  through unstable transients, but should end at rest.
- **The robot's start matters.** Where the robot begins a C3 stage decides
  which contacts C3 can acquire and how much leverage they have. Moving the
  robot to a good starting point (without disturbing the object) is not part
  of C3; it is a separate motion.
- **Model mismatch.** The planning model's mass and inertia can differ from
  the simulated object's on purpose (better conditioned QPs). Large
  mismatches, or tiny inertias, make the plan's forces wrong or the solves
  infeasible.
- **A feasible solve is not progress.** A finite plan with a good predicted
  pose says nothing about what the closed loop does. Judge a stage by the
  objects' measured motion; zero planned contact force on the pairs you
  meant to use means C3 chose not to push.
