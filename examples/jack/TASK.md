# Task: reorient the jack

Move the jack to this episode's goal pose with the robot's three fingertips,
so that it rests there.

`task.get_goal` gives the goal: one of the jack's stable resting
orientations other than the one it starts in, turned by a random angle about
the vertical, at a random x and y within 3 cm of the centre of the
workspace, resting on the ground (origin at z = 0.0407). An episode succeeds
when, after the scene has settled, the jack's position is within 0.02 m of
the goal position and its orientation within 0.1 rad of the goal
orientation, with angle error 2 acos(clamp(|<q, q_goal>|, 0, 1)) for
quaternions q = [w, x, y, z]. Each episode has 60 s of simulated time.

Every episode moves the jack's start by up to 1 cm in x and y and turns it
by up to 10° about z, and scales the jack's mass and friction by factors
between 0.85 and 1.15.

The jack's pose is measured with noise, as from a camera. Each episode has one
of three levels, and nothing tells the policy which: none; low, with a standard
deviation of 1.3 mm on each of x, y and z and 2° on each of roll, pitch and yaw;
or high, with 3.3 mm and 4°. The noise is Gaussian and drawn independently at each
moment of simulated time. Every pose a tool returns for the jack is a
measurement: in `sim.get_state` (`objects`, `q`, `lcs_state`), in
`sim.get_object_pose`, and in the replies of `sim.advance` and `osc.track`.
`lcs.make` also linearizes about the measured pose. `scene.signed_distance`
measures to the measured pose too. Velocities and the robot's own state are
exact, and the simulation and scoring use the true pose. No tool reports
contacts: the contact pairs exist only inside `lcs.make`, which resolves them
from the measured state to build the LCS.

## The robot

A TriFinger: three fingers, each ending in a fingertip sphere of radius
0.01 m (bodies `fingertip_1`, `fingertip_2`, `fingertip_3`). The tools
command the fingertips' centres; the operational-space controller (OSC)
turns that into the nine joint torques. Each fingertip starts at
`[0, 0.12, 0.08]`, `[0.104, -0.06, 0.08]` and `[-0.104, -0.06, 0.08]`.

- Each fingertip centre stays inside its own box: within 0.14 m of its start
  in x and in y, and 0.015 <= z <= 0.1214 (`scene.describe` lists the boxes).
- Keep the jack's origin within 0.08 m of the workspace centre (world
  x, y = 0, 0, measured in x-y) throughout.
- Leave at least 5 mm between each finger's links and the jack, apart from
  the fingertip spheres themselves.

## Models

Everything is in `models/`. Positions are world-frame metres.

- **Jack**, `models/jack.sdf`: three orthogonal capsules (radius 0.0167 m,
  length 0.0833 m) welded at their centres; bodies `capsule_1` (its origin
  is the jack's origin), `capsule_2`, `capsule_3`; 0.05 kg nominal. A stable
  resting orientation has three capsule ends on the ground.
- **Jack, planning model**, `models/jack_for_lcs.sdf`: the same capsules
  plus a sphere at each of the six capsule ends (the ground contacts), with
  0.1 kg mass, the model the planning tools (`lcs.make`) use.
- **Fingertips**, `models/fingertips.sdf` (on the robot) and
  `models/fingertips_lcs.sdf` (in the planning model, as three spheres that
  translate freely).
- **Ground**, `models/ground.urdf`: the plane z = 0, welded to the world.

Friction (Drake combines two surfaces' coefficients as 2 mu1 mu2 / (mu1 + mu2)):
fingertip 0.7, jack 0.3 at its nominal friction, ground 0.4; so fingertip on
jack 0.42 and jack on ground 0.343.

## State

Drake's order, as `sim.get_state` returns it:

- `q` = [finger_base_to_upper_joint_0, finger_upper_to_middle_joint_0,
  finger_middle_to_lower_joint_0, the same three for finger 120, then for
  finger 240, capsule_1_qw, capsule_1_qx, capsule_1_qy, capsule_1_qz,
  capsule_1_x, capsule_1_y, capsule_1_z]: the nine joints, then the jack's
  orientation quaternion [w, x, y, z] and its position (world).
- `v` = [the nine joint velocities, then the jack's angular velocity and
  linear velocity, both in the world frame].

The planning tools work in a reduced state, `lcs_state` = [tip1_x, tip1_y,
tip1_z, tip2_.., tip3_.., jack_qw .. jack_qz, jack_x, jack_y, jack_z, the
nine fingertip velocities, jack_wx .. jack_vz], with input [tip1_fx ..
tip3_fz], the force each fingertip applies to the jack.

## Contact pairs

The planning model's contacts come in four groups, always in this order:

1. `fingertip_1_jack`: fingertip 1 against each of the jack's three capsules;
2. `fingertip_2_jack`: fingertip 2 against each capsule;
3. `fingertip_3_jack`: fingertip 3 against each capsule;
4. `jack_ground`: the six capsule-end spheres against the ground.

The C3 options file sets how many of each group's closest pairs the model
keeps, `resolve_contacts_to_lists`, in group order, and their friction,
`mu_per_pair_type`. Define them as `resolve_contacts_to_lists: [[1, 1, 1, 3]]`
(each fingertip's closest capsule; the three capsule ends closest to the
ground) and `mu_per_pair_type: [0.42, 0.42, 0.42, 0.343]`.

## Parameter files

- `defaults/c3_options.yaml`: the C3 and LCSFactory options (horizon, costs,
  contacts, limits). Its `end_effector_workspace_limits`, when empty, are
  each fingertip's box above, widened by 2 cm in x and y and 1 cm in z.
- `defaults/osc.yaml`: the OSC's gains and weights.
- `defaults/c3_controller.yaml`: settings of the C3 controller around a
  solve (constraint switches).

A tool takes a parameter file as a path: `defaults/<file>` for these, or a
file of your own under `workflow/params/`. To change a parameter, copy the
file into `workflow/params/` and edit the copy. The controllers' code is in
`controllers_src/`, to read; it cannot be changed.
