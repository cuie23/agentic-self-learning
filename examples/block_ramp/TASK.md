# Task: cube up the ramp

Push the cube from the table onto the ramp's top platform. It must end there
at rest with the orientation it started with (its yaw unchanged; no rotation
is required).

An episode succeeds when, after the scene has settled, the cube's position is
within 0.02 m of its goal position and its orientation within 0.1 rad of its
goal orientation, with angle error 2 acos(clamp(|<q, q_goal>|, 0, 1)) for
quaternions q = [w, x, y, z]. `task.get_goal` gives this episode's goal pose:
centred on the top platform, `[0.53, -0.28, 0.1789]`, with the cube's start
orientation. Each episode has 60 s of simulated time.

Every episode moves the cube's start by up to 2 cm in x and y and turns it by
up to 15° about z, and scales the cube's mass and friction by factors
between 0.85 and 1.15.

The cube's pose is measured with noise, as from a camera. Each episode has one
of three levels, and nothing tells the policy which: none; low, with a standard
deviation of 2 mm on each of x, y and z and 2° on each of roll, pitch and yaw;
or high, with 5 mm and 4°. The noise is Gaussian and drawn independently at each
moment of simulated time. Every pose a tool returns for the cube is a
measurement: in `sim.get_state` (`objects`, `q`, `lcs_state`), in
`sim.get_object_pose`, and in the replies of `sim.advance` and `osc.track`.
`lcs.make` also linearizes about the measured pose. `scene.signed_distance`
measures to the measured pose too. Velocities and the robot's own state are
exact, and the simulation and scoring use the true pose. No tool reports
contacts: the contact pairs exist only inside `lcs.make`, which resolves them
from the measured state to build the LCS.

## The robot

A Franka arm ending in a sphere of radius 0.02 m (body `end_effector_tip`).
The tools command the sphere's centre (and the flange's orientation); the
operational-space controller (OSC) turns that into joint torques. The arm's
other links never need to touch anything.

The sphere's centre must stay within:

- 0.23 <= x <= 0.75, -0.5 <= y <= 0.5
- 0.28 <= sqrt(x^2 + y^2) <= 0.75
- 0.015 <= z <= 0.50

## Models

Everything is in `models/`. Positions are world-frame metres; mesh files are
in metres with no collision-local transform.

- **Cube**, `models/cube/cube.sdf`: an 8 cm cube (0.1 kg nominal) with every
  edge and corner filleted at 0.01 m radius. Collision geometry: the filleted
  convex mesh `cube.obj` plus eight corner spheres of radius 0.01 m at
  (+-0.03, +-0.03, +-0.03) in the cube frame. Resting flat on the table its
  origin is at z = 0.011.
- **Cube, planning model**, `models/cube/cube_controller.sdf`: the same
  geometry with 1.0 kg mass, the model the planning tools (`lcs.make`) use.
- **Table**: the plane z = -0.029.
- **Ramp**, `models/ramp/ramp.sdf`, welded to the world at position
  `[0.53, 0.33, -0.029]`, orientation `[0.7071068, 0, 0, -0.7071068]`
  (w, x, y, z: -90° about z). In its own frame x runs uphill, y across (the
  deck is 0.20 m wide, centred on y = 0) and z up, with the origin at the
  centre of its low leading edge on the table. The profile is three 25°
  inclines (run 0.12 m, rise 0.056 m), each followed by a 0.10 m landing. In
  the world it runs uphill along -y and spans x = [0.43, 0.63],
  y = [-0.33, 0.33]; the top platform covers y = [-0.33, -0.23] at
  z = 0.1389. Collision geometry: the deck as six exact convex pieces
  (`ramp_convex_0.obj` .. `ramp_convex_5.obj`, one per profile segment) and
  thin side rails (`ramp_rail_0.obj` .. `ramp_rail_11.obj`, 5 mm thick, just
  outside both deck edges, their tops 0.03 m above the deck).

Friction (Drake combines two surfaces' coefficients as 2 mu1 mu2 / (mu1 + mu2)):
cube on ramp 0.2, cube on table 0.2, sphere on cube 0.3, at the cube's
nominal friction.

## State

Drake's order, as `sim.get_state` returns it:

- `q` = [panda_joint1 .. panda_joint7, cube_qw, cube_qx, cube_qy, cube_qz,
  cube_x, cube_y, cube_z]: the arm's joints, then the cube's orientation
  quaternion [w, x, y, z] and its position (world).
- `v` = [the 7 joint velocities, cube_wx, cube_wy, cube_wz, cube_vx, cube_vy,
  cube_vz]: the cube's angular velocity then its linear velocity, both in the
  world frame.

The planning tools work in a reduced state, `lcs_state` = [ee_x, ee_y, ee_z,
cube_qw .. cube_qz, cube_x, cube_y, cube_z, ee_vx, ee_vy, ee_vz, cube_wx ..
cube_vz] (the sphere's centre, the cube's pose, then their velocities), with
input [ee_fx, ee_fy, ee_fz], the force on the sphere.

## Contact pairs

The planning model's contacts come in four groups, always in this order:

1. `ee_environment`: the sphere against the table and every ramp piece;
2. `ee_cube`: the sphere against the cube;
3. `cube_table`: the cube's eight corner spheres against the table;
4. `cube_ramp`: the eight corner spheres against every convex ramp piece
   (deck and rails), resolved to at most one contact per corner sphere, so a
   sphere on the seam between two pieces is not counted twice.

The C3 options file sets how many of each group's closest pairs the model
keeps, `resolve_contacts_to_lists`, in group order, and their friction,
`mu_per_pair_type`. Define them as
`resolve_contacts_to_lists: [[0, 1, 4, 4]]` (no sphere/environment contact,
one sphere/cube contact, the four closest corners on the table, four corners
on the ramp) and `mu_per_pair_type: [0.375, 0.25, 0.15, 0.15]`.

## Parameter files

- `defaults/c3_options.yaml`: the C3 and LCSFactory options (horizon, costs,
  contacts, limits).
- `defaults/osc.yaml`: the OSC's gains and weights.
- `defaults/c3_controller.yaml`: settings of the C3 controller around a
  solve (flange tilt, constraint switches).

A tool takes a parameter file as a path: `defaults/<file>` for these, or a
file of your own under `workflow/params/`. To change a parameter, copy the
file into `workflow/params/` and edit the copy. The controllers' code is in
`controllers_src/`, to read; it cannot be changed.
