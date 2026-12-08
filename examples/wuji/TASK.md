# Task: turn the cube on the palm

The cube rests on the palm of a robot hand. Turn it by 180° about the
vertical (world z) and leave it resting on the palm where it started.

`task.get_goal` gives the goal pose: the cube's starting orientation turned
by 180° about world z, centred where the cube starts. An episode succeeds when, after the scene has
settled, the cube's position is within 0.02 m of the goal position and its
orientation within 0.1 rad of the goal orientation, with angle error
2 acos(clamp(|<q, q_goal>|, 0, 1)) for quaternions q = [w, x, y, z]. Each
episode has 60 s of simulated time.

If the cube falls off the hand (below z = -0.05), the episode ends there.

Every episode moves the cube's start by up to 2 mm in x and y and turns it
by up to 5° about z, and scales the cube's mass and friction by factors
between 0.85 and 1.15.

The cube's pose is measured with noise, as from a camera. Each episode has one
of three levels, and nothing tells the policy which: none; low, with a standard
deviation of 1 mm on each of x, y and z and 2° on each of roll, pitch and yaw;
or high, with 2.5 mm and 4°. The noise is Gaussian and drawn independently at each
moment of simulated time. Every pose a tool returns for the cube is a
measurement: in `sim.get_state` (`objects`, `q`, `lcs_state`), in
`sim.get_object_pose`, and in the replies of `sim.advance` and `osc.track`.
`lcs.make` also linearizes about the measured pose. `scene.signed_distance`
measures to the measured pose too. Velocities and the robot's own state are
exact, and the simulation and scoring use the true pose. No tool reports
contacts: the contact pairs exist only inside `lcs.make`, which resolves them
from the measured state to build the LCS.

## The hand

A right Wuji hand, welded to the world, palm up. It has twenty joints, four
per finger, in this order: thumb (`r_thumb_cmc_flex`, `r_thumb_cmc_abd`,
`r_thumb_mcp`, `r_thumb_ip`), then index, middle and ring
(`..._mcp_flex`, `..._mcp_abd`, `..._pip`, `..._dip`), then pinky. The tools
command joint angles: a joint-space operational-space controller (a QP
whose joint tasks track the commanded angles through the hand's dynamics;
with a C3 plan, plus the plan's torques as feedforward) turns them into
joint torques, each limited to its effort limit. `scene.describe` gives the
joint limits, the effort limits and the starting posture.

At the start the hand holds the cube in a shelf grasp: the cube lies half on
the palm and half on the level first links of the middle and ring fingers,
centred on their knuckles, with the thumb against its -y face.

## Models

Everything is in `models/`. Positions are world-frame metres.

- **Hand**, `models/hand/urdf/right.urdf` with its collision meshes in
  `models/hand/meshes/right/`. The simulation collides these meshes.
- **Cube**, `models/cube/cube.sdf`: a 4 cm cube with 5 mm rounded edges
  and corners (the convex mesh `cube_filleted_convex.obj`), 0.0219 kg
  nominal. The same model plans and simulates.
- **Planning contact geometry**: the planning model collides the fingers'
  URDF link meshes with the cube's mesh, and represents the palm as flat
  tiles, `models/calibration/right_palm_tiles/` (listed in
  `right_palm_tiles.txt`), against the cube's mesh.

Friction: 0.4 on every hand and cube surface in the simulation, at the
cube's nominal friction. The palm and the cube touch through hydroelastic
contact (the cube is slightly compliant), so the resting cube sits a few
millimetres into the palm.

## State

Drake's order, as `sim.get_state` returns it:

- `q` = [the twenty joints, in the order above, cube_qw, cube_qx, cube_qy,
  cube_qz, cube_x, cube_y, cube_z]: the cube's orientation quaternion
  [w, x, y, z] and its position (world).
- `v` = [the twenty joint velocities, cube_wx, cube_wy, cube_wz, cube_vx,
  cube_vy, cube_vz]: the cube's angular velocity then its linear velocity,
  both in the world frame.

The planning tools plan in joint space: `lcs_state` is [q, v] in the order
above, and the input is the twenty joint torques.

## Contact pairs

The planning model's contacts come in six groups, always in this order:

1. `thumb_cube`: the thumb's four link meshes against the cube;
2. `index_cube`, 3. `middle_cube`, 4. `ring_cube`, 5. `pinky_cube`: each
   finger's four link meshes against the cube;
6. `palm_cube`: the cube's mesh against each palm tile.

Each finger group is resolved to its closest pairs on distinct links; for
index to pinky, the two links nearest the palm (`proximal` and
`proximal_abd`) count as one link, so those fingers choose among three. The
palm group is resolved to its closest pairs. The C3 options file sets how
many pairs each group keeps, `resolve_contacts_to_lists`, in group order,
and their friction, `mu_per_pair_type`. Define them as
`resolve_contacts_to_lists: [[1, 2, 2, 2, 2, 4]]` (one thumb contact, two
per other finger, four on the palm) and
`mu_per_pair_type: [0.4, 0.4, 0.4, 0.4, 0.4, 0.4]`.

Links the planning model does not include can still touch the cube in the
simulation.

## Parameter files

- `defaults/c3_options.yaml`: the C3 and LCSFactory options (horizon, costs,
  contacts, limits).
- `defaults/osc.yaml`: the joint-space controller's gains
  (`JointSpaceKp`, `JointSpaceKd`, the task weights and the rest; the
  `joint_pd_*` entries belong to a joint PD mode the tools do not use).
- `defaults/c3_controller.yaml`: settings of the C3 controller around a
  solve (constraint switches; the joints' position limits are off in C3 by
  default; `cube_max_dx` keeps the cube within 2 cm of the palm's
  centreline in the plan).

A tool takes a parameter file as a path: `defaults/<file>` for these, or a
file of your own under `workflow/params/`. To change a parameter, copy the
file into `workflow/params/` and edit the copy. The controllers' code is in
`controllers_src/`, to read; it cannot be changed.
