#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage, from the dairlib checkout the server was built from, what the agent reads.

- ``build/source/<task>/``: the controllers' source (read-only in the agent's
  workspace): the server's own code, c3 as built (with dairlib's patches
  applied), and the dairlib code each task's simulation, OSC and C3
  controller come from. Nothing is built from this copy.
- ``build/tasks/<task>/models/`` and ``defaults/``: the task's models and
  reference parameter files, as the checkout has them, plus this
  repository's ``examples/<task>/c3_controller.yaml``. The examples point
  here, so a change on the branch reaches the agent with the next build.

    stage_source.py DAIRLIB_DIR C3_DIR BUILD_DIR DAIRLIB_COMMIT C3_COMMIT
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent / "examples"

# (destination under build/tasks/<task>/, source in dairlib or a glob of sources)
TASK_FILES = {
    "block_ramp": [
        ("models/cube/", "examples/sampling_c3/block_ramp/urdf/cube/cube.sdf"),
        ("models/cube/", "examples/sampling_c3/block_ramp/urdf/cube/cube.obj"),
        ("models/cube/", "examples/sampling_c3/block_ramp/urdf/cube/cube_controller.sdf"),
        ("models/ramp/", "examples/sampling_c3/block_ramp/urdf/ramp*.obj"),
        ("models/ramp/", "examples/sampling_c3/block_ramp/urdf/ramp.sdf"),
        ("defaults/c3_options.yaml", "examples/sampling_c3/block_ramp/parameters/sampling_c3plus_options.yaml"),
        ("defaults/osc.yaml", "examples/sampling_c3/block_ramp/parameters/osc_params.yaml"),
    ],
    "jack": [
        ("models/", "examples/trifinger_LLM/urdf/jack.sdf"),
        ("models/", "examples/trifinger_LLM/urdf/jack_for_lcs.sdf"),
        ("models/", "examples/trifinger_LLM/urdf/fingertips.sdf"),
        ("models/", "examples/trifinger_LLM/urdf/fingertips_lcs.sdf"),
        ("models/", "examples/trifinger_LLM/urdf/ground.urdf"),
        ("defaults/c3_options.yaml", "examples/trifinger_LLM/jack/parameters/sampling_c3plus_options.yaml"),
        ("defaults/osc.yaml", "examples/trifinger_LLM/jack/parameters/osc_params.yaml"),
    ],
    "wuji": [
        ("models/hand/urdf/", "examples/wuji/urdf/wuji/urdf/right.urdf"),
        ("models/hand/", "examples/wuji/urdf/wuji/LICENSE"),
        ("models/hand/meshes/right/", "examples/wuji/urdf/wuji/meshes/right/*.obj"),
        ("models/cube/", "examples/wuji/urdf/cube/cube.sdf"),
        ("models/cube/", "examples/wuji/urdf/cube/cube_filleted_convex.obj"),
        ("models/cube/", "examples/wuji/urdf/cube/cube_v2_filleted.obj"),
        ("models/cube/", "examples/wuji/urdf/cube/cube_v2_filleted.mtl"),
        ("models/calibration/", "examples/wuji/calibration/right_palm_tiles.txt"),
        ("models/calibration/right_palm_tiles/", "examples/wuji/calibration/right_palm_tiles/*"),
        ("defaults/c3_options.yaml", "examples/wuji/parameters/sampling_c3plus_options.yaml"),
        ("defaults/osc.yaml", "examples/wuji/parameters/osc_params.yaml"),
    ],
}

COMMON_C3 = [
    "core/c3.h", "core/c3.cc", "core/c3_plus.h", "core/c3_plus.cc", "core/c3_qp.h", "core/c3_qp.cc",
    "core/c3_options.h", "core/lcs.h", "core/lcs.cc",
    "multibody/lcs_factory.h", "multibody/lcs_factory.cc", "multibody/lcs_factory_options.h",
    "multibody/geom_geom_collider.h", "multibody/geom_geom_collider.cc", "multibody/README.md",
]
COMMON_DAIRLIB = [
    "systems/controllers/LLM_c3_controller.h", "systems/controllers/LLM_c3_controller.cc",
    "systems/controllers/contact_pair_selection.h",
    "common/update_context.h", "common/update_context.cc",
    "common/quaternion_error_hessian.h", "common/quaternion_error_hessian.cc",
    "examples/sampling_c3/parameter_headers/sampling_c3_options.h",
    "systems/controllers/osc/operational_space_control.h",
    "systems/controllers/osc/operational_space_control.cc",
    "systems/controllers/osc/osc_gains.h",
]
TASK_DAIRLIB = {
    "block_ramp": [
        "examples/sampling_c3/franka_sim.cc", "examples/sampling_c3/franka_osc_controller.cc",
        "examples/sampling_c3/franka_LLM_c3_controller.cc",
        "examples/sampling_c3/sampling_c3_utils.h", "examples/sampling_c3/sampling_c3_utils.cc",
        "examples/sampling_c3/parameter_headers/osc_params.h",
        "systems/franka_kinematics.h", "systems/franka_kinematics.cc",
        "systems/controllers/end_effector_tilt.h",
        "systems/controllers/osc/end_effector_position.h", "systems/controllers/osc/end_effector_position.cc",
        "systems/controllers/osc/end_effector_orientation.h",
        "systems/controllers/osc/end_effector_orientation.cc",
        "systems/controllers/osc/end_effector_force.h", "systems/controllers/osc/end_effector_force.cc",
    ],
    "jack": [
        "examples/trifinger_LLM/trifinger_sim.cc", "examples/trifinger_LLM/trifinger_osc_controller.cc",
        "examples/trifinger_LLM/trifinger_LLM_c3_controller.cc",
        "examples/trifinger_LLM/trifinger_utils.h", "examples/trifinger_LLM/trifinger_utils.cc",
    ],
    "wuji": [
        "examples/wuji/wuji_sim.cc", "examples/wuji/wuji_osc_controller.cc",
        "examples/wuji/wuji_LLM_c3_controller.cc",
        "examples/wuji/wuji_utils.h", "examples/wuji/wuji_utils.cc",
        "examples/wuji/wuji_reduced_model.h", "examples/wuji/wuji_reduced_model.cc",
        "examples/wuji/wuji_fingertip_model.h", "examples/wuji/wuji_fingertip_model.cc",
    ],
}

README = """# Controller source (read-only)

What the tools run, for reading. Nothing is built from this copy, and the
running controllers change only through the parameter files a policy passes.

- `server/`: the controller server behind the tools (this repository's
  `controllers/src/`): the simulation, the OSC stepped in lockstep with it,
  `lcs.make` and `c3.solve` (`c3_pipeline.cc`, ported from dairlib's
  `LLMC3Controller`).
- `c3/`: c3 (DAIRLab/c3 @ {c3}) with dairlib's patches applied: C3, C3+,
  the LCS, LCSFactory.
- `dairlib/`: dairlib (DAIRLab/dairlib @ {dairlib}, branch eric/LLM_C3): the
  reference controller, the options structs the parameter files load into,
  and this task's simulation, OSC and C3 controller programs.
"""


def main(dairlib: Path, c3: Path, build: Path, dairlib_commit: str, c3_commit: str) -> None:
    for task, files in TASK_DAIRLIB.items():
        dest = build / "source" / task
        shutil.rmtree(dest, ignore_errors=True)
        for rel in COMMON_C3:
            _copy(c3 / rel, dest / "c3" / rel)
        for rel in COMMON_DAIRLIB + files:
            _copy(dairlib / rel, dest / "dairlib" / rel)
        for src in sorted((HERE / "src").glob("*")):
            _copy(src, dest / "server" / src.name)
        (dest / "README.md").write_text(README.format(c3=c3_commit[:9], dairlib=dairlib_commit[:9]))
    for task, files in TASK_FILES.items():
        dest = build / "tasks" / task
        shutil.rmtree(dest, ignore_errors=True)
        for target, pattern in files:
            sources = sorted(dairlib.glob(pattern)) if "*" in pattern else [dairlib / pattern]
            if not sources:
                raise FileNotFoundError(f"nothing in the dairlib checkout matches {pattern}")
            for src in sources:
                _copy(src, dest / target / src.name if target.endswith("/") else dest / target)
        _copy(EXAMPLES / task / "c3_controller.yaml", dest / "defaults" / "c3_controller.yaml")
        (dest / "COMMIT").write_text(dairlib_commit + "\n")


def _copy(src: Path, dest: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"missing controller source {src}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    dest.chmod(0o444)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5])
