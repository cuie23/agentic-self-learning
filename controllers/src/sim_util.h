// SPDX-License-Identifier: Apache-2.0
// The simulation every task shares: a discrete MultibodyPlant + SceneGraph
// stepped by hand, with the robot's actuation held for each step.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "drake/geometry/meshcat.h"
#include "drake/geometry/meshcat_visualizer.h"
#include "drake/geometry/scene_graph.h"
#include "drake/geometry/scene_graph_inspector.h"
#include "drake/multibody/plant/multibody_plant.h"
#include "drake/solvers/solver_options.h"
#include "drake/systems/analysis/simulator.h"
#include "drake/systems/framework/diagram.h"
#include "drake/systems/framework/diagram_builder.h"

#include "src/json_util.h"

namespace asl {

struct SimCore {
  SimCore(double dt = 0.001);
  drake::systems::DiagramBuilder<double> builder;
  drake::multibody::MultibodyPlant<double>* plant = nullptr;
  drake::geometry::SceneGraph<double>* scene_graph = nullptr;
  std::unique_ptr<drake::systems::Diagram<double>> diagram;
  std::unique_ptr<drake::systems::Simulator<double>> simulator;
  drake::systems::Context<double>* plant_context = nullptr;
  drake::systems::FixedInputPortValue* actuation = nullptr;
  /// When set before Finish, the scene is drawn to this Meshcat as the simulation steps.
  std::shared_ptr<drake::geometry::Meshcat> meshcat;
  drake::geometry::MeshcatVisualizer<double>* visualizer = nullptr;

  /// Finalizes the plant and builds the diagram; `actor` is the actuated instance.
  void Finish(drake::multibody::ModelInstanceIndex actor);
  double time() const { return simulator->get_context().get_time(); }
  void Step(const Eigen::VectorXd& u, double dt);
  /// Replaces the Coulomb friction (static = dynamic = mu) of a body's collision geometries.
  void SetFriction(const drake::multibody::Body<double>& body, double mu);
  /// Multiplies the Coulomb friction of a body's collision geometries by `scale`.
  void ScaleFriction(const drake::multibody::Body<double>& body, double scale);
  /// Signed distance from a point to each named body's collision geometry (minimum per body).
  /// With `poses`, the named model instances are first placed at those positions (on a copy of
  /// the scene; the simulation is untouched), e.g. objects at their measured poses.
  using InstancePoses = std::vector<std::pair<drake::multibody::ModelInstanceIndex, Eigen::VectorXd>>;
  json DistancesToPoint(const Eigen::Vector3d& p, const std::vector<std::string>& bodies,
                        const InstancePoses& poses = {}) const;
  /// Current contacts: bodies, force on body B (world), point, penetration depth.
  json ContactPairs() const;
  /// Every body: index, name, model instance, whether it is floating.
  json BodyTable() const;
  /// World pose of every body, [x, y, z, qx, qy, qz, qw] each, concatenated.
  Eigen::VectorXd BodyPosesXyzw() const;
  /// World spatial velocity of every body, [vx, vy, vz, wx, wy, wz] each.
  Eigen::VectorXd BodyVelocities() const;
};

const drake::geometry::SceneGraphInspector<double>& SceneInspector(
    const drake::multibody::MultibodyPlant<double>& plant,
    const drake::systems::Context<double>& plant_context);

/// c3::SolverOptionsFromYaml with the reference's time_limit fix (OSQP 1.x
/// rejects time_limit <= 0, which older files use to mean "no limit").
drake::solvers::SolverOptions LoadC3QpOptions(const std::string& resource);

}  // namespace asl
