// SPDX-License-Identifier: Apache-2.0
//
// The C3-mode path of dairlib's LLMC3Controller::ComputePlan
// (dairlib/systems/controllers/LLM_c3_controller.cc, branch eric/LLM_C3,
// commit 083f1ea), split into the two steps the GaP tools expose:
//
//   MakeLcs  -- resolve each contact group to its closest pairs and linearize
//               the planning plant with c3's LCSFactory (tool: lcs.make);
//   SolveC3  -- build the cost matrices and constraints, solve C3/C3+ and
//               turn the solution into the execution trajectory the OSC
//               tracks (tool: c3.solve).
//
// The arithmetic is the reference's. What is left out is everything around a
// single solve: the reposition/C3 mode switching, the LLM sample handling,
// the progress tracking, and the predicted-x0 bookkeeping (in lockstep the
// solve takes no simulated time, so the prediction is the measurement).
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "examples/sampling_c3/parameter_headers/sampling_c3_options.h"
#include "c3/core/lcs.h"
#include "c3/multibody/lcs_factory_options.h"
#include "dairlib/lcmt_saved_traj.hpp"
#include "drake/common/sorted_pair.h"
#include "drake/geometry/geometry_ids.h"
#include "drake/multibody/plant/multibody_plant.h"
#include "drake/solvers/solver_options.h"
#include "drake/systems/framework/diagram.h"

#include "src/json_util.h"

namespace asl {

using drake::SortedPair;
using drake::geometry::GeometryId;

/// Which coordinates of the planning state belong to the actor (the robot).
struct ActorSpec {
  int n_ee = 3;  ///< Actor coordinates: 3 per spherical end effector, or joints.
  int num_end_effectors = 1;
  bool joint_space = false;
  int num_objects = 1;
  std::vector<std::string> base_names;  ///< The objects' body names.
  std::vector<int> one_contact_per_object_geometry_groups;
  std::vector<int> one_contact_per_body_pair_groups;
  /// For those groups: count a body as another when choosing one contact per body pair
  /// (LLMC3Controller::set_contact_resolution_body_alias).
  std::map<drake::multibody::BodyIndex, drake::multibody::BodyIndex> contact_resolution_body_alias;
  bool remove_actor_gravity_from_force_target = false;
  int acceleration_cost_num_v = -1;  ///< -1: the whole velocity block.
  bool measurement_clock = false;
};

/// The plant C3 plans with, and its candidate contact pairs, grouped.
struct LcsModel {
  std::unique_ptr<drake::systems::Diagram<double>> diagram;
  drake::multibody::MultibodyPlant<double>* plant = nullptr;
  std::unique_ptr<drake::multibody::MultibodyPlant<drake::AutoDiffXd>> plant_ad;
  std::unique_ptr<drake::systems::Context<double>> diagram_context;
  drake::systems::Context<double>* context = nullptr;
  std::unique_ptr<drake::systems::Context<drake::AutoDiffXd>> context_ad;
  std::vector<std::vector<SortedPair<GeometryId>>> contact_groups;
  std::vector<std::string> group_names;
  std::vector<std::string> state_names;
  std::vector<std::string> input_names;
  ActorSpec actor;
  int n_q = 0, n_v = 0, n_u = 0, n_x = 0;

  /// Call once the plant is finalized and the diagram built.
  void Finish();
};

/// One linearization: the LCS and what it was built from.
struct LcsResult {
  c3::LCS lcs;
  std::vector<SortedPair<GeometryId>> pairs;
  std::vector<int> pair_groups;  ///< The group each resolved pair came from.
  Eigen::VectorXd x0;            ///< The planning state it linearizes about.
  bool pose_phase = true;
  c3::LCSFactoryOptions factory_options;
  int n_lambda = 0;
  json contacts;  ///< Per resolved pair: group, geometries, bodies, distance, normal.
  double t0 = 0;      ///< Simulated time of the state it was made from (the plan's measurement clock).
  double make_s = 0;  ///< Wall-clock seconds the linearization took (part of the solve's latency).
};

/// What LLMC3Controller carries from one solve to the next to account for the
/// time a solve takes: the filtered solve time, and the previous plan's state
/// at the moment its successor will start (for use_predicted_x0_c3).
struct PlanPrediction {
  double filtered_solve_time = 0;
  Eigen::VectorXd x_pred_curr_plan;       ///< Empty until there is a plan.
  Eigen::VectorXd x_pred_from_last_loop;
  double planned_at = -1;                 ///< Simulated time of that plan's measurement.
  void Clear() { *this = PlanPrediction(); }
};

/// LLMC3Controller::ResolvePredictedEEState (and ClampEndEffectorAcceleration):
/// the planning state with each actor block moved toward the previous plan's
/// prediction, within nominal_ee_accel of the measurement over the filtered solve time.
Eigen::VectorXd PredictPlanStart(const LcsModel& model, const SamplingC3Options& options,
                                 const Eigen::VectorXd& x_measured, PlanPrediction* prediction);

/// The part of LLMC3Controller::UpdateC3ExecutionTrajectory that sets x_pred_curr_plan_.
void RecordPlan(const LcsModel& model, const struct C3Result& result, double planned_at,
                PlanPrediction* prediction);

/// The filtered solve time after a solve that took `elapsed` seconds (ComputePlan's end).
void UpdateSolveTime(const LcsModel& model, const SamplingC3Options& options, double elapsed,
                     PlanPrediction* prediction);

struct LinearConstraint {
  std::string name;
  std::string variable;  ///< "state", "input" or "force"
  Eigen::RowVectorXd row;
  double lower = 0, upper = 0;
};

/// What the controller (not C3Options) decides: switches and extra costs.
struct SolveSettings {
  bool position_constraints = true;
  bool velocity_constraints = true;
  bool joint_limit_constraints = true;
  double acceleration_cost = 0;  ///< sampling_c3_options.ee_acceleration_cost
  double assumed_solve_time = 0;  ///< Shifts the execution clock (reference: filtered solve time).
};

struct C3Result {
  std::vector<Eigen::VectorXd> x_sol, u_sol, lambda_sol;
  Eigen::VectorXd x_terminal;  ///< The dynamically feasible state after the last input.
  Eigen::VectorXd timestamps;  ///< Execution clock of the N knots.
  double dt = 0;
  double solve_ms = 0;
  bool finite = true;
  std::vector<std::string> active_constraints;
  /// The actor's execution trajectory: positions (or joints), forces (or torques).
  Eigen::MatrixXd actor_positions, actor_inputs;
  Eigen::MatrixXd actor_velocities, actor_accelerations;  ///< joint space only
};

/// Mirrors LLMC3Controller::GetResolvedContactPairs.
std::vector<SortedPair<GeometryId>> ResolveContactPairs(
    const LcsModel& model, const std::vector<int>& resolve_to,
    std::vector<int>* pair_groups);

/// Mirrors LLMC3Controller::UpdateModelContext.
void UpdateModelContext(LcsModel* model, const Eigen::VectorXd& state);

void NormalizeObjectQuaternions(const LcsModel& model, Eigen::VectorXd* state);

/// lcs.make
LcsResult MakeLcs(LcsModel* model, const Eigen::VectorXd& x_lcs,
                  const SamplingC3Options& options, bool pose_phase);

/// c3.solve. `nominal_inputs` is the previous solve's input solution, used for
/// the quaternion-norm rollout (zeros when absent).
C3Result SolveC3(LcsModel* model, const LcsResult& lcs,
                 const Eigen::VectorXd& x_lcs_target,
                 const SamplingC3Options& options,
                 const drake::solvers::SolverOptions& qp_options,
                 const SolveSettings& settings,
                 const std::vector<LinearConstraint>& extra_constraints,
                 const std::vector<Eigen::VectorXd>* nominal_inputs, double t_now);

/// Whether the object reached the cost-switching threshold (XY distance),
/// as LLMC3Controller decides between position and pose tracking.
bool PosePhase(const LcsModel& model, const Eigen::VectorXd& x_lcs,
               const Eigen::VectorXd& x_target, double threshold_distance);

/// Linear constraints written by name: [{name, variable, coeffs:{name: c} | A:[..], lower, upper}].
std::vector<LinearConstraint> ParseConstraints(const LcsModel& model, int n_lambda,
                                               const json& list);

/// Loads (and caches by modification time) a YAML parameter file.
SamplingC3Options LoadC3Options(const std::string& path);

}  // namespace asl
