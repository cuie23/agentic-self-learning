// SPDX-License-Identifier: Apache-2.0
//
// block_ramp: a Franka pushes an 8 cm cube up a fixed three-step ramp.
//
// The simulation is examples/sampling_c3/franka_sim.cc's plant; the OSC is
// examples/sampling_c3/franka_osc_controller.cc's diagram with its LCM I/O
// removed, driven in lockstep at the simulation step; the planning plant and
// contact groups are franka_LLM_c3_controller.cc's (end-effector sphere, the
// controller cube model, the ramp). Paths are dairlib's and are resolved from
// a dairlib checkout, which must be the working directory.
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "examples/sampling_c3/parameter_headers/franka_sim_params.h"
#include "examples/sampling_c3/parameter_headers/osc_params.h"
#include "examples/sampling_c3/sampling_c3_utils.h"
#include "lcm/lcm_trajectory.h"
#include "solvers/solver_options_io.h"
#include "systems/controllers/end_effector_tilt.h"
#include "systems/controllers/osc/end_effector_force.h"
#include "systems/controllers/osc/end_effector_orientation.h"
#include "systems/controllers/osc/end_effector_position.h"
#include "systems/controllers/osc/external_force_tracking_data.h"
#include "systems/controllers/osc/joint_space_tracking_data.h"
#include "systems/controllers/osc/operational_space_control.h"
#include "systems/controllers/osc/rot_space_tracking_data.h"
#include "systems/controllers/osc/trans_space_tracking_data.h"
#include "systems/framework/output_vector.h"
#include "systems/trajectory_optimization/lcm_trajectory_systems.h"
#include "c3/core/solver_options_io.h"
#include "dairlib/lcmt_radio_out.hpp"
#include "dairlib/lcmt_timestamped_saved_traj.hpp"
#include "drake/common/yaml/yaml_io.h"
#include "drake/geometry/query_object.h"
#include "drake/geometry/scene_graph.h"
#include "drake/multibody/plant/contact_results.h"
#include "drake/multibody/plant/multibody_plant.h"
#include "drake/systems/analysis/simulator.h"
#include "drake/systems/framework/diagram_builder.h"

#include "src/task_base.h"

namespace asl {
namespace {

using dairlib::LcmTrajectory;
using dairlib::systems::OutputVector;
using drake::geometry::SceneGraph;
using drake::multibody::ModelInstanceIndex;
using drake::multibody::MultibodyPlant;
using drake::systems::Context;
using drake::systems::Diagram;
using drake::systems::DiagramBuilder;
using drake::systems::Simulator;
using Eigen::MatrixXd;
using Eigen::Quaterniond;
using Eigen::Vector3d;
using Eigen::Vector4d;
using Eigen::VectorXd;

constexpr char kCubeSim[] = "examples/sampling_c3/block_ramp/urdf/cube/cube.sdf";
constexpr char kCubeController[] =
    "examples/sampling_c3/block_ramp/urdf/cube/cube_controller.sdf";
constexpr char kOscQpSettings[] = "examples/sampling_c3/shared_parameters/osc_qp_settings.yaml";
constexpr char kC3QpSettings[] = "solvers/osqp_options_default.yaml";
constexpr double kSimDt = 0.001;  // block_ramp/parameters/sim_params.yaml
constexpr char kSimParams[] = "examples/sampling_c3/block_ramp/parameters/sim_params.yaml";

/// franka_osc_controller.cc's diagram, minus LCM, stepped by hand.
struct FrankaOsc {
  std::unique_ptr<MultibodyPlant<double>> plant;
  std::unique_ptr<Context<double>> plant_context;
  std::unique_ptr<Diagram<double>> diagram;
  std::unique_ptr<Simulator<double>> simulator;
  drake::systems::FixedInputPortValue* robot = nullptr;
  drake::systems::FixedInputPortValue* trajectory = nullptr;
  std::string params_path;
  std::filesystem::file_time_type params_mtime;
};

std::unique_ptr<FrankaOsc> BuildOsc(const std::string& params_path) {
  auto osc_params = drake::yaml::LoadYamlFile<SamplingC3OSCParams>(params_path);
  if (osc_params.cancel_gravity_compensation) {
    throw std::invalid_argument("cancel_gravity_compensation must be false in simulation");
  }
  auto out = std::make_unique<FrankaOsc>();
  out->params_path = params_path;
  out->params_mtime = std::filesystem::last_write_time(params_path);
  drake::solvers::SolverOptions solver_options =
      drake::yaml::LoadYamlFile<dairlib::solvers::SolverOptionsFromYaml>(
          dairlib::FindResourceOrThrow(kOscQpSettings))
          .GetAsSolverOptions(drake::solvers::OsqpSolver::id());
  out->plant = std::make_unique<MultibodyPlant<double>>(0.0);
  dairlib::AddFrankaToPlant(out->plant.get());
  out->plant->Finalize();
  out->plant_context = out->plant->CreateDefaultContext();
  auto& plant = *out->plant;

  DiagramBuilder<double> builder;
  auto pos_rx = builder.AddSystem<dairlib::systems::LcmTrajectoryReceiver>(
      "end_effector_position_target");
  auto force_rx = builder.AddSystem<dairlib::systems::LcmTrajectoryReceiver>(
      "end_effector_force_target");
  auto rot_rx = builder.AddSystem<dairlib::systems::LcmOrientationTrajectoryReceiver>(
      "end_effector_orientation_target");
  auto ee_traj = builder.AddSystem<dairlib::EndEffectorPositionTrajectoryGenerator>(
      plant, out->plant_context.get(), osc_params.neutral_position,
      osc_params.teleop_neutral_position, dairlib::kEndEffectorName);
  ee_traj->SetRemoteControlParameters(osc_params.neutral_position, osc_params.x_scale,
                                      osc_params.y_scale, osc_params.z_scale);
  auto rot_traj = builder.AddSystem<dairlib::EndEffectorOrientationTrajectoryGenerator>();
  rot_traj->SetTrackOrientation(osc_params.track_end_effector_orientation);
  auto force_traj = builder.AddSystem<dairlib::EndEffectorForceTrajectoryGenerator>();
  auto osc = builder.AddSystem<dairlib::systems::controllers::OperationalSpaceControl>(
      plant, out->plant_context.get(), false);

  using dairlib::systems::controllers::ExternalForceTrackingData;
  using dairlib::systems::controllers::JointSpaceTrackingData;
  using dairlib::systems::controllers::RotTaskSpaceTrackingData;
  using dairlib::systems::controllers::TransTaskSpaceTrackingData;
  auto ee_pos = std::make_unique<TransTaskSpaceTrackingData>(
      "end_effector_target", osc_params.K_p_end_effector, osc_params.K_d_end_effector,
      osc_params.W_end_effector, plant, plant);
  ee_pos->AddPointToTrack(dairlib::kEndEffectorName);
  const VectorXd accel = osc_params.end_effector_acceleration * Vector3d::Ones();
  ee_pos->SetCmdAccelerationBounds(-accel, accel);
  auto mid_link = std::make_unique<JointSpaceTrackingData>(
      "panda_joint2_target", osc_params.K_p_mid_link, osc_params.K_d_mid_link,
      osc_params.W_mid_link, plant, plant);
  mid_link->AddJointToTrack("panda_joint2", "panda_joint2dot");
  auto ee_rot = std::make_unique<RotTaskSpaceTrackingData>(
      "end_effector_orientation_target", osc_params.K_p_end_effector_rot,
      osc_params.K_d_end_effector_rot, osc_params.W_end_effector_rot, plant, plant);
  ee_rot->AddFrameToTrack(dairlib::kEndEffectorName);
  osc->AddTrackingData(std::move(ee_pos));
  osc->AddConstTrackingData(std::move(mid_link), 1.1 * VectorXd::Ones(1));
  osc->AddTrackingData(std::move(ee_rot));
  auto ee_force = std::make_unique<ExternalForceTrackingData>(
      "end_effector_force", osc_params.W_ee_lambda, plant, plant, dairlib::kEndEffectorName,
      Vector3d::Zero());
  osc->AddForceTrackingData(std::move(ee_force));
  osc->SetAccelerationCostWeights(osc_params.W_acceleration);
  osc->SetInputCostWeights(osc_params.W_input_regularization);
  osc->SetInputSmoothingCostWeights(osc_params.W_input_smoothing_regularization);
  if (osc_params.enforce_acceleration_constraints) {
    osc->EnableAccelerationConstraints();
  } else {
    osc->DisableAccelerationConstraints();
  }
  osc->SetContactFriction(osc_params.mu);
  osc->SetOsqpSolverOptions(solver_options);
  osc->Build();

  builder.ExportInput(pos_rx->get_input_port_trajectory(), "trajectory");
  builder.ConnectInput("trajectory", force_rx->get_input_port_trajectory());
  builder.ConnectInput("trajectory", rot_rx->get_input_port_trajectory());
  builder.ExportInput(osc->get_input_port_robot_output(), "robot");
  builder.ConnectInput("robot", ee_traj->get_input_port_state());
  builder.ExportInput(ee_traj->get_input_port_radio(), "radio");
  builder.ConnectInput("radio", rot_traj->get_input_port_radio());
  builder.ConnectInput("radio", force_traj->get_input_port_radio());
  builder.Connect(pos_rx->get_output_port(0), ee_traj->get_input_port_trajectory());
  builder.Connect(rot_rx->get_output_port(0), rot_traj->get_input_port_trajectory());
  builder.Connect(force_rx->get_output_port(0), force_traj->get_input_port_trajectory());
  builder.Connect(ee_traj->get_output_port(0),
                  osc->get_input_port_tracking_data("end_effector_target"));
  builder.Connect(rot_traj->get_output_port(0),
                  osc->get_input_port_tracking_data("end_effector_orientation_target"));
  builder.Connect(force_traj->get_output_port(0),
                  osc->get_input_port_tracking_data("end_effector_force"));
  builder.ExportOutput(osc->get_output_port_osc_command(), "command");
  out->diagram = builder.Build();
  out->simulator = std::make_unique<Simulator<double>>(*out->diagram);
  auto& ctx = out->simulator->get_mutable_context();
  out->robot = &out->diagram->GetInputPort("robot").FixValue(&ctx, OutputVector<double>(plant.num_positions(),
                                                         plant.num_velocities(),
                                                         plant.num_actuators()));
  out->trajectory = &out->diagram->GetInputPort("trajectory").FixValue(
      &ctx, dairlib::lcmt_timestamped_saved_traj());
  out->diagram->GetInputPort("radio").FixValue(&ctx, dairlib::lcmt_radio_out());
  return out;
}

class BlockRampTask final : public TaskBase {
 public:
  std::pair<Eigen::Vector3d, Eigen::Vector3d> CameraView() const override {
    return {Eigen::Vector3d(1.15, 0.55, 0.55), Eigen::Vector3d(0.48, 0.0, 0.05)};
  }

  BlockRampTask() : sim_params_(drake::yaml::LoadYamlFile<FrankaSimParams>(dairlib::FindResourceOrThrow(kSimParams))) {
    object_names_ = {"cube"};
    BuildPlanningModel();
    qp_options_ = LoadC3QpOptions(kC3QpSettings);
  }

  json Describe() override {
    if (!sim_) Reset(json::object());
    json groups = json::array();
    for (size_t g = 0; g < lcs_.contact_groups.size(); ++g) {
      json pairs = json::array();
      const auto& inspector = SceneInspector(*lcs_.plant, *lcs_.context);
      for (const auto& p : lcs_.contact_groups[g]) {
        pairs.push_back({inspector.GetName(p.first()), inspector.GetName(p.second())});
      }
      groups.push_back({{"name", lcs_.group_names[g]}, {"candidates", pairs}});
    }
    return {{"task", "block_ramp"},
            {"sim_dt", kSimDt},
            {"position_names", sim_->plant->GetPositionNames(false, false)},
            {"velocity_names", sim_->plant->GetVelocityNames(false, false)},
            {"robot_positions", 7},
            {"object_q_start", {{"cube", 7}}},
            {"initial_objects", {{"cube", ToJson(VectorXd(sim_params_.q_init_objects.at(0)))}}},
            {"lcs_state_names", lcs_.state_names},
            {"lcs_input_names", lcs_.input_names},
            {"contact_groups", groups},
            {"actor", "end effector sphere (radius 0.02 m) at the Franka's end_effector_tip"}};
  }

  json Reset(const json& args) override {
    sim_ = NewSim(kSimDt);
    auto& plant = *sim_->plant;
    franka_ = dairlib::AddFrankaToPlant(sim_->plant, sim_->scene_graph, true, true, false);
    dairlib::AddBlockRampToFrankaPlant(sim_->plant, sim_->scene_graph);
    cube_ = dairlib::AddObjectsToPlant(sim_->plant, sim_->scene_graph, {kCubeSim}).at(0);
    sim_->Finish(franka_);
    VectorXd q = VectorXd::Zero(plant.num_positions());
    q.head(7) = args.contains("robot_q") ? VectorFromJson(args["robot_q"], 7, "robot_q")
                                       : VectorXd(sim_params_.q_init_franka);
    VectorXd cube_q = sim_params_.q_init_objects.at(0);
    if (args.contains("objects") && args["objects"].contains("cube")) {
      cube_q = PoseFromJson(args["objects"]["cube"], "objects.cube");
    }
    plant.SetPositions(sim_->plant_context, q);
    plant.SetPositions(sim_->plant_context, cube_, cube_q);
    plant.SetVelocities(sim_->plant_context, VectorXd::Zero(plant.num_velocities()));
    if (args.contains("friction") && args["friction"].contains("cube")) {
      sim_->SetFriction(plant.GetBodyByName("cube"), args["friction"]["cube"].get<double>());
    }
    if (args.contains("mass") && args["mass"].contains("cube")) {
      plant.GetBodyByName("cube").SetMass(sim_->plant_context, args["mass"]["cube"].get<double>());
    }
    ApplyPhysics(args, {{"cube", {"cube"}}});
    sim_->simulator->Initialize();
    ClearEpisode();
    osc_.reset();
    command_ = VectorXd::Zero(7);
    Hold();
    Record(command_, true);
    StartViz(args);
    return GetState(json::object());
  }

  json GetState(const json&) override {
    RequireSim();
    auto& plant = *sim_->plant;
    const VectorXd q = plant.GetPositions(*sim_->plant_context);
    const VectorXd v = plant.GetVelocities(*sim_->plant_context);
    const VectorXd x = LcsState();
    const VectorXd cq = plant.GetPositions(*sim_->plant_context, cube_);
    const VectorXd cv = plant.GetVelocities(*sim_->plant_context, cube_);
    return {{"t", sim_->time()},
            {"q", ToJson(q)},
            {"v", ToJson(v)},
            {"objects", {{"cube", {{"pose", PoseJson(cq.head<4>(), cq.tail<3>())},
                                   {"q", ToJson(cq)},
                                   {"angular_velocity", ToJson(VectorXd(cv.head<3>()))},
                                   {"linear_velocity", ToJson(VectorXd(cv.tail<3>()))}}}}},
            {"end_effector", {{"position", ToJson(VectorXd(x.head<3>()))},
                              {"velocity", ToJson(VectorXd(x.segment<3>(lcs_.n_q)))}}},
            {"lcs_state", ToJson(x)}};
  }

  json Advance(const json& args) override {
    RequireSim();
    const double duration = args.value("duration", 0.0);
    RunOsc(duration);
    return Summary();
  }

  json OscTrack(const json& args) override {
    RequireSim();
    // Without params: the file in use, or (first) the reference's osc_params.yaml.
    EnsureOsc(args.contains("params") ? args["params"].get<std::string>()
                                      : (osc_ ? osc_->params_path : DefaultOscParams()));
    if (args.contains("plan_id")) {
      message_ = FindPlan(args["plan_id"].get<std::string>());
    } else if (args.contains("waypoints")) {
      message_ = WaypointMessage(args["waypoints"]);
    } else {
      throw std::invalid_argument("osc.track needs plan_id or waypoints");
    }
    RunOsc(args.value("duration", 0.0));
    return Summary();
  }

  json LcsMake(const json& args) override {
    RequireSim();
    const auto options = LoadC3Options(args.at("params").get<std::string>());
    CheckOptions(options);
    const VectorXd x = args.contains("state") ? VectorFromJson(args["state"], lcs_.n_x, "state") : LcsState();
    const bool pose = PhaseFromArgs(args);
    return StoreLcs(MakeLcs(&lcs_, x, options, pose), pose ? "pose" : "position");
  }

  json C3Solve(const json& args) override {
    RequireSim();
    const auto& lr = FindLcs(args);
    const auto options = LoadC3Options(args.at("params").get<std::string>());
    CheckOptions(options);
    C3ControllerSettings ctl;
    ctl.tilt_ee_away_from_object = true;  // block_ramp's sampling_c3_controller_params.yaml
    if (args.contains("controller"))
      ctl = LoadControllerSettings(args["controller"].get<std::string>(), ctl);
    const json& t = args.at("target");
    VectorXd target = VectorXd::Zero(lcs_.n_x);
    ObjectTargets(t, lr.x0, &target);
    // The actor's target: given, or 6 cm above the cube's target, as
    // query_LLM.py's create_subgoal_message.
    target.head<3>() = t.contains("end_effector") ? Vec3FromJson(t["end_effector"], "target.end_effector")
                                                  : Vector3d(target.segment<3>(7) + Vector3d(0, 0, 0.06));
    SolveSettings settings;
    settings.position_constraints = ctl.position_constraints;
    settings.velocity_constraints = ctl.velocity_constraints;
    settings.acceleration_cost = options.ee_acceleration_cost.value_or(0);
    const auto extra = ParseConstraints(lcs_, lr.n_lambda, args.value("constraints", json()));
    auto res = SolveC3(&lcs_, lr, target, options, qp_options_, settings, extra,
                       last_inputs_.empty() ? nullptr : &last_inputs_, sim_->time());
    json out = SolveSummary(lr, res, target);
    out["plan_id"] = nullptr;
    if (res.finite) {
      last_inputs_ = res.u_sol;
      // The execution message, as LLMC3Controller::UpdateC3ExecutionTrajectory builds it.
      LcmTrajectory traj;
      LcmTrajectory::Trajectory pos;
      pos.traj_name = "end_effector_position_target";
      pos.datatypes = std::vector<std::string>(3, "double");
      pos.datapoints = res.actor_positions;
      pos.time_vector = res.timestamps;
      traj.AddTrajectory(pos.traj_name, pos);
      if (ctl.tilt_ee_away_from_object) {
        const Vector3d ee = lr.x0.head<3>();
        const Vector3d object = lr.x0.segment<3>(3 + 4);
        Quaterniond q = dairlib::systems::TiltEndEffectorToward(
            dairlib::systems::TiltLeanAway(ee, object, tilt_footprint_),
            ctl.max_tilt_angle_deg * M_PI / 180.0);
        if (!dairlib::systems::TiltAllowedAtRadius(ee, ctl.tilt_ee_radius_limits)) q = Quaterniond::Identity();
        LcmTrajectory::Trajectory rot;
        rot.traj_name = "end_effector_orientation_target";
        rot.datatypes = std::vector<std::string>(4, "double");
        rot.datapoints = MatrixXd(4, res.timestamps.size());
        rot.datapoints.colwise() = Vector4d(q.w(), q.x(), q.y(), q.z());
        rot.time_vector = res.timestamps;
        traj.AddTrajectory(rot.traj_name, rot);
      }
      LcmTrajectory::Trajectory force;
      force.traj_name = "end_effector_force_target";
      force.datatypes = std::vector<std::string>(3, "double");
      force.datapoints = res.actor_inputs;
      force.time_vector = res.timestamps;
      traj.AddTrajectory(force.traj_name, force);
      dairlib::lcmt_timestamped_saved_traj msg;
      msg.utime = static_cast<int64_t>(std::max(sim_->time(), 1e-3) * 1e6) + 1;
      msg.saved_traj = traj.GenerateLcmObject();
      out["plan_id"] = StorePlan(msg);
    }
    if (args.value("return_plan", false)) {
      out["x_plan"] = ToJson(res.x_sol);
      out["u_plan"] = ToJson(res.u_sol);
      out["lambda_plan"] = ToJson(res.lambda_sol);
    }
    return out;
  }

  json SignedDistance(const json& args) override {
    RequireSim();
    const Vector3d p = Vec3FromJson(args.at("point"), "point");
    return sim_->DistancesToPoint(p, {"cube", "ramp", "ground"});
  }

  json ValidateParams(const std::string& kind, const std::string& path) override {
    if (kind == "c3") {
      const auto o = drake::yaml::LoadYamlFile<SamplingC3Options>(path);
      CheckOptions(o);
      const VectorXd x0 = NominalLcsState();
      auto lr = MakeLcs(&lcs_, x0, o, true);
      VectorXd target = x0;
      SolveSettings s;
      s.acceleration_cost = o.ee_acceleration_cost.value_or(0);
      auto res = SolveC3(&lcs_, lr, target, o, qp_options_, s, {}, nullptr, 0);
      return {{"ok", true}, {"finite", res.finite}, {"solve_ms", res.solve_ms}};
    }
    if (kind == "osc") {
      BuildOsc(path);
      return {{"ok", true}};
    }
    if (kind == "c3_controller") {
      LoadControllerSettings(path, C3ControllerSettings{});
      return {{"ok", true}};
    }
    throw std::invalid_argument("unknown parameter kind " + kind);
  }

 private:
  void BuildPlanningModel() {
    DiagramBuilder<double> builder;
    auto [plant, scene_graph] = drake::multibody::AddMultibodyPlantSceneGraph(&builder, 0.0);
    dairlib::AddLCSModelsToPlant(&plant, &scene_graph, {kCubeController}, false, false);
    dairlib::AddBlockRampToFrankaPlant(&plant, &scene_graph);
    plant.Finalize();
    lcs_.plant = &plant;
    lcs_.contact_groups = dairlib::BuildBlockRampContactPairs(plant, {"cube"});
    lcs_.group_names = {"ee_environment", "ee_cube", "cube_table", "cube_ramp"};
    lcs_.actor.n_ee = 3;
    lcs_.actor.num_end_effectors = 1;
    lcs_.actor.joint_space = false;
    lcs_.actor.num_objects = 1;
    lcs_.actor.base_names = {"cube"};
    lcs_.actor.one_contact_per_object_geometry_groups = {3};
    lcs_.actor.remove_actor_gravity_from_force_target = true;
    lcs_.actor.acceleration_cost_num_v = 3;
    lcs_.diagram = builder.Build();
    lcs_.diagram_context = lcs_.diagram->CreateDefaultContext();
    lcs_.context = &lcs_.diagram->GetMutableSubsystemContext(plant, lcs_.diagram_context.get());
    lcs_.Finish();
    lcs_.state_names = {"ee_x", "ee_y", "ee_z", "cube_qw", "cube_qx", "cube_qy", "cube_qz",
                        "cube_x", "cube_y", "cube_z", "ee_vx", "ee_vy", "ee_vz", "cube_wx",
                        "cube_wy", "cube_wz", "cube_vx", "cube_vy", "cube_vz"};
    lcs_.input_names = {"ee_fx", "ee_fy", "ee_fz"};
    tilt_footprint_ = dairlib::BlockRampTiltFootprint();
  }

  void CheckOptions(const SamplingC3Options& o) const {
    if (o.planar_demo) throw std::invalid_argument("planar_demo is not supported for block_ramp");
    if (static_cast<int>(o.q_vector.size()) != lcs_.n_x ||
        static_cast<int>(o.r_vector.size()) != lcs_.n_u) {
      throw std::invalid_argument("q_vector needs " + std::to_string(lcs_.n_x) +
                                  " entries and r_vector " + std::to_string(lcs_.n_u) +
                                  " (the planning state and input; see lcs.make's names)");
    }
  }

  /// [ee xyz, cube q (7), ee v, cube v (6)]: what FrankaKinematics outputs.
  VectorXd LcsState() const {
    auto& plant = *sim_->plant;
    const auto& ee_body = plant.GetBodyByName(dairlib::kEndEffectorName);
    const auto pose = plant.EvalBodyPoseInWorld(*sim_->plant_context, ee_body);
    const auto vel = plant.EvalBodySpatialVelocityInWorld(*sim_->plant_context, ee_body);
    VectorXd x(lcs_.n_x);
    x << pose.translation(), plant.GetPositions(*sim_->plant_context, cube_),
        vel.translational(), plant.GetVelocities(*sim_->plant_context, cube_);
    return x;
  }

  VectorXd NominalLcsState() const {
    VectorXd x = VectorXd::Zero(lcs_.n_x);
    x << 0.43, 0.19, 0.13, 1, 0, 0, 0, 0.355, 0.20, 0.011, VectorXd::Zero(9);
    return x;
  }

  void EnsureOsc(const std::string& path) {
    if (osc_ && osc_->params_path == path &&
        osc_->params_mtime == std::filesystem::last_write_time(path)) {
      return;
    }
    osc_ = BuildOsc(path);
    osc_->simulator->get_mutable_context().SetTime(sim_->time());
    osc_->simulator->Initialize();
    osc_->trajectory->GetMutableData()->set_value(message_);
  }

  /// A hold at the current end-effector position, identity orientation, zero force.
  void Hold() {
    const VectorXd x = LcsState();
    const double t = sim_->time();
    json wp = json::array({{{"t", 0.0}, {"position", ToJson(VectorXd(x.head<3>()))}}});
    message_ = WaypointMessage(wp);
    (void)t;
  }

  /// Waypoints [{t (s from now), position [x,y,z], orientation? [w,x,y,z],
  /// force? [fx,fy,fz]}], first-order hold between them; the last one is held.
  dairlib::lcmt_timestamped_saved_traj WaypointMessage(const json& wps) const {
    if (!wps.is_array() || wps.empty()) throw std::invalid_argument("waypoints must be a non-empty list");
    const double t0 = sim_->time();
    const int n = static_cast<int>(wps.size());
    MatrixXd pos(3, n + 1), rot(4, n + 1), force(3, n + 1);
    VectorXd times(n + 1);
    double last = -1;
    for (int i = 0; i < n; ++i) {
      const auto& w = wps[i];
      const double t = w.value("t", 0.0);
      if (t <= last && i > 0) throw std::invalid_argument("waypoint times must increase");
      last = t;
      times[i] = t0 + t;
      pos.col(i) = Vec3FromJson(w.at("position"), "waypoint position");
      rot.col(i) = w.contains("orientation")
                       ? Vector4d(VectorFromJson(w["orientation"], 4, "orientation").normalized())
                       : Vector4d(1, 0, 0, 0);
      force.col(i) = w.contains("force") ? Vector3d(VectorFromJson(w["force"], 3, "force"))
                                         : Vector3d::Zero();
    }
    // A final copy far ahead, so the hold after the last waypoint has zero velocity.
    times[n] = times[n - 1] + 1e3;
    pos.col(n) = pos.col(n - 1);
    rot.col(n) = rot.col(n - 1);
    force.col(n) = force.col(n - 1);
    if (n == 1) times[0] = t0;
    LcmTrajectory traj;
    auto add = [&](const std::string& name, const MatrixXd& data) {
      LcmTrajectory::Trajectory tr;
      tr.traj_name = name;
      tr.datatypes = std::vector<std::string>(data.rows(), "double");
      tr.datapoints = data;
      tr.time_vector = times;
      traj.AddTrajectory(name, tr);
    };
    add("end_effector_position_target", pos);
    add("end_effector_orientation_target", rot);
    add("end_effector_force_target", force);
    dairlib::lcmt_timestamped_saved_traj msg;
    msg.utime = static_cast<int64_t>(std::max(t0, 1e-3) * 1e6) + 1;
    msg.saved_traj = traj.GenerateLcmObject();
    return msg;
  }

  /// Steps the simulation for `duration` s: at every step the OSC reads the
  /// measured state, as LcmDrivenLoop runs it on each state message.
  void RunOsc(double duration) {
    if (duration < 0 || duration > 120) throw std::invalid_argument("duration must be in [0, 120] s");
    if (!osc_) EnsureOsc(DefaultOscParams());
    osc_->trajectory->GetMutableData()->set_value(message_);
    auto& plant = *sim_->plant;
    const int steps = static_cast<int>(std::round(duration / kSimDt));
    for (int k = 0; k < steps; ++k) {
      const double t = sim_->time();
      auto* robot = osc_->robot->GetMutableVectorData<double>();
      auto* ov = dynamic_cast<OutputVector<double>*>(robot);
      ov->SetPositions(plant.GetPositions(*sim_->plant_context, franka_));
      ov->SetVelocities(plant.GetVelocities(*sim_->plant_context, franka_));
      ov->SetEfforts(command_);
      ov->set_timestamp(t);
      auto& ctx = osc_->simulator->get_mutable_context();
      if (t > ctx.get_time()) osc_->simulator->AdvanceTo(t);
      osc_->diagram->CalcForcedUnrestrictedUpdate(ctx, &ctx.get_mutable_state());
      osc_->diagram->CalcForcedDiscreteVariableUpdate(ctx, &ctx.get_mutable_discrete_state());
      const auto& cmd = osc_->diagram->GetOutputPort("command")
                            .Eval<dairlib::systems::TimestampedVector<double>>(ctx);
      command_ = cmd.get_data();
      if (!command_.allFinite()) throw std::runtime_error("the OSC produced a non-finite command");
      sim_->Step(command_, kSimDt);
      if (!plant.GetPositions(*sim_->plant_context).allFinite()) {
        throw std::runtime_error("the simulation diverged");
      }
      Record(command_, false);
    }
  }

  std::string DefaultOscParams() const {
    return dairlib::FindResourceOrThrow("examples/sampling_c3/block_ramp/parameters/osc_params.yaml");
  }

  json Summary() {
    json out = GetState(json::object());
    out["contacts"] = sim_->ContactPairs();
    out.erase("q");
    out.erase("v");
    return out;
  }

  ModelInstanceIndex franka_, cube_;
  dairlib::systems::TiltFootprint tilt_footprint_;
  std::unique_ptr<FrankaOsc> osc_;
  dairlib::lcmt_timestamped_saved_traj message_;
  VectorXd command_ = VectorXd::Zero(7);
  FrankaSimParams sim_params_;
};

}  // namespace

std::unique_ptr<Task> MakeBlockRampTask() { return std::make_unique<BlockRampTask>(); }

}  // namespace asl
