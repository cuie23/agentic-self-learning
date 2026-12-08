// SPDX-License-Identifier: Apache-2.0
//
// jack: three TriFinger fingertips reorient a jack on the ground.
//
// The simulation is examples/trifinger_LLM/trifinger_sim.cc's plant (robot,
// jack, ground at the task's 0.5 ms step); the OSC is that example's
// trifinger_llm::Control, stepped in lockstep at its controller_frequency;
// the planning model and its contact groups are trifinger_llm::ReducedModel
// (three floating fingertip spheres and jack_for_lcs.sdf), configured as
// TrifingerLlmController configures LLMC3Controller for the jack task.
#include <cmath>
#include <filesystem>
#include <stdexcept>

#include "examples/trifinger_LLM/trifinger_utils.h"
#include "lcm/lcm_trajectory.h"

#include "src/task_base.h"

namespace asl {
namespace {

namespace tf = dairlib::trifinger_llm;
using dairlib::LcmTrajectory;
using drake::multibody::ModelInstanceIndex;
using Eigen::MatrixXd;
using Eigen::VectorXd;

constexpr char kJackSim[] = "examples/trifinger_LLM/urdf/jack.sdf";
const std::vector<std::string> kJackBodies{"capsule_1", "capsule_2", "capsule_3"};

class JackTask final : public TaskBase {
 public:
  std::pair<Eigen::Vector3d, Eigen::Vector3d> CameraView() const override {
    return {Eigen::Vector3d(0.38, -0.44, 0.40), Eigen::Vector3d(0.0, 0.0, 0.04)};
  }

  JackTask() : settings_("", "jack") {
    object_names_ = {"jack"};
    reduced_ = std::make_unique<tf::ReducedModel>(settings_.controller.object_models.at(0),
                                                  settings_.task.ground_contacts);
    lcs_.plant = reduced_->plant;
    lcs_.context = reduced_->context;
    lcs_.plant_ad = std::move(reduced_->autodiff);
    lcs_.context_ad = std::move(reduced_->ad_context);
    lcs_.contact_groups = reduced_->pairs;
    lcs_.group_names = {"fingertip_1_jack", "fingertip_2_jack", "fingertip_3_jack", "jack_ground"};
    lcs_.actor.n_ee = 9;
    lcs_.actor.num_end_effectors = 3;
    lcs_.actor.num_objects = 1;
    lcs_.actor.base_names = {"capsule_1"};
    lcs_.actor.remove_actor_gravity_from_force_target = true;
    lcs_.actor.acceleration_cost_num_v = 9;
    lcs_.Finish();
    for (int i = 1; i <= 3; ++i)
      for (const char* a : {"x", "y", "z"}) lcs_.state_names.push_back("tip" + std::to_string(i) + "_" + a);
    for (const char* n : {"jack_qw", "jack_qx", "jack_qy", "jack_qz", "jack_x", "jack_y", "jack_z"})
      lcs_.state_names.push_back(n);
    for (int i = 1; i <= 3; ++i)
      for (const char* a : {"vx", "vy", "vz"}) lcs_.state_names.push_back("tip" + std::to_string(i) + "_" + a);
    for (const char* n : {"jack_wx", "jack_wy", "jack_wz", "jack_vx", "jack_vy", "jack_vz"})
      lcs_.state_names.push_back(n);
    for (int i = 1; i <= 3; ++i)
      for (const char* a : {"fx", "fy", "fz"}) lcs_.input_names.push_back("tip" + std::to_string(i) + "_" + a);
    qp_options_ = LoadC3QpOptions(settings_.controller.osqp_settings_file);
    tape_.every_s = 0.01;
  }

  json Describe() override {
    if (!sim_) Reset(json::object());
    // The contact groups by name and size only: their pairs exist for building the LCS.
    json groups = json::array();
    for (size_t g = 0; g < lcs_.contact_groups.size(); ++g) {
      groups.push_back({{"name", lcs_.group_names[g]},
                        {"candidate_pairs", static_cast<int>(lcs_.contact_groups[g].size())}});
    }
    json boxes = json::array();
    for (int i = 0; i < 3; ++i) {
      boxes.push_back({{"lower", ToJson(VectorXd(settings_.lower.segment<3>(3 * i)))},
                       {"upper", ToJson(VectorXd(settings_.upper.segment<3>(3 * i)))}});
    }
    return {{"task", "jack"},
            {"sim_dt", settings_.sim.dt},
            {"position_names", sim_->plant->GetPositionNames(false, false)},
            {"velocity_names", sim_->plant->GetVelocityNames(false, false)},
            {"robot_positions", 9},
            {"object_q_start", {{"jack", 9}}},
            {"initial_objects", {{"jack", ToJson(VectorXd(settings_.sim.q_init_objects.at(0)))}}},
            {"lcs_state_names", lcs_.state_names},
            {"lcs_input_names", lcs_.input_names},
            {"contact_groups", groups},
            {"fingertip_workspaces", boxes},
            {"initial_fingertips", ToJson(settings_.initial_tips)},
            {"actor", "three fingertip spheres (fingertip_1..3) of the TriFinger"}};
  }

  json Reset(const json& args) override {
    sim_ = NewSim(settings_.sim.dt);
    robot_ = tf::AddRobot(sim_->plant, sim_->scene_graph);
    jack_ = tf::AddCubeAndGround(sim_->plant, false, kJackSim);
    sim_->Finish(robot_);
    auto& plant = *sim_->plant;
    VectorXd q_robot = args.contains("robot_q") ? VectorFromJson(args["robot_q"], 9, "robot_q")
                                                : VectorXd(settings_.sim.q_init_franka);
    VectorXd q_jack = settings_.sim.q_init_objects.at(0);
    if (args.contains("objects") && args["objects"].contains("jack"))
      q_jack = PoseFromJson(args["objects"]["jack"], "objects.jack");
    plant.SetPositions(sim_->plant_context, robot_, q_robot);
    plant.SetPositions(sim_->plant_context, jack_, q_jack);
    plant.SetVelocities(sim_->plant_context, VectorXd::Zero(plant.num_velocities()));
    if (args.contains("friction") && args["friction"].contains("jack")) {
      for (const auto& b : kJackBodies)
        sim_->SetFriction(plant.GetBodyByName(b), args["friction"]["jack"].get<double>());
    }
    if (args.contains("mass") && args["mass"].contains("jack")) {
      double total = 0;
      for (const auto& b : kJackBodies) total += plant.GetBodyByName(b).default_mass();
      const double scale = args["mass"]["jack"].get<double>() / total;
      for (const auto& b : kJackBodies) {
        const auto& body = plant.GetBodyByName(b);
        body.SetMass(sim_->plant_context, body.default_mass() * scale);
      }
    }
    ApplyPhysics(args, {{"jack", kJackBodies}});
    sim_->simulator->Initialize();
    ClearEpisode();
    control_.reset();
    command_ = VectorXd::Zero(9);
    message_ = WaypointMessage(json::array({{{"t", 0.0}, {"fingertips", ToJson(Tips())}}}));
    restamp_ = true;
    Record(command_, true);
    StartViz(args);
    return GetState(json::object());
  }

  json GetState(const json&) override {
    RequireSim();
    auto& plant = *sim_->plant;
    const VectorXd x = LcsState();
    const VectorXd jq = plant.GetPositions(*sim_->plant_context, jack_);
    const VectorXd jv = plant.GetVelocities(*sim_->plant_context, jack_);
    json tips = json::array();
    for (int i = 0; i < 3; ++i) {
      tips.push_back({{"name", tf::kTips[i]},
                      {"position", ToJson(VectorXd(x.segment<3>(3 * i)))},
                      {"velocity", ToJson(VectorXd(x.segment<3>(16 + 3 * i)))}});
    }
    return {{"t", sim_->time()},
            {"q", ToJson(VectorXd(plant.GetPositions(*sim_->plant_context)))},
            {"v", ToJson(VectorXd(plant.GetVelocities(*sim_->plant_context)))},
            {"objects", {{"jack", {{"pose", PoseJson(jq.head<4>(), jq.tail<3>())},
                                   {"q", ToJson(jq)},
                                   {"angular_velocity", ToJson(VectorXd(jv.head<3>()))},
                                   {"linear_velocity", ToJson(VectorXd(jv.tail<3>()))}}}}},
            {"fingertips", tips},
            {"lcs_state", ToJson(x)}};
  }

  json Advance(const json& args) override {
    RequireSim();
    Run(args.value("duration", 0.0));
    return Summary();
  }

  json OscTrack(const json& args) override {
    RequireSim();
    if (args.contains("params")) EnsureControl(args["params"].get<std::string>());
    if (args.contains("plan_id")) {
      message_ = FindPlan(args["plan_id"].get<std::string>());
      restamp_ = false;
    } else if (args.contains("waypoints")) {
      message_ = WaypointMessage(args["waypoints"]);
      restamp_ = true;
    } else {
      throw std::invalid_argument("osc.track needs plan_id or waypoints");
    }
    if (!control_) EnsureControl("");
    if (!control_->SetReference(message_)) {
      throw std::invalid_argument("the OSC refused this reference (stale plan, or malformed waypoints)");
    }
    Run(args.value("duration", 0.0));
    return Summary();
  }

  json LcsMake(const json& args) override {
    RequireSim();
    const auto options = Options(args.at("params").get<std::string>());
    return MakeLcsTool(options, args);
  }

  json C3Solve(const json& args) override {
    RequireSim();
    const auto& lr = FindLcs(args);
    const auto options = Options(args.at("params").get<std::string>());
    C3ControllerSettings ctl;
    ctl.position_constraints = settings_.task.c3_position_constraints;
    ctl.velocity_constraints = settings_.task.c3_velocity_constraints;
    if (args.contains("controller"))
      ctl = LoadControllerSettings(args["controller"].get<std::string>(), ctl);
    const json& t = args.at("target");
    VectorXd target = VectorXd::Zero(lcs_.n_x);
    ObjectTargets(t, lr.x0, &target);
    target.head(9) = t.contains("fingertips") ? Tips9(t["fingertips"], "target.fingertips")
                                              : VectorXd(lr.x0.head(9));
    SolveSettings s;
    s.position_constraints = ctl.position_constraints;
    s.velocity_constraints = ctl.velocity_constraints;
    s.acceleration_cost = options.ee_acceleration_cost.value_or(0);
    const auto extra = ParseConstraints(lcs_, lr.n_lambda, args.value("constraints", json()));
    json timing;
    auto res = SolveWithLatency(lr, target, options, s, extra, &timing);
    json out = SolveSummary(lr, res, target);
    out.update(timing);
    out["plan_id"] = nullptr;
    if (res.finite) {
      LcmTrajectory traj;
      Add(&traj, "end_effector_position_target", res.actor_positions, res.timestamps);
      Add(&traj, "end_effector_force_target", res.actor_inputs, res.timestamps);
      dairlib::lcmt_timestamped_saved_traj msg;
      msg.utime = Stamp();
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
    return sim_->DistancesToPoint(Vec3FromJson(args.at("point"), "point"),
                                  {"capsule_1", "capsule_2", "capsule_3", "ground"}, MeasuredPoses());
  }

  json ValidateParams(const std::string& kind, const std::string& path) override {
    if (kind == "c3") {
      const auto o = Options(path);
      VectorXd x0 = VectorXd::Zero(lcs_.n_x);
      x0.head(9) = settings_.initial_tips;
      x0.segment<7>(9) = settings_.sim.q_init_objects.at(0);
      auto lr = MakeLcs(&lcs_, x0, o, true);
      SolveSettings s;
      s.acceleration_cost = o.ee_acceleration_cost.value_or(0);
      auto res = SolveC3(&lcs_, lr, x0, o, qp_options_, s, {}, nullptr, 0);
      return {{"ok", true}, {"finite", res.finite}, {"solve_ms", res.solve_ms}};
    }
    if (kind == "osc") {
      MakeControl(path);
      return {{"ok", true}};
    }
    if (kind == "c3_controller") {
      LoadControllerSettings(path, C3ControllerSettings{});
      return {{"ok", true}};
    }
    throw std::invalid_argument("unknown parameter kind " + kind);
  }

 protected:
  void Simulate(double duration) override { Run(duration); }
  Eigen::VectorXd MeasuredLcsState() const override { return LcsState(); }
  std::vector<ModelInstanceIndex> ObjectInstances() const override { return {jack_}; }
  std::vector<std::string> ObjectNames() const override { return {"jack"}; }
  double ControlLoopDelay() const override { return settings_.controller.control_loop_delay_ms / 1000.0; }

 private:
  SamplingC3Options Options(const std::string& path) const {
    auto o = LoadC3Options(path);
    if (static_cast<int>(o.q_vector.size()) != lcs_.n_x || static_cast<int>(o.r_vector.size()) != lcs_.n_u)
      throw std::invalid_argument("q_vector needs 31 entries and r_vector 9 (see lcs.make's names)");
    if (o.planar_demo) throw std::invalid_argument("planar_demo is not supported for the jack");
    // As trifinger_llm::Settings does: each fingertip's box, from the task's
    // workspace, unless the file sets its own.
    if (o.end_effector_workspace_limits.empty()) {
      for (int i = 0; i < 3; ++i) {
        std::vector<VectorXd> limits;
        for (int axis = 0; axis < 3; ++axis) {
          VectorXd limit = VectorXd::Zero(5);
          limit[axis] = 1;
          limit[3] = settings_.c3_lower[3 * i + axis];
          limit[4] = settings_.c3_upper[3 * i + axis];
          limits.push_back(limit);
        }
        o.end_effector_workspace_limits.push_back(limits);
      }
    } else if (o.end_effector_workspace_limits.size() != 3) {
      throw std::invalid_argument("end_effector_workspace_limits needs one list of rows per fingertip (3)");
    }
    return o;
  }

  std::unique_ptr<tf::Control> MakeControl(const std::string& path) const {
    tf::Settings s = settings_;
    if (!path.empty()) {
      s.osc = drake::yaml::LoadYamlFile<tf::OscParams>(path);
      if (s.osc.neutral_position.size() != 9 || s.osc.W_acceleration.rows() != 9 ||
          s.osc.W_input_regularization.rows() != 9 || s.osc.track_end_effector_orientation ||
          s.osc.cancel_gravity_compensation || !(s.osc.end_effector_acceleration > 0) ||
          !(s.osc.controller_frequency > 0)) {
        throw std::invalid_argument(
            "OSC file: neutral_position, W_accel and W_input_reg need 9 entries; "
            "track_end_effector_orientation and cancel_gravity_compensation must be false; "
            "end_effector_acceleration and controller_frequency must be positive");
      }
    }
    return std::make_unique<tf::Control>(s);
  }

  void EnsureControl(const std::string& path) {
    const auto mtime = path.empty() ? std::filesystem::file_time_type() : std::filesystem::last_write_time(path);
    if (control_ && control_path_ == path && control_mtime_ == mtime) return;
    control_ = MakeControl(path);
    control_path_ = path;
    control_mtime_ = mtime;
    period_ = 1.0 / (path.empty() ? settings_.osc.controller_frequency
                                  : drake::yaml::LoadYamlFile<tf::OscParams>(path).controller_frequency);
    next_control_ = sim_->time();
  }

  int64_t Stamp() const { return static_cast<int64_t>(std::max(sim_->time(), 1e-3) * 1e6) + 1; }

  VectorXd Tips() const {
    return LcsState().head(9);
  }

  static VectorXd Tips9(const json& j, const std::string& what) {
    if (j.is_array() && j.size() == 3 && j[0].is_array()) {
      VectorXd out(9);
      for (int i = 0; i < 3; ++i) out.segment<3>(3 * i) = Vec3FromJson(j[i], what);
      return out;
    }
    return VectorFromJson(j, 9, what);
  }

  static void Add(LcmTrajectory* traj, const std::string& name, const MatrixXd& data, const VectorXd& times) {
    LcmTrajectory::Trajectory tr;
    tr.traj_name = name;
    tr.datatypes = std::vector<std::string>(data.rows(), "double");
    tr.datapoints = data;
    tr.time_vector = times;
    traj->AddTrajectory(name, tr);
  }

  /// Waypoints [{t, fingertips: [9] or [[x,y,z] x3], forces?: [9]}], linear between them, the last held.
  dairlib::lcmt_timestamped_saved_traj WaypointMessage(const json& wps) const {
    if (!wps.is_array() || wps.empty()) throw std::invalid_argument("waypoints must be a non-empty list");
    const double t0 = sim_->time();
    const int n = static_cast<int>(wps.size());
    MatrixXd pos(9, n + 1), force(9, n + 1);
    VectorXd times(n + 1);
    for (int i = 0; i < n; ++i) {
      const double t = wps[i].value("t", 0.0);
      if (i > 0 && t <= times[i - 1] - t0) throw std::invalid_argument("waypoint times must increase");
      times[i] = t0 + t;
      pos.col(i) = Tips9(wps[i].at("fingertips"), "waypoint fingertips");
      force.col(i) = wps[i].contains("forces") ? Tips9(wps[i]["forces"], "waypoint forces") : VectorXd::Zero(9);
    }
    if (n == 1) times[0] = t0;
    times[n] = times[n - 1] + 1e3;
    pos.col(n) = pos.col(n - 1);
    force.col(n) = force.col(n - 1);
    LcmTrajectory traj;
    Add(&traj, "end_effector_position_target", pos, times);
    Add(&traj, "end_effector_force_target", force, times);
    dairlib::lcmt_timestamped_saved_traj msg;
    msg.utime = Stamp();
    msg.saved_traj = traj.GenerateLcmObject();
    return msg;
  }

  /// The simulation, with the OSC computing a command every controller period and the command held between.
  void Run(double duration) {
    if (duration < 0 || duration > 120) throw std::invalid_argument("duration must be in [0, 120] s");
    if (!control_) {
      EnsureControl("");
      control_->SetReference(message_);
    }
    auto& plant = *sim_->plant;
    const double dt = settings_.sim.dt;
    const int steps = static_cast<int>(std::round(duration / dt));
    for (int k = 0; k < steps; ++k) {
      const double t = sim_->time();
      if (t + 1e-9 >= next_control_) {
        // Waypoints stay current (the OSC drops a reference older than max_plan_age).
        if (restamp_ && t - last_restamp_ > 0.1) {
          message_.utime = Stamp();
          control_->SetReference(message_);
          last_restamp_ = t;
        }
        command_ = control_->Compute(plant.GetPositions(*sim_->plant_context, robot_),
                                     plant.GetVelocities(*sim_->plant_context, robot_), t);
        next_control_ = t + period_;
      }
      sim_->Step(command_, dt);
      if (!plant.GetPositions(*sim_->plant_context).allFinite())
        throw std::runtime_error("the simulation diverged");
      Record(command_, false);
    }
  }

  /// [tips (9), jack q (7), tip velocities (9), jack v (6)]: RobotModel::State.
  VectorXd LcsState() const {
    auto& plant = *sim_->plant;
    VectorXd jack(13);
    jack << plant.GetPositions(*sim_->plant_context, jack_), plant.GetVelocities(*sim_->plant_context, jack_);
    return robot_model_.State(plant.GetPositions(*sim_->plant_context, robot_),
                              plant.GetVelocities(*sim_->plant_context, robot_), jack);
  }

  json Summary() {
    json out = GetState(json::object());
    out.erase("q");
    out.erase("v");
    return out;
  }

  tf::Settings settings_;
  std::unique_ptr<tf::ReducedModel> reduced_;
  mutable tf::RobotModel robot_model_;
  ModelInstanceIndex robot_, jack_;
  std::unique_ptr<tf::Control> control_;
  std::string control_path_;
  std::filesystem::file_time_type control_mtime_;
  double period_ = 0.001, next_control_ = 0, last_restamp_ = -1;
  dairlib::lcmt_timestamped_saved_traj message_;
  bool restamp_ = true;
  VectorXd command_ = VectorXd::Zero(9);
};

}  // namespace

std::unique_ptr<Task> MakeJackTask() { return std::make_unique<JackTask>(); }

}  // namespace asl
