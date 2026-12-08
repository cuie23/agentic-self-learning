// SPDX-License-Identifier: Apache-2.0
//
// wuji: a Wuji hand turns a cube resting on its palm and first links by 180
// degrees of world yaw (joint-space C3).
//
// Configured as examples/wuji/wuji_LLM_sim.pmd runs the reference:
//   wuji_sim --hand=right --yaw_mpc --tip_standoff=0.005 --grasp=shelf_user_yaw0
//            --cube_drop_height=0.002
//   wuji_osc_controller --yaw_grasp --grasp=shelf_user_yaw0
//            --torque_feedforward --force_tracking=false --controller_frequency=1000
//   wuji_LLM_c3_controller --yaw_grasp --grasp=shelf_user_yaw0 --lcs_palm=tiles
//            --osqp_settings_file=examples/wuji/parameters/osqp_options_joint_c3.yaml
//            (and its defaults --lcs_cube_palm=mesh --cube_max_dx=0.02)
// The simulation is wuji_sim.cc's plant (friction 0.4, hydroelastic palm and
// filleted cube); the OSC is wuji::WujiControl in C3 tracking mode (the joint
// OSC QP, torque feedforward), stepped in lockstep; the planning model is
// WujiC3Controller's (the articulated hand's URDF link meshes, the palm
// tiles, the cube's collision mesh).
#include <cmath>
#include <filesystem>
#include <stdexcept>

#include "examples/wuji/wuji_fingertip_model.h"
#include "examples/wuji/wuji_reduced_model.h"
#include "examples/wuji/wuji_utils.h"
#include "lcm/lcm_trajectory.h"
#include "drake/geometry/proximity_properties.h"
#include "drake/geometry/query_object.h"
#include "drake/multibody/parsing/parser.h"

#include "src/task_base.h"

namespace asl {
namespace {

namespace wj = dairlib::wuji;
using dairlib::LcmTrajectory;
using drake::multibody::ModelInstanceIndex;
using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;

constexpr char kGrasp[] = "shelf_user_yaw0";
constexpr double kTipStandoff = 0.005, kCubeDrop = 0.002, kSimFriction = 0.4;

wj::Settings MakeSettings() {
  wj::Settings s = wj::YawGraspSettings("right");
  const auto spheres = wj::FingertipSpheres(s);
  s.initial_q = wj::StandoffPosture(s, spheres, kTipStandoff);
  wj::UseGrasp(kGrasp, &s);
  s.lcs_palm = "tiles";
  s.lcs_cube_palm = "mesh";
  s.lcs_cube_edge_spheres = true;
  s.controller.osqp_settings_file = "examples/wuji/parameters/osqp_options_joint_c3.yaml";
  s.controller.goal_params.fixed_target_positions.at(0) = s.initial_cube.tail<3>();
  s.osc.controller_frequency = 1000;
  return s;
}

class WujiTask final : public TaskBase {
 public:
  std::pair<Eigen::Vector3d, Eigen::Vector3d> CameraView() const override {
    return {Eigen::Vector3d(0.10, 0.24, 0.15), Eigen::Vector3d(0.0, 0.10, 0.04)};
  }

  WujiTask() : settings_(MakeSettings()) {
    object_names_ = {"cube"};
    BuildPlanningModel();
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
    auto& plant = *sim_->plant;
    return {{"task", "wuji"},
            {"sim_dt", settings_.sim.dt},
            {"position_names", plant.GetPositionNames(false, false)},
            {"velocity_names", plant.GetVelocityNames(false, false)},
            {"robot_positions", 20},
            {"object_q_start", {{"cube", 20}}},
            {"joint_lower", ToJson(VectorXd(plant.GetPositionLowerLimits().head(20)))},
            {"joint_upper", ToJson(VectorXd(plant.GetPositionUpperLimits().head(20)))},
            {"effort_limits", ToJson(VectorXd(plant.GetEffortUpperLimits()))},
            {"initial_joints", ToJson(settings_.initial_q)},
            {"initial_cube", ToJson(settings_.initial_cube)},
            {"initial_objects", {{"cube", ToJson(InitialCube())}}},
            {"fingertip_bodies", tips_},
            {"lcs_state_names", lcs_.state_names},
            {"lcs_input_names", lcs_.input_names},
            {"contact_groups", groups},
            {"actor", "the right Wuji hand's twenty joints (joint space)"}};
  }

  json Reset(const json& args) override {
    sim_ = NewSim(settings_.sim.dt);
    auto& plant = *sim_->plant;
    hand_ = wj::AddHand(sim_->plant, sim_->scene_graph, settings_.hand, "", false);
    cube_ = drake::multibody::Parser(sim_->plant).AddModels(settings_.sim.object_models.at(0)).at(0);
    SimContactProperties();
    plant.set_contact_model(drake::multibody::ContactModel::kHydroelasticWithFallback);
    sim_->Finish(hand_);
    tips_.clear();
    for (const auto b : plant.GetBodyIndices(hand_)) {
      const std::string& name = plant.get_body(b).name();
      if (name.size() > 4 && name.substr(name.size() - 4) == "_tip") tips_.push_back(name);
    }
    VectorXd q_hand = args.contains("robot_q") ? VectorFromJson(args["robot_q"], 20, "robot_q")
                                               : VectorXd(settings_.initial_q);
    VectorXd q_cube = InitialCube();
    if (args.contains("objects") && args["objects"].contains("cube"))
      q_cube = PoseFromJson(args["objects"]["cube"], "objects.cube");
    plant.SetPositions(sim_->plant_context, hand_, q_hand);
    plant.SetPositions(sim_->plant_context, cube_, q_cube);
    plant.SetVelocities(sim_->plant_context, VectorXd::Zero(plant.num_velocities()));
    if (args.contains("friction") && args["friction"].contains("cube"))
      sim_->SetFriction(plant.GetBodyByName("cube", cube_), args["friction"]["cube"].get<double>());
    if (args.contains("mass") && args["mass"].contains("cube"))
      plant.GetBodyByName("cube", cube_).SetMass(sim_->plant_context, args["mass"]["cube"].get<double>());
    ApplyPhysics(args, {{"cube", {"cube"}}});
    sim_->simulator->Initialize();
    ClearEpisode();
    control_.reset();
    command_ = VectorXd::Zero(20);
    message_ = WaypointMessage(json::array({{{"t", 0.0}, {"joints", ToJson(q_hand)}}}));
    Record(command_, true);
    StartViz(args);
    return GetState(json::object());
  }

  json GetState(const json&) override {
    RequireSim();
    auto& plant = *sim_->plant;
    const VectorXd cq = plant.GetPositions(*sim_->plant_context, cube_);
    const VectorXd cv = plant.GetVelocities(*sim_->plant_context, cube_);
    json tips = json::array();
    for (const auto& name : tips_) {
      tips.push_back({{"name", name},
                      {"position", ToJson(VectorXd(plant.EvalBodyPoseInWorld(
                                       *sim_->plant_context, plant.GetBodyByName(name, hand_)).translation()))}});
    }
    return {{"t", sim_->time()},
            {"q", ToJson(VectorXd(plant.GetPositions(*sim_->plant_context)))},
            {"v", ToJson(VectorXd(plant.GetVelocities(*sim_->plant_context)))},
            {"objects", {{"cube", {{"pose", PoseJson(cq.head<4>(), cq.tail<3>())},
                                   {"q", ToJson(cq)},
                                   {"angular_velocity", ToJson(VectorXd(cv.head<3>()))},
                                   {"linear_velocity", ToJson(VectorXd(cv.tail<3>()))}}}}},
            {"joints", {{"positions", ToJson(VectorXd(plant.GetPositions(*sim_->plant_context, hand_)))},
                        {"velocities", ToJson(VectorXd(plant.GetVelocities(*sim_->plant_context, hand_)))}}},
            {"fingertips", tips},
            {"lcs_state", ToJson(LcsState())}};
  }

  json Advance(const json& args) override {
    RequireSim();
    Run(args.value("duration", 0.0));
    return Summary();
  }

  json OscTrack(const json& args) override {
    RequireSim();
    EnsureControl(args.contains("params") ? args["params"].get<std::string>() : control_path_);
    if (args.contains("plan_id")) {
      message_ = FindPlan(args["plan_id"].get<std::string>());
    } else if (args.contains("waypoints")) {
      message_ = WaypointMessage(args["waypoints"]);
    } else {
      throw std::invalid_argument("osc.track needs plan_id or waypoints");
    }
    if (!control_->SetTrajectory(message_))
      throw std::invalid_argument("the controller refused this reference (malformed or out of joint limits)");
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
    ctl.joint_limit_constraints = false;  // the reference runs C3 with --c3_joint_limits=false
    ctl.cube_max_dx = 0.02;               // wuji_LLM_c3_controller --cube_max_dx's default
    if (args.contains("controller"))
      ctl = LoadControllerSettings(args["controller"].get<std::string>(), ctl);
    const json& t = args.at("target");
    VectorXd target = VectorXd::Zero(lcs_.n_x);
    ObjectTargets(t, lr.x0, &target);
    target.head(20) = t.contains("joints") ? VectorFromJson(t["joints"], 20, "target.joints")
                                           : VectorXd(lr.x0.head(20));
    SolveSettings s;
    s.position_constraints = ctl.position_constraints;
    s.velocity_constraints = ctl.velocity_constraints;
    s.joint_limit_constraints = ctl.joint_limit_constraints;
    s.acceleration_cost = options.ee_acceleration_cost.value_or(0);
    auto extra = ParseConstraints(lcs_, lr.n_lambda, args.value("constraints", json()));
    if (ctl.cube_max_dx >= 0) {
      const auto c = wj::CubeCenterlineConstraint(ctl.cube_max_dx, lr.x0, 24);
      extra.push_back({"cube centerline (cube_max_dx)", "state", c.row, c.lower, c.upper});
    }
    json timing;
    auto res = SolveWithLatency(lr, target, options, s, extra, &timing);
    json out = SolveSummary(lr, res, target);
    out.update(timing);
    out["plan_id"] = nullptr;
    if (res.finite) {
      LcmTrajectory traj;
      Add(&traj, "joint_position_target", res.actor_positions, res.timestamps);
      Add(&traj, "joint_velocity_target", res.actor_velocities, res.timestamps);
      Add(&traj, "joint_acceleration_target", res.actor_accelerations, res.timestamps);
      Add(&traj, "joint_torque_target", res.actor_inputs, res.timestamps);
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

  /// A point's distance to the cube and palm; or, with joints, every hand link's
  /// clearance from the cube at that hand posture (the cube where it is now).
  json SignedDistance(const json& args) override {
    RequireSim();
    auto& plant = *sim_->plant;
    if (args.contains("joints")) {
      const VectorXd q = VectorFromJson(args["joints"], 20, "joints");
      auto context = plant.CreateDefaultContext();
      context->SetTimeStateAndParametersFrom(*sim_->plant_context);
      plant.SetPositions(context.get(), hand_, q);
      // A fresh scene-graph read needs the diagram; query pairwise on a cloned root.
      auto root = sim_->diagram->CreateDefaultContext();
      root->SetTimeStateAndParametersFrom(sim_->simulator->get_context());
      auto& pc = sim_->diagram->GetMutableSubsystemContext(plant, root.get());
      plant.SetPositions(&pc, hand_, q);
      for (const auto& [instance, pose] : MeasuredPoses()) plant.SetPositions(&pc, instance, pose);
      const auto& query = plant.get_geometry_query_input_port().Eval<drake::geometry::QueryObject<double>>(pc);
      const auto& inspector = query.inspector();
      const auto cube_geoms = plant.GetCollisionGeometriesForBody(plant.GetBodyByName("cube", cube_));
      json links = json::object();
      double closest = std::numeric_limits<double>::infinity();
      for (const auto b : plant.GetBodyIndices(hand_)) {
        const auto& body = plant.get_body(b);
        double best = std::numeric_limits<double>::infinity();
        for (const auto g : plant.GetCollisionGeometriesForBody(body))
          for (const auto c : cube_geoms)
            best = std::min(best, query.ComputeSignedDistancePairClosestPoints(g, c).distance);
        if (std::isfinite(best)) {
          links[body.name()] = best;
          closest = std::min(closest, best);
        }
      }
      (void)inspector;
      return {{"links_to_cube", links}, {"closest", closest}};
    }
    const std::string wrist = settings_.hand.substr(0, 1) + "_wrist";
    return sim_->DistancesToPoint(Vec3FromJson(args.at("point"), "point"), {"cube", wrist}, MeasuredPoses());
  }

  json ValidateParams(const std::string& kind, const std::string& path) override {
    if (kind == "c3") {
      const auto o = Options(path);
      VectorXd x0 = VectorXd::Zero(lcs_.n_x);
      x0.head(20) = settings_.initial_q;
      x0.segment<7>(20) = settings_.initial_cube;
      auto lr = MakeLcs(&lcs_, x0, o, true);
      SolveSettings s;
      s.joint_limit_constraints = false;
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
  std::vector<ModelInstanceIndex> ObjectInstances() const override { return {cube_}; }
  std::vector<std::string> ObjectNames() const override { return {"cube"}; }
  double ControlLoopDelay() const override { return settings_.controller.control_loop_delay_ms / 1000.0; }

 private:
  /// The cube's start: the grasp's cube pose, dropped from 2 mm (wuji_sim.cc --cube_drop_height).
  VectorXd InitialCube() const {
    VectorXd q = settings_.initial_cube;
    q[6] += kCubeDrop;
    return q;
  }

  /// wuji_sim.cc: friction 0.4 on every hand and cube geometry; a rigid
  /// hydroelastic palm (wrist) and a compliant hydroelastic cube.
  void SimContactProperties() {
    auto& plant = *sim_->plant;
    auto& sg = *sim_->scene_graph;
    const auto& inspector = sg.model_inspector();
    const drake::multibody::CoulombFriction<double> friction(kSimFriction, kSimFriction);
    for (const auto model : {hand_, cube_})
      for (const auto body : plant.GetBodyIndices(model))
        for (const auto id : plant.GetCollisionGeometriesForBody(plant.get_body(body))) {
          auto props = *inspector.GetProximityProperties(id);
          if (props.HasProperty("material", "coulomb_friction"))
            props.UpdateProperty("material", "coulomb_friction", friction);
          else
            props.AddProperty("material", "coulomb_friction", friction);
          sg.AssignRole(*plant.get_source_id(), id, props, drake::geometry::RoleAssign::kReplace);
        }
    const auto assign = [&](drake::geometry::GeometryId id, bool rigid) {
      auto props = *inspector.GetProximityProperties(id);
      if (rigid) {
        drake::geometry::AddRigidHydroelasticProperties(&props);
      } else {
        const auto& shape = inspector.GetShape(id);
        // The filleted cube is a Convex (cube.sdf); the sphere object a Sphere.
        const auto* convex = dynamic_cast<const drake::geometry::Convex*>(&shape);
        const auto* ball = dynamic_cast<const drake::geometry::Sphere*>(&shape);
        if (!convex && !ball) throw std::logic_error("unexpected cube collision shape");
        drake::geometry::AddCompliantHydroelasticProperties(convex ? wj::kCubeSize / 8 : ball->radius() / 4,
                                                            1e6, &props);
        if (props.HasProperty("material", "hunt_crossley_dissipation"))
          props.UpdateProperty("material", "hunt_crossley_dissipation", 5.0);
        else
          props.AddProperty("material", "hunt_crossley_dissipation", 5.0);
      }
      sg.AssignRole(*plant.get_source_id(), id, props, drake::geometry::RoleAssign::kReplace);
    };
    for (const auto id : plant.GetCollisionGeometriesForBody(
             plant.GetBodyByName(settings_.hand.substr(0, 1) + "_wrist", hand_)))
      assign(id, true);
    for (const auto id : plant.GetCollisionGeometriesForBody(plant.GetBodyByName("cube", cube_)))
      assign(id, false);
  }

  /// WujiC3Controller's planning model.
  void BuildPlanningModel() {
    drake::systems::DiagramBuilder<double> builder;
    auto [plant, sg] = drake::multibody::AddMultibodyPlantSceneGraph(&builder, 0.0);
    const auto hand = wj::AddHand(&plant, &sg, settings_.hand);
    const auto cube = drake::multibody::Parser(&plant).AddModels(settings_.controller.object_models.at(0)).at(0);
    const auto palm = wj::AddLcsPalmContacts(&plant, &sg, cube, settings_);
    // Each finger's four URDF link meshes against the cube's collision mesh; the palm group,
    // the cube mesh against each palm tile.
    auto pairs = wj::HandCubeContactPairs(plant, hand, cube, settings_.hand, palm);
    plant.Finalize();
    lcs_.plant = &plant;
    lcs_.contact_groups.assign(pairs.begin(), pairs.end());
    lcs_.group_names = {"thumb_cube", "index_cube", "middle_cube", "ring_cube", "pinky_cube", "palm_cube"};
    lcs_.actor.n_ee = 20;
    lcs_.actor.num_end_effectors = 5;
    lcs_.actor.joint_space = true;
    lcs_.actor.num_objects = 1;
    lcs_.actor.base_names = {"cube"};
    // WujiC3Controller: one contact per link in each finger group, the index-pinky fingers'
    // first two links from the palm counted as one (MergeBaseFingerLinksForContactResolution);
    // the palm group (cube mesh against tiles) its closest pairs.
    if (settings_.lcs_cube_palm == "spheres") lcs_.actor.one_contact_per_object_geometry_groups = {5};
    lcs_.actor.one_contact_per_body_pair_groups = {0, 1, 2, 3, 4};
    const std::string prefix = settings_.hand.substr(0, 1) + "_";
    for (int f = 1; f < wj::kFingers; ++f) {
      const std::string base = prefix + wj::kFingerNames[f] + "_proximal";
      lcs_.actor.contact_resolution_body_alias[plant.GetBodyByName(base + "_abd").index()] =
          plant.GetBodyByName(base).index();
    }
    lcs_.actor.measurement_clock = true;
    lcs_.diagram = builder.Build();
    lcs_.diagram_context = lcs_.diagram->CreateDefaultContext();
    lcs_.context = &lcs_.diagram->GetMutableSubsystemContext(plant, lcs_.diagram_context.get());
    lcs_.Finish();
    const auto q_names = plant.GetPositionNames(false, false);
    const auto v_names = plant.GetVelocityNames(false, false);
    lcs_.state_names = q_names;
    lcs_.state_names.insert(lcs_.state_names.end(), v_names.begin(), v_names.end());
    for (int i = 0; i < 20; ++i) lcs_.input_names.push_back(q_names[i] + "_torque");
    if (lcs_.contact_groups.size() != 6) throw std::logic_error("expected six Wuji contact groups");
  }

  SamplingC3Options Options(const std::string& path) const {
    auto o = LoadC3Options(path);
    if (static_cast<int>(o.q_vector.size()) != lcs_.n_x || static_cast<int>(o.r_vector.size()) != lcs_.n_u)
      throw std::invalid_argument("q_vector needs 53 entries and r_vector 20 (see lcs.make's names)");
    if (!o.end_effector_workspace_limits.empty())
      throw std::invalid_argument("end_effector_workspace_limits do not apply to the joint-space hand; "
                                  "use constraints on joint names instead");
    if (o.planar_demo) throw std::invalid_argument("planar_demo is not supported for the hand");
    return o;
  }

  std::unique_ptr<wj::WujiControl> MakeControl(const std::string& path) const {
    wj::Settings s = settings_;
    if (!path.empty()) {
      s.osc = wj::Load<wj::OscParams>(path);
      if (!(s.osc.controller_frequency > 0))
        throw std::invalid_argument("OSC file: controller_frequency must be positive");
    }
    auto control = std::make_unique<wj::WujiControl>(s, false);
    control->SetMode(true);
    control->set_torque_feedforward(true, 0);
    return control;
  }

  void EnsureControl(const std::string& path) {
    const auto mtime = path.empty() ? std::filesystem::file_time_type() : std::filesystem::last_write_time(path);
    if (control_ && control_path_ == path && control_mtime_ == mtime) return;
    control_ = MakeControl(path);
    control_path_ = path;
    control_mtime_ = mtime;
    period_ = 1.0 / (path.empty() ? settings_.osc.controller_frequency
                                  : wj::Load<wj::OscParams>(path).controller_frequency);
    next_control_ = sim_->time();
    control_->SetTrajectory(message_);
  }

  int64_t Stamp() const { return static_cast<int64_t>(std::max(sim_->time(), 1e-3) * 1e6) + 1; }

  static void Add(LcmTrajectory* traj, const std::string& name, const MatrixXd& data, const VectorXd& times) {
    LcmTrajectory::Trajectory tr;
    tr.traj_name = name;
    tr.datatypes = std::vector<std::string>(data.rows(), "double");
    tr.datapoints = data;
    tr.time_vector = times;
    traj->AddTrajectory(name, tr);
  }

  /// Waypoints [{t, joints: [20], torques?: [20]}]: linear in joint space, the last held.
  dairlib::lcmt_timestamped_saved_traj WaypointMessage(const json& wps) const {
    if (!wps.is_array() || wps.empty()) throw std::invalid_argument("waypoints must be a non-empty list");
    const double t0 = sim_->time();
    const int n = static_cast<int>(wps.size());
    MatrixXd q(20, n + 1), torque(20, n + 1), v = MatrixXd::Zero(20, n + 1);
    VectorXd times(n + 1);
    const VectorXd lower = sim_->plant->GetPositionLowerLimits().head(20);
    const VectorXd upper = sim_->plant->GetPositionUpperLimits().head(20);
    for (int i = 0; i < n; ++i) {
      const double t = wps[i].value("t", 0.0);
      if (i > 0 && t <= times[i - 1] - t0) throw std::invalid_argument("waypoint times must increase");
      times[i] = t0 + t;
      q.col(i) = VectorFromJson(wps[i].at("joints"), 20, "waypoint joints");
      if ((q.col(i).array() < lower.array() - 1e-6).any() || (q.col(i).array() > upper.array() + 1e-6).any())
        throw std::invalid_argument("waypoint " + std::to_string(i) + " is outside the joint limits (scene.describe)");
      torque.col(i) = wps[i].contains("torques") ? VectorFromJson(wps[i]["torques"], 20, "waypoint torques")
                                                 : VectorXd::Zero(20);
    }
    if (n == 1) times[0] = t0;
    times[n] = times[n - 1] + 1e3;
    q.col(n) = q.col(n - 1);
    torque.col(n) = torque.col(n - 1);
    for (int i = 0; i + 1 < n; ++i) v.col(i) = (q.col(i + 1) - q.col(i)) / (times[i + 1] - times[i]);
    LcmTrajectory traj;
    Add(&traj, "joint_position_target", q, times);
    Add(&traj, "joint_velocity_target", v, times);
    if (std::any_of(wps.begin(), wps.end(), [](const json& w) { return w.contains("torques"); }))
      Add(&traj, "joint_torque_target", torque, times);
    dairlib::lcmt_timestamped_saved_traj msg;
    msg.utime = Stamp();
    msg.saved_traj = traj.GenerateLcmObject();
    return msg;
  }

  void Run(double duration) {
    if (duration < 0 || duration > 120) throw std::invalid_argument("duration must be in [0, 120] s");
    if (!control_) EnsureControl("");
    auto& plant = *sim_->plant;
    const double dt = settings_.sim.dt;
    const VectorXd limits = plant.GetEffortUpperLimits();
    const int steps = static_cast<int>(std::round(duration / dt));
    for (int k = 0; k < steps; ++k) {
      const double t = sim_->time();
      if (t + 1e-9 >= next_control_) {
        VectorXd cube(13);
        cube << plant.GetPositions(*sim_->plant_context, cube_), plant.GetVelocities(*sim_->plant_context, cube_);
        command_ = control_->Compute(plant.GetPositions(*sim_->plant_context, hand_),
                                     plant.GetVelocities(*sim_->plant_context, hand_), cube, t)
                       .cwiseMax(-limits)
                       .cwiseMin(limits);
        next_control_ = t + period_;
      }
      sim_->Step(command_, dt);
      if (!plant.GetPositions(*sim_->plant_context).allFinite())
        throw std::runtime_error("the simulation diverged");
      Record(command_, false);
    }
  }

  /// [hand q (20), cube q (7), hand v (20), cube v (6)]: the joint-space planning state.
  VectorXd LcsState() const {
    auto& plant = *sim_->plant;
    VectorXd x(53);
    x << plant.GetPositions(*sim_->plant_context, hand_), plant.GetPositions(*sim_->plant_context, cube_),
        plant.GetVelocities(*sim_->plant_context, hand_), plant.GetVelocities(*sim_->plant_context, cube_);
    return x;
  }

  json Summary() {
    json out = GetState(json::object());
    out.erase("q");
    out.erase("v");
    return out;
  }

  wj::Settings settings_;
  ModelInstanceIndex hand_, cube_;
  std::vector<std::string> tips_;
  std::unique_ptr<wj::WujiControl> control_;
  std::string control_path_;
  std::filesystem::file_time_type control_mtime_;
  double period_ = 0.001, next_control_ = 0;
  dairlib::lcmt_timestamped_saved_traj message_;
  VectorXd command_ = VectorXd::Zero(20);
};

}  // namespace

std::unique_ptr<Task> MakeWujiTask() { return std::make_unique<WujiTask>(); }

}  // namespace asl
