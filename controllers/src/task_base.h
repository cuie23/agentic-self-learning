// SPDX-License-Identifier: Apache-2.0
// What every task shares: the simulation core, the planning model, the tape,
// and the stores for linearizations and plans the tools hand out by id.
#pragma once

#include <chrono>
#include <cmath>
#include <random>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "dairlib/lcmt_timestamped_saved_traj.hpp"
#include "drake/common/yaml/yaml_io.h"
#include "drake/math/roll_pitch_yaw.h"

#include "src/c3_pipeline.h"
#include "src/sim_util.h"
#include "src/task.h"

namespace asl {

/// Settings around a solve that C3Options does not hold (the reference sets
/// them in code or in its controller parameter files).
struct C3ControllerSettings {
  bool position_constraints{true};
  bool velocity_constraints{true};
  bool joint_limit_constraints{true};
  /// block_ramp only: lean the flange away from the cube.
  bool tilt_ee_away_from_object{false};
  double max_tilt_angle_deg{10};
  std::vector<double> tilt_ee_radius_limits{0.35, 0.65};
  /// wuji only: keep the cube centre within this (m) of the palm centreline, world x = 0
  /// (wuji::CubeCenterlineConstraint); negative: no such constraint.
  double cube_max_dx{-1};
  template <typename Archive>
  void Serialize(Archive* a) {
    a->Visit(DRAKE_NVP(position_constraints));
    a->Visit(DRAKE_NVP(velocity_constraints));
    a->Visit(DRAKE_NVP(joint_limit_constraints));
    a->Visit(DRAKE_NVP(tilt_ee_away_from_object));
    a->Visit(DRAKE_NVP(max_tilt_angle_deg));
    a->Visit(DRAKE_NVP(tilt_ee_radius_limits));
    a->Visit(DRAKE_NVP(cube_max_dx));
  }
};

/// A controller settings file: fields it leaves out keep their defaults; unknown fields are refused.
inline C3ControllerSettings LoadControllerSettings(const std::string& path, C3ControllerSettings defaults) {
  return drake::yaml::LoadYamlFile<C3ControllerSettings>(path, std::nullopt, defaults);
}

class TaskBase : public Task {
 public:
  json Contacts(const json&) override {
    RequireSim();
    return sim_->ContactPairs();
  }

  json Measure(json state) const override {
    if (!pose_noise_.on || !sim_) return state;
    const auto& plant = *sim_->plant;
    const double t = state.contains("t") ? state["t"].get<double>() : sim_->time();
    const auto names = ObjectNames();
    const auto instances = ObjectInstances();
    for (size_t k = 0; k < instances.size(); ++k) {
      const Eigen::VectorXd measured =
          NoisyPose(plant.GetPositions(*sim_->plant_context, instances[k]), static_cast<int>(k), t);
      if (state.contains("objects") && state["objects"].contains(names[k])) {
        auto& o = state["objects"][names[k]];
        o["q"] = ToJson(measured);
        o["pose"] = PoseJson(measured.head<4>(), measured.tail<3>());
      }
      if (state.contains("q") && state["q"].is_array()) {
        const int start = plant.GetUniqueFloatingBaseBodyOrThrow(instances[k]).floating_positions_start();
        for (int i = 0; i < 7; ++i) state["q"][start + i] = measured[i];
      }
      if (state.contains("lcs_state") && state["lcs_state"].is_array()) {
        const int start = lcs_.actor.n_ee + 7 * static_cast<int>(k);
        for (int i = 0; i < 7; ++i) state["lcs_state"][start + i] = measured[i];
      }
    }
    return state;
  }

  json DumpTape(const json& args) override {
    RequireSim();
    const std::string dir = args.at("dir").get<std::string>();
    std::filesystem::create_directories(dir);
    if (recording_ && sim_->visualizer && args.contains("replay")) {
      // The episode as a standalone page: the scene and its animation, scrubbable.
      sim_->visualizer->StopRecording();
      sim_->visualizer->PublishRecording();
      std::ofstream(args["replay"].get<std::string>()) << meshcat_->StaticHtml();
      recording_ = false;
    }
    WriteNpy(dir + "/t.npy", tape_.t);
    WriteNpy(dir + "/q.npy", tape_.q);
    WriteNpy(dir + "/v.npy", tape_.v);
    WriteNpy(dir + "/u.npy", tape_.u);
    WriteNpy(dir + "/body_q.npy", tape_.body_q);
    WriteNpy(dir + "/body_qd.npy", tape_.body_qd);
    std::ofstream(dir + "/contacts.json") << tape_.contacts.dump();
    json meta = Describe();
    meta["bodies"] = sim_->BodyTable();
    meta["record_every_s"] = tape_.every_s;
    std::ofstream(dir + "/meta.json") << meta.dump(1);
    return {{"records", tape_.t.size()}, {"dir", dir}};
  }

 protected:
  /// A simulation core for a new episode, drawn to the Meshcat when there is one.
  std::unique_ptr<SimCore> NewSim(double dt) {
    auto sim = std::make_unique<SimCore>(dt);
    sim->meshcat = meshcat_;
    return sim;
  }

  /// After reset: the goal markers ({"goal_markers": [{name, pose, size}]}), and, with
  /// "record_replay", a recording of the episode for tape.dump's replay page.
  /// Where the viewer's camera starts: [camera position, target], world frame.
  virtual std::pair<Eigen::Vector3d, Eigen::Vector3d> CameraView() const {
    return {Eigen::Vector3d(1.0, 0.0, 0.6), Eigen::Vector3d(0.4, 0.0, 0.0)};
  }

  void StartViz(const json& args) {
    if (!meshcat_ || !sim_->visualizer) return;
    if (!camera_set_) {
      const auto [eye, target] = CameraView();
      meshcat_->SetCameraPose(eye, target);
      camera_set_ = true;
    }
    meshcat_->Delete("goal");
    for (const auto& m : args.value("goal_markers", json::array())) {
      const std::string path = "goal/" + m.at("name").get<std::string>();
      const Eigen::VectorXd q = PoseFromJson(m.at("pose"), "goal marker");
      const Eigen::Vector3d size = m.contains("size") ? Vec3FromJson(m["size"], "size") : Eigen::Vector3d(0.04, 0.04, 0.04);
      const drake::math::RigidTransformd X(Eigen::Quaterniond(q[0], q[1], q[2], q[3]), q.tail<3>());
      meshcat_->SetObject(path + "/box", drake::geometry::Box(size), drake::geometry::Rgba(0.1, 0.8, 0.2, 0.3));
      const double len = 0.75 * size.maxCoeff(), w = 0.04 * len;
      const std::array<drake::geometry::Rgba, 3> colors{drake::geometry::Rgba(1, 0, 0, 0.8),
                                                         drake::geometry::Rgba(0, 1, 0, 0.8),
                                                         drake::geometry::Rgba(0, 0, 1, 0.8)};
      for (int axis = 0; axis < 3; ++axis) {
        Eigen::Vector3d dims = Eigen::Vector3d::Constant(w);
        dims[axis] = len;
        Eigen::Vector3d offset = Eigen::Vector3d::Zero();
        offset[axis] = len / 2;
        const std::string a = path + "/axis_" + "xyz"[axis];
        meshcat_->SetObject(a, drake::geometry::Box(dims), colors[axis]);
        meshcat_->SetTransform(a, drake::math::RigidTransformd(offset));
      }
      meshcat_->SetTransform(path, X);
    }
    recording_ = args.value("record_replay", false);
    if (recording_) sim_->visualizer->StartRecording();
  }

  void RequireSim() const {
    if (!sim_) throw std::runtime_error("call reset first");
  }

  void Record(const Eigen::VectorXd& command, bool force) {
    const double t = sim_->time();
    if (!force && t + 1e-9 < tape_.next_t) return;
    tape_.t.push_back(t);
    tape_.q.push_back(sim_->plant->GetPositions(*sim_->plant_context));
    tape_.v.push_back(sim_->plant->GetVelocities(*sim_->plant_context));
    tape_.u.push_back(command);
    tape_.body_q.push_back(sim_->BodyPosesXyzw());
    tape_.body_qd.push_back(sim_->BodyVelocities());
    tape_.contacts.push_back({{"t", t}, {"pairs", sim_->ContactPairs()}});
    tape_.next_t = t + tape_.every_s;
  }

  /// reset's physical draws: {"mass_scale": {object: s}, "friction_scale": {object: s}}, applied to
  /// every body of the object (its model's own values times s).
  void ApplyPhysics(const json& args, const std::map<std::string, std::vector<std::string>>& bodies) {
    auto& plant = *sim_->plant;
    for (const auto& [object, names] : bodies) {
      if (args.contains("mass_scale") && args["mass_scale"].contains(object)) {
        const double s = args["mass_scale"][object].get<double>();
        if (!(s > 0.2 && s < 5)) throw std::invalid_argument("mass scale must be in (0.2, 5)");
        for (const auto& n : names) {
          const auto& body = plant.GetBodyByName(n);
          body.SetMass(sim_->plant_context, body.default_mass() * s);
        }
      }
      if (args.contains("friction_scale") && args["friction_scale"].contains(object)) {
        for (const auto& n : names) sim_->ScaleFriction(plant.GetBodyByName(n), args["friction_scale"][object].get<double>());
      }
    }
  }

  /// Run the simulation on for `duration` s with the OSC's current target.
  virtual void Simulate(double duration) = 0;
  /// The measured planning state now.
  virtual Eigen::VectorXd MeasuredLcsState() const = 0;
  /// The objects, in the planning state's order (and their names in state replies).
  virtual std::vector<drake::multibody::ModelInstanceIndex> ObjectInstances() const = 0;
  virtual std::vector<std::string> ObjectNames() const = 0;

  /// ObjectPoseNoise::Calc: position noise, then a small roll-pitch-yaw rotation composed
  /// onto the quaternion. Independent per object and per measurement time, and the same for
  /// repeated reads at one time (dairlib seeds by the message's utime).
  Eigen::VectorXd NoisyPose(const Eigen::VectorXd& q7, int k, double t) const {
    Eigen::VectorXd p = q7;
    const Eigen::Quaterniond q(p[0], p[1], p[2], p[3]);
    if (!pose_noise_.on || !q.coeffs().allFinite() || q.norm() < 1e-12) return p;
    const auto stamp = static_cast<uint64_t>(std::llround(t * 1e6));
    std::seed_seq seeds{pose_noise_.seed, static_cast<uint32_t>(k), static_cast<uint32_t>(stamp),
                        static_cast<uint32_t>(stamp >> 32)};
    std::mt19937 generator(seeds);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (int i = 4; i < 7; ++i) p[i] += pose_noise_.position_std * normal(generator);
    const double roll = pose_noise_.angle_std * normal(generator);
    const double pitch = pose_noise_.angle_std * normal(generator);
    const double yaw = pose_noise_.angle_std * normal(generator);
    const Eigen::Quaterniond m =
        (drake::math::RollPitchYawd(roll, pitch, yaw).ToQuaternion() * q.normalized()).normalized();
    p[0] = m.w(); p[1] = m.x(); p[2] = m.y(); p[3] = m.z();
    return p;
  }

  /// Each object at its measured pose (with this episode's noise), for queries on the scene.
  SimCore::InstancePoses MeasuredPoses() const {
    SimCore::InstancePoses out;
    const auto instances = ObjectInstances();
    for (size_t k = 0; k < instances.size(); ++k) {
      out.emplace_back(instances[k], NoisyPose(sim_->plant->GetPositions(*sim_->plant_context, instances[k]),
                                               static_cast<int>(k), sim_->time()));
    }
    return out;
  }

  /// MeasuredLcsState as the controller receives it: object poses with the measurement noise.
  Eigen::VectorXd NoisyLcsState() const {
    Eigen::VectorXd x = MeasuredLcsState();
    if (!pose_noise_.on) return x;
    const auto instances = ObjectInstances();
    for (size_t k = 0; k < instances.size(); ++k) {
      const int start = lcs_.actor.n_ee + 7 * static_cast<int>(k);
      x.segment<7>(start) = NoisyPose(x.segment<7>(start), static_cast<int>(k), sim_->time());
    }
    return x;
  }
  /// The reference controller's control_loop_delay_ms, in seconds (added to every solve's latency).
  virtual double ControlLoopDelay() const { return 0; }

  /// lcs.make: from the measurement, or (use_predicted_x0_c3) the previous plan's prediction of
  /// where the actor will be when this plan starts; timed, for the solve's latency.
  json MakeLcsTool(const SamplingC3Options& options, const json& args) {
    const bool pose = PhaseFromArgs(args);
    Eigen::VectorXd x;
    bool predicted = false;
    if (args.contains("state")) {
      x = VectorFromJson(args["state"], lcs_.n_x, "state");
    } else {
      x = NoisyLcsState();
      // A plan that is stale (tracked long ago) predicts nothing about the next one.
      const bool fresh = prediction_.planned_at >= 0 && sim_->time() - prediction_.planned_at < 0.5;
      if (latency_mode_ != "off" && options.use_predicted_x0_c3 && fresh) {
        x = PredictPlanStart(lcs_, options, x, &prediction_);
        predicted = true;
      }
    }
    const double t0 = sim_->time();
    const auto start = std::chrono::steady_clock::now();
    auto result = MakeLcs(&lcs_, x, options, pose);
    result.make_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    result.t0 = t0;
    json out = StoreLcs(std::move(result), pose ? "pose" : "position");
    out["predicted_x0"] = predicted;
    return out;
  }

  /// c3.solve, as the robot runs it: the solve takes its time (lcs.make's and its own, measured,
  /// or fixed), during which the simulation runs on with the previous target; the plan is timed
  /// from the state it was made from, offset by the filtered solve time (LLMC3Controller).
  C3Result SolveWithLatency(const LcsResult& lr, const Eigen::VectorXd& target, const SamplingC3Options& options,
                            SolveSettings settings, const std::vector<LinearConstraint>& extra, json* out) {
    settings.assumed_solve_time = latency_mode_ == "off" ? 0 : prediction_.filtered_solve_time;
    const auto start = std::chrono::steady_clock::now();
    auto res = SolveC3(&lcs_, lr, target, options, qp_options_, settings, extra,
                       last_inputs_.empty() ? nullptr : &last_inputs_, lr.t0);
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    double latency = 0;
    if (latency_mode_ != "off") {
      latency = latency_mode_ == "fixed" ? latency_fixed_ : lr.make_s + wall + ControlLoopDelay();
      if (lcs_.actor.joint_space) UpdateSolveTime(lcs_, options, latency, &prediction_);
      RecordPlan(lcs_, res, lr.t0, &prediction_);
      if (!lcs_.actor.joint_space) UpdateSolveTime(lcs_, options, latency, &prediction_);
      const double ready = lr.t0 + latency;
      if (ready > sim_->time() + 1e-9) Simulate(ready - sim_->time());
    }
    if (res.finite) last_inputs_ = res.u_sol;
    (*out)["latency_s"] = latency;
    (*out)["filtered_solve_time_s"] = prediction_.filtered_solve_time;
    (*out)["t"] = sim_->time();
    return res;
  }

  void ClearEpisode() {
    prediction_.Clear();
    tape_.Clear();
    plans_.clear();
    lcss_.clear();
    last_inputs_.clear();
  }

  json StoreLcs(LcsResult result, const std::string& phase) {
    const std::string id = "lcs_" + std::to_string(++lcs_counter_);
    json out = {{"lcs_id", id},
                {"N", result.lcs.N()},
                {"dt", result.lcs.dt()},
                {"phase", phase},
                {"n_x", lcs_.n_x},
                {"n_u", lcs_.n_u},
                {"n_lambda", result.n_lambda},
                {"state_names", lcs_.state_names},
                {"input_names", lcs_.input_names},
                {"x0", ToJson(result.x0)}};
    // The resolved contact pairs exist only to build the LCS; the policy never sees them.
    lcss_[id] = std::move(result);
    Trim(&lcss_, 16);
    return out;
  }

  const LcsResult& FindLcs(const json& args) const {
    const auto it = lcss_.find(args.at("lcs_id").get<std::string>());
    if (it == lcss_.end()) throw std::invalid_argument("no LCS " + args["lcs_id"].dump() + " (they expire)");
    return it->second;
  }

  std::string StorePlan(const dairlib::lcmt_timestamped_saved_traj& msg) {
    const std::string id = "plan_" + std::to_string(++plan_counter_);
    plans_[id] = msg;
    Trim(&plans_, 16);
    return id;
  }

  const dairlib::lcmt_timestamped_saved_traj& FindPlan(const std::string& id) const {
    const auto it = plans_.find(id);
    if (it == plans_.end()) throw std::invalid_argument("no plan " + id + " (they expire)");
    return it->second;
  }

  static bool PhaseFromArgs(const json& args) {
    const std::string phase = args.value("phase", "pose");
    if (phase == "position") return false;
    if (phase != "pose") throw std::invalid_argument("phase must be 'pose' or 'position'");
    return true;
  }

  /// Object poses from a target, into a planning-state vector (objects after the actor block).
  void ObjectTargets(const json& t, const Eigen::VectorXd& x0, Eigen::VectorXd* target) const {
    if (!t.contains("objects")) throw std::invalid_argument("target needs objects: {name: pose}");
    for (int i = 0; i < lcs_.actor.num_objects; ++i) {
      const std::string& name = object_names_.at(i);
      const int o = lcs_.actor.n_ee + 7 * i;
      target->segment(o, 7) = t["objects"].contains(name)
                                  ? PoseFromJson(t["objects"][name], "target.objects." + name)
                                  : Eigen::VectorXd(x0.segment(o, 7));
    }
  }

  /// What c3.solve reports, for any task.
  json SolveSummary(const LcsResult& lr, const C3Result& res, const Eigen::VectorXd& target) const {
    const int N = static_cast<int>(res.x_sol.size());
    const int n_ee = lcs_.actor.n_ee;
    json actor_plan = json::array();
    for (int i = 0; i < N; ++i) actor_plan.push_back(ToJson(Eigen::VectorXd(res.x_sol[i].head(n_ee))));
    // Per contact group, the largest planned force on any of its contacts (not which pairs).
    json forces = json::object();
    for (const auto& g : lcs_.group_names) forces[g] = 0.0;
    const auto dirs = lr.factory_options.ResolveNumFrictionDirections();
    int offset = 0;
    for (size_t c = 0; c < lr.pairs.size(); ++c) {
      const int rays = lr.factory_options.contact_model == "anitescu" ? 2 * dirs.at(c) : 1;
      double peak = 0;
      for (int i = 0; i < N && offset + rays <= res.lambda_sol[i].size(); ++i) {
        peak = std::max(peak, res.lambda_sol[i].segment(offset, rays).sum());
      }
      const std::string group = lcs_.group_names.at(lr.pair_groups.at(c));
      forces[group] = std::max(forces.value(group, 0.0), peak);
      offset += rays;
    }
    json objects = json::object();
    const Eigen::VectorXd& xt = res.x_terminal;
    for (int i = 0; i < lcs_.actor.num_objects; ++i) {
      const int o = n_ee + 7 * i;
      Eigen::Quaterniond qt(xt[o], xt[o + 1], xt[o + 2], xt[o + 3]);
      Eigen::Quaterniond qg(target[o], target[o + 1], target[o + 2], target[o + 3]);
      objects[object_names_.at(i)] = {
          {"predicted_pose_at_horizon",
           PoseJson(Eigen::Vector4d(xt.segment<4>(o).normalized()), xt.segment<3>(o + 4))},
          {"predicted_position_error_at_horizon", (xt.segment<3>(o + 4) - target.segment<3>(o + 4)).norm()},
          {"predicted_angle_error_at_horizon", qt.normalized().angularDistance(qg.normalized())}};
    }
    return {{"finite", res.finite},
            {"solve_ms", res.solve_ms},
            {"N", N},
            {"dt", res.dt},
            {"start_time", res.timestamps.size() ? res.timestamps[0] : 0.0},
            {"actor_plan", actor_plan},
            {"objects", objects},
            {"planned_contact_forces", forces},
            {"constraints", res.active_constraints.size()}};
  }

  template <typename Map>
  static void Trim(Map* m, size_t keep) {
    while (m->size() > keep) {
      auto oldest = m->begin();
      for (auto it = m->begin(); it != m->end(); ++it) {
        if (std::stoi(it->first.substr(it->first.find('_') + 1)) <
            std::stoi(oldest->first.substr(oldest->first.find('_') + 1))) {
          oldest = it;
        }
      }
      m->erase(oldest);
    }
  }

  std::unique_ptr<SimCore> sim_;
  LcsModel lcs_;
  std::vector<std::string> object_names_;
  drake::solvers::SolverOptions qp_options_;
  Tape tape_;
  std::map<std::string, LcsResult> lcss_;
  std::map<std::string, dairlib::lcmt_timestamped_saved_traj> plans_;
  std::vector<Eigen::VectorXd> last_inputs_;
  int lcs_counter_ = 0, plan_counter_ = 0;
  bool recording_ = false;
  bool camera_set_ = false;
  PlanPrediction prediction_;
};

}  // namespace asl
