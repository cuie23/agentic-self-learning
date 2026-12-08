// SPDX-License-Identifier: Apache-2.0
// One task's simulation and controllers, behind the tool methods the server
// dispatches. Every method takes and returns JSON; errors are thrown as
// std::exception and reported to the caller.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "drake/geometry/meshcat.h"

#include "src/c3_pipeline.h"
#include "src/json_util.h"

namespace asl {

/// The recorded episode: plant state at a fixed rate, plus contacts.
struct Tape {
  double every_s = 0.01;
  double next_t = 0;
  std::vector<double> t;
  std::vector<Eigen::VectorXd> q, v, u, body_q, body_qd;
  json contacts = json::array();  ///< One entry per record: {"t", "pairs": [...]}
  void Clear() {
    next_t = 0;
    t.clear();
    q.clear();
    v.clear();
    u.clear();
    body_q.clear();
    body_qd.clear();
    contacts = json::array();
  }
};

/// Writes a C-order float64 .npy file.
void WriteNpy(const std::string& path, const std::vector<Eigen::VectorXd>& rows);
void WriteNpy(const std::string& path, const std::vector<double>& values);

class Task {
 public:
  virtual ~Task() = default;
  virtual json Describe() = 0;
  virtual json Reset(const json& args) = 0;
  virtual json GetState(const json& args) = 0;
  virtual json Advance(const json& args) = 0;
  virtual json OscTrack(const json& args) = 0;
  virtual json LcsMake(const json& args) = 0;
  virtual json C3Solve(const json& args) = 0;
  virtual json SignedDistance(const json& args) = 0;
  virtual json Contacts(const json& args) = 0;
  virtual json DumpTape(const json& args) = 0;
  /// Loads a parameter file of the named kind and reports what is wrong with it.
  virtual json ValidateParams(const std::string& kind, const std::string& path) = 0;
  /// A state reply as the policy receives it: each object's pose with this episode's
  /// measurement noise (SetPoseNoise), velocities untouched. Unchanged without noise.
  virtual json Measure(json state) const = 0;
  /// Gaussian object pose noise on the measurement the policy and C3 receive, never on the
  /// simulation (dairlib's ObjectPoseNoise): {position_std (m), orientation_std_deg, seed},
  /// or null for none. Set before each reset.
  void SetPoseNoise(const json& args) {
    pose_noise_ = PoseNoise();
    if (args.is_null() || args.empty()) return;
    pose_noise_.on = true;
    pose_noise_.position_std = args.at("position_std").get<double>();
    pose_noise_.angle_std = args.at("orientation_std_deg").get<double>() * 3.14159265358979323846 / 180.0;
    pose_noise_.seed = args.value("seed", 0u);
    if (!(pose_noise_.position_std >= 0 && pose_noise_.angle_std >= 0))
      throw std::invalid_argument("pose_noise standard deviations must be non-negative");
  }
  /// Draw every episode to this Meshcat from now on.
  void EnableMeshcat(std::shared_ptr<drake::geometry::Meshcat> meshcat) { meshcat_ = std::move(meshcat); }
  /// How long a C3 solve takes in simulated time: "measured" (its wall-clock time, as on the
  /// robot), "off" (none: the simulation waits), or a fixed number of seconds.
  void SetC3Latency(const std::string& mode) {
    if (mode == "measured" || mode == "off") {
      latency_mode_ = mode;
    } else {
      latency_fixed_ = std::stod(mode);
      if (!(latency_fixed_ >= 0 && latency_fixed_ < 1)) throw std::invalid_argument("--c3-latency seconds must be in [0, 1)");
      latency_mode_ = "fixed";
    }
  }

 protected:
  std::shared_ptr<drake::geometry::Meshcat> meshcat_;
  std::string latency_mode_ = "measured";
  double latency_fixed_ = 0;
  struct PoseNoise {
    bool on = false;
    double position_std = 0, angle_std = 0;
    uint32_t seed = 0;
  } pose_noise_;
};

std::unique_ptr<Task> MakeBlockRampTask();
std::unique_ptr<Task> MakeJackTask();
std::unique_ptr<Task> MakeWujiTask();

}  // namespace asl
