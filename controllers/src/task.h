// SPDX-License-Identifier: Apache-2.0
// One task's simulation and controllers, behind the tool methods the server
// dispatches. Every method takes and returns JSON; errors are thrown as
// std::exception and reported to the caller.
#pragma once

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
  /// Draw every episode to this Meshcat from now on.
  void EnableMeshcat(std::shared_ptr<drake::geometry::Meshcat> meshcat) { meshcat_ = std::move(meshcat); }

 protected:
  std::shared_ptr<drake::geometry::Meshcat> meshcat_;
};

std::unique_ptr<Task> MakeBlockRampTask();
std::unique_ptr<Task> MakeJackTask();
std::unique_ptr<Task> MakeWujiTask();

}  // namespace asl
