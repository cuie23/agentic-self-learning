// SPDX-License-Identifier: Apache-2.0
// JSON <-> Eigen helpers for the controller server's line protocol.
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "third_party/nlohmann/json.hpp"

namespace asl {

using json = nlohmann::json;

inline json ToJson(const Eigen::VectorXd& v) {
  json out = json::array();
  for (int i = 0; i < v.size(); ++i) out.push_back(v[i]);
  return out;
}

inline json ToJson(const Eigen::MatrixXd& m) {
  json out = json::array();
  for (int r = 0; r < m.rows(); ++r) {
    json row = json::array();
    for (int c = 0; c < m.cols(); ++c) row.push_back(m(r, c));
    out.push_back(row);
  }
  return out;
}

inline json ToJson(const std::vector<Eigen::VectorXd>& vs) {
  json out = json::array();
  for (const auto& v : vs) out.push_back(ToJson(v));
  return out;
}

inline Eigen::VectorXd VectorFromJson(const json& j, int expected = -1,
                                      const std::string& what = "vector") {
  if (!j.is_array()) throw std::invalid_argument(what + " must be a list of numbers");
  Eigen::VectorXd v(j.size());
  for (size_t i = 0; i < j.size(); ++i) {
    if (!j[i].is_number()) throw std::invalid_argument(what + " must be a list of numbers");
    v[i] = j[i].get<double>();
  }
  if (expected >= 0 && v.size() != expected) {
    throw std::invalid_argument(what + " must have " + std::to_string(expected) +
                                " entries, got " + std::to_string(v.size()));
  }
  if (!v.allFinite()) throw std::invalid_argument(what + " has a non-finite entry");
  return v;
}

/// A pose as the tools write it: {"position": {x,y,z}, "rotation": {w,x,y,z}}.
inline json PoseJson(const Eigen::Vector4d& wxyz, const Eigen::Vector3d& xyz) {
  return {{"position", {{"x", xyz[0]}, {"y", xyz[1]}, {"z", xyz[2]}}},
          {"rotation", {{"w", wxyz[0]}, {"x", wxyz[1]}, {"y", wxyz[2]}, {"z", wxyz[3]}}}};
}

inline Eigen::Vector3d Vec3FromJson(const json& j, const std::string& what) {
  if (j.is_object()) {
    return Eigen::Vector3d(j.at("x").get<double>(), j.at("y").get<double>(),
                           j.at("z").get<double>());
  }
  return VectorFromJson(j, 3, what);
}

/// Accepts a pose object, or [qw,qx,qy,qz,x,y,z] (Drake's floating-body order).
inline Eigen::VectorXd PoseFromJson(const json& j, const std::string& what) {
  Eigen::VectorXd q(7);
  if (j.is_object()) {
    const auto& r = j.at("rotation");
    q << r.at("w").get<double>(), r.at("x").get<double>(), r.at("y").get<double>(),
        r.at("z").get<double>(), 0, 0, 0;
    q.tail<3>() = Vec3FromJson(j.at("position"), what + ".position");
  } else {
    q = VectorFromJson(j, 7, what);
  }
  const double n = q.head<4>().norm();
  if (!(n > 1e-9)) throw std::invalid_argument(what + " has a zero quaternion");
  q.head<4>() /= n;
  return q;
}

}  // namespace asl
