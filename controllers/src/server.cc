// SPDX-License-Identifier: Apache-2.0
//
// asl_c3_server: one task's simulation and controllers behind a JSON-lines
// protocol on stdin/stdout.
//
//   request:  {"id": 7, "method": "c3.solve", "args": {...}}
//   response: {"id": 7, "ok": true, "result": {...}}
//             {"id": 7, "ok": false, "error": "..."}
//
// The simulation advances only inside a method that says so (osc.track,
// sim.advance), so a run is the same however long each call takes.
//
//   asl_c3_server --task block_ramp
//   asl_c3_server --task block_ramp --validate c3 /abs/path/c3_options.yaml
//   asl_c3_server --task block_ramp --c3-latency measured   (default; or off, or seconds)
//   asl_c3_server --task block_ramp --meshcat     (draws the episode to a Meshcat on localhost;
//                                                  the ready message carries its URL)
//
// Run it from a dairlib checkout: dairlib resolves its models and parameter
// files from there.
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>

#include "drake/geometry/meshcat.h"

#include "src/json_util.h"
#include "src/task.h"

namespace {

std::unique_ptr<asl::Task> Make(const std::string& name) {
  if (name == "block_ramp") return asl::MakeBlockRampTask();
  if (name == "jack") return asl::MakeJackTask();
  if (name == "wuji") return asl::MakeWujiTask();
  throw std::invalid_argument("unknown task " + name);
}

asl::json Dispatch(asl::Task& task, const std::string& method, const asl::json& args) {
  if (method == "describe") return task.Describe();
  // Replies that carry object poses are measurements: with pose noise on, the policy sees the
  // poses with noise (the simulation, the tape and scoring keep the true ones; true_state asks
  // for those).
  if (method == "reset") {
    task.SetPoseNoise(args.value("pose_noise", asl::json()));
    return task.Measure(task.Reset(args));
  }
  if (method == "sim.get_state") {
    asl::json state = task.GetState(args);
    return args.value("true_state", false) ? state : task.Measure(std::move(state));
  }
  if (method == "sim.advance") return task.Measure(task.Advance(args));
  if (method == "scene.signed_distance") return task.SignedDistance(args);
  if (method == "osc.track") return task.Measure(task.OscTrack(args));
  if (method == "lcs.make") return task.LcsMake(args);
  if (method == "c3.solve") return task.C3Solve(args);
  if (method == "tape.dump") return task.DumpTape(args);
  if (method == "validate") {
    return task.ValidateParams(args.at("kind").get<std::string>(),
                               args.at("path").get<std::string>());
  }
  if (method == "ping") return {{"pong", true}};
  throw std::invalid_argument("unknown method " + method);
}

}  // namespace

int main(int argc, char** argv) {
  std::string task_name, validate_kind, validate_path;
  bool meshcat = false;
  std::string c3_latency = "measured";
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--task" && i + 1 < argc) task_name = argv[++i];
    else if (a == "--meshcat") meshcat = true;
    else if (a == "--c3-latency" && i + 1 < argc) c3_latency = argv[++i];
    else if (a == "--validate" && i + 2 < argc) {
      validate_kind = argv[++i];
      validate_path = argv[++i];
    }
  }
  // The protocol gets the real stdout; everything else printed goes to stderr.
  const int protocol_fd = dup(STDOUT_FILENO);
  dup2(STDERR_FILENO, STDOUT_FILENO);
  FILE* protocol = fdopen(protocol_fd, "w");
  auto send = [&](const asl::json& j) {
    const std::string line = j.dump() + "\n";
    std::fwrite(line.data(), 1, line.size(), protocol);
    std::fflush(protocol);
  };
  std::unique_ptr<asl::Task> task;
  try {
    task = Make(task_name);
  } catch (const std::exception& e) {
    send({{"id", nullptr}, {"ok", false}, {"error", std::string("startup: ") + e.what()}});
    return 2;
  }
  if (!validate_kind.empty()) {
    try {
      send({{"ok", true}, {"result", task->ValidateParams(validate_kind, validate_path)}});
      return 0;
    } catch (const std::exception& e) {
      send({{"ok", false}, {"error", e.what()}});
      return 1;
    }
  }
  try {
    task->SetC3Latency(c3_latency);
  } catch (const std::exception& e) {
    send({{"id", nullptr}, {"ok", false}, {"error", std::string("startup: ") + e.what()}});
    return 2;
  }
  asl::json ready = {{"ready", task_name}, {"c3_latency", c3_latency}};
  if (meshcat) {
    try {
      drake::geometry::MeshcatParams params;
      params.host = "localhost";
      auto viewer = std::make_shared<drake::geometry::Meshcat>(params);
      ready["meshcat"] = viewer->web_url();
      task->EnableMeshcat(viewer);
    } catch (const std::exception& e) {
      ready["meshcat_error"] = e.what();
    }
  }
  send({{"id", nullptr}, {"ok", true}, {"result", ready}});
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    asl::json id = nullptr;
    try {
      const auto req = asl::json::parse(line);
      id = req.value("id", asl::json());
      const std::string method = req.at("method").get<std::string>();
      if (method == "shutdown") {
        send({{"id", id}, {"ok", true}, {"result", {}}});
        break;
      }
      const auto result = Dispatch(*task, method, req.value("args", asl::json::object()));
      send({{"id", id}, {"ok", true}, {"result", result}});
    } catch (const std::exception& e) {
      send({{"id", id}, {"ok", false}, {"error", e.what()}});
    }
  }
  return 0;
}
