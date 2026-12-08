// SPDX-License-Identifier: Apache-2.0
#include "src/sim_util.h"

#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>

#include "common/find_resource.h"
#include "c3/core/solver_options_io.h"
#include "drake/common/yaml/yaml_io.h"
#include "drake/geometry/query_object.h"
#include "drake/multibody/plant/contact_results.h"
#include "drake/solvers/osqp_solver.h"

#include "src/task.h"

namespace asl {

using drake::multibody::MultibodyPlant;
using Eigen::VectorXd;

SimCore::SimCore(double dt) {
  auto [p, sg] = drake::multibody::AddMultibodyPlantSceneGraph(&builder, dt);
  plant = &p;
  scene_graph = &sg;
}

void SimCore::Finish(drake::multibody::ModelInstanceIndex actor) {
  plant->Finalize();
  builder.ExportInput(plant->get_actuation_input_port(actor), "actuation");
  if (meshcat) {
    drake::geometry::MeshcatVisualizerParams params;
    params.publish_period = 1.0 / 30;
    visualizer = &drake::geometry::MeshcatVisualizer<double>::AddToBuilder(&builder, *scene_graph, meshcat, params);
  }
  diagram = builder.Build();
  simulator = std::make_unique<drake::systems::Simulator<double>>(*diagram);
  simulator->set_publish_every_time_step(false);
  simulator->set_publish_at_initialization(false);
  auto& root = simulator->get_mutable_context();
  plant_context = &diagram->GetMutableSubsystemContext(*plant, &root);
  actuation = &diagram->get_input_port(0).FixValue(
      &root, VectorXd::Zero(plant->num_actuated_dofs(actor)));
}

void SimCore::Step(const VectorXd& u, double dt) {
  actuation->GetMutableVectorData<double>()->SetFromVector(u);
  simulator->AdvanceTo(time() + dt);
}

void SimCore::SetFriction(const drake::multibody::Body<double>& body, double mu) {
  if (!(mu > 0 && mu < 5)) throw std::invalid_argument("friction must be in (0, 5)");
  auto& root = simulator->get_mutable_context();
  auto& sg_context = scene_graph->GetMyMutableContextFromRoot(&root);
  const auto& inspector = scene_graph->model_inspector();
  for (const auto& id : plant->GetCollisionGeometriesForBody(body)) {
    drake::geometry::ProximityProperties props(*inspector.GetProximityProperties(id));
    props.UpdateProperty("material", "coulomb_friction",
                         drake::multibody::CoulombFriction<double>(mu, mu));
    scene_graph->AssignRole(&sg_context, *plant->get_source_id(), id, props,
                            drake::geometry::RoleAssign::kReplace);
  }
}

void SimCore::ScaleFriction(const drake::multibody::Body<double>& body, double scale) {
  if (!(scale > 0.2 && scale < 5)) throw std::invalid_argument("friction scale must be in (0.2, 5)");
  auto& root = simulator->get_mutable_context();
  auto& sg_context = scene_graph->GetMyMutableContextFromRoot(&root);
  const auto& inspector = scene_graph->model_inspector();
  for (const auto& id : plant->GetCollisionGeometriesForBody(body)) {
    drake::geometry::ProximityProperties props(*inspector.GetProximityProperties(id));
    if (!props.HasProperty("material", "coulomb_friction")) continue;
    const auto mu = props.GetProperty<drake::multibody::CoulombFriction<double>>("material", "coulomb_friction");
    props.UpdateProperty("material", "coulomb_friction",
                         drake::multibody::CoulombFriction<double>(mu.static_friction() * scale,
                                                                   mu.dynamic_friction() * scale));
    scene_graph->AssignRole(&sg_context, *plant->get_source_id(), id, props,
                            drake::geometry::RoleAssign::kReplace);
  }
}

json SimCore::DistancesToPoint(const Eigen::Vector3d& p, const std::vector<std::string>& bodies,
                               const InstancePoses& poses) const {
  std::unique_ptr<drake::systems::Context<double>> root;
  const drake::systems::Context<double>* context = plant_context;
  if (!poses.empty()) {
    root = diagram->CreateDefaultContext();
    root->SetTimeStateAndParametersFrom(simulator->get_context());
    auto& pc = diagram->GetMutableSubsystemContext(*plant, root.get());
    for (const auto& [instance, q] : poses) plant->SetPositions(&pc, instance, q);
    context = &pc;
  }
  const auto& query = plant->get_geometry_query_input_port()
                          .Eval<drake::geometry::QueryObject<double>>(*context);
  const auto& inspector = query.inspector();
  std::map<std::string, double> best;
  for (const auto& name : bodies) best[name] = std::numeric_limits<double>::infinity();
  for (const auto& r : query.ComputeSignedDistanceToPoint(p)) {
    const auto* body = plant->GetBodyFromFrameId(inspector.GetFrameId(r.id_G));
    if (body && best.count(body->name())) {
      best[body->name()] = std::min(best[body->name()], r.distance);
    }
  }
  json out = json::object();
  for (const auto& [name, d] : best) out[name] = std::isfinite(d) ? json(d) : json(nullptr);
  return out;
}

json SimCore::ContactPairs() const {
  const auto& results = plant->get_contact_results_output_port()
                            .Eval<drake::multibody::ContactResults<double>>(*plant_context);
  json out = json::array();
  for (int i = 0; i < results.num_point_pair_contacts(); ++i) {
    const auto& info = results.point_pair_contact_info(i);
    out.push_back({{"body_a", plant->get_body(info.bodyA_index()).name()},
                   {"body_b", plant->get_body(info.bodyB_index()).name()},
                   {"index_a", static_cast<int>(info.bodyA_index())},
                   {"index_b", static_cast<int>(info.bodyB_index())},
                   {"force_on_b", ToJson(VectorXd(info.contact_force()))},
                   {"point", ToJson(VectorXd(info.contact_point()))},
                   {"depth", info.point_pair().depth}});
  }
  for (int i = 0; i < results.num_hydroelastic_contacts(); ++i) {
    const auto& info = results.hydroelastic_contact_info(i);
    const auto& inspector = SceneInspector(*plant, *plant_context);
    const auto* a = plant->GetBodyFromFrameId(inspector.GetFrameId(info.contact_surface().id_M()));
    const auto* b = plant->GetBodyFromFrameId(inspector.GetFrameId(info.contact_surface().id_N()));
    out.push_back({{"body_a", a ? a->name() : ""},
                   {"body_b", b ? b->name() : ""},
                   {"index_a", a ? static_cast<int>(a->index()) : -1},
                   {"index_b", b ? static_cast<int>(b->index()) : -1},
                   {"force_on_b", ToJson(VectorXd(-info.F_Ac_W().translational()))},
                   {"point", ToJson(VectorXd(info.contact_surface().centroid()))},
                   {"depth", nullptr}});
  }
  return out;
}

json SimCore::BodyTable() const {
  json out = json::array();
  for (drake::multibody::BodyIndex b(0); b < plant->num_bodies(); ++b) {
    const auto& body = plant->get_body(b);
    out.push_back({{"index", static_cast<int>(b)},
                   {"name", body.name()},
                   {"model", plant->GetModelInstanceName(body.model_instance())},
                   {"floating", body.is_floating()}});
  }
  return out;
}

VectorXd SimCore::BodyPosesXyzw() const {
  VectorXd out(7 * plant->num_bodies());
  for (drake::multibody::BodyIndex b(0); b < plant->num_bodies(); ++b) {
    const auto X = plant->EvalBodyPoseInWorld(*plant_context, plant->get_body(b));
    const Eigen::Quaterniond q = X.rotation().ToQuaternion();
    out.segment<7>(7 * b) << X.translation(), q.x(), q.y(), q.z(), q.w();
  }
  return out;
}

VectorXd SimCore::BodyVelocities() const {
  VectorXd out(6 * plant->num_bodies());
  for (drake::multibody::BodyIndex b(0); b < plant->num_bodies(); ++b) {
    const auto V = plant->EvalBodySpatialVelocityInWorld(*plant_context, plant->get_body(b));
    out.segment<6>(6 * b) << V.translational(), V.rotational();
  }
  return out;
}

const drake::geometry::SceneGraphInspector<double>& SceneInspector(
    const MultibodyPlant<double>& plant, const drake::systems::Context<double>& context) {
  return plant.get_geometry_query_input_port()
      .Eval<drake::geometry::QueryObject<double>>(context)
      .inspector();
}

drake::solvers::SolverOptions LoadC3QpOptions(const std::string& resource) {
  auto settings = drake::yaml::LoadYamlFile<c3::SolverOptionsFromYaml>(
      dairlib::FindResourceOrThrow(resource));
  const auto it = settings.double_options.find("time_limit");
  if (it != settings.double_options.end() && it->second <= 0) settings.double_options.erase(it);
  return settings.GetAsSolverOptions(drake::solvers::OsqpSolver::id());
}

static void WriteNpyHeader(std::ofstream& f, const std::string& shape) {
  std::string header = "{'descr': '<f8', 'fortran_order': False, 'shape': " + shape + ", }";
  const size_t total = 10 + header.size() + 1;
  header.append((64 - total % 64) % 64, ' ');
  header.push_back('\n');
  const char magic[] = "\x93NUMPY\x01\x00";
  f.write(magic, 8);
  const uint16_t len = static_cast<uint16_t>(header.size());
  f.write(reinterpret_cast<const char*>(&len), 2);
  f.write(header.data(), header.size());
}

void WriteNpy(const std::string& path, const std::vector<VectorXd>& rows) {
  std::ofstream f(path, std::ios::binary);
  const size_t cols = rows.empty() ? 0 : rows[0].size();
  WriteNpyHeader(f, "(" + std::to_string(rows.size()) + ", " + std::to_string(cols) + ")");
  for (const auto& r : rows) {
    if (static_cast<size_t>(r.size()) != cols) throw std::logic_error("ragged tape");
    f.write(reinterpret_cast<const char*>(r.data()), sizeof(double) * cols);
  }
}

void WriteNpy(const std::string& path, const std::vector<double>& values) {
  std::ofstream f(path, std::ios::binary);
  WriteNpyHeader(f, "(" + std::to_string(values.size()) + ",)");
  f.write(reinterpret_cast<const char*>(values.data()), sizeof(double) * values.size());
}

}  // namespace asl
