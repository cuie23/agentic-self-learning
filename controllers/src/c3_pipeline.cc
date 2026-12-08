// SPDX-License-Identifier: Apache-2.0
//
// Ported from dairlib/systems/controllers/LLM_c3_controller.cc (BSD-3-Clause,
// Copyright DAIR Lab), commit 083f1ea of branch eric/LLM_C3. Function-level
// comments name the method each piece mirrors.
#include "src/c3_pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>

#include "common/quaternion_error_hessian.h"
#include "common/update_context.h"
#include "systems/controllers/LLM_c3_controller.h"
#include "c3/core/c3.h"
#include "c3/core/c3_plus.h"
#include "c3/core/c3_qp.h"
#include "c3/multibody/lcs_factory.h"
#include "drake/common/yaml/yaml_io.h"
#include "drake/geometry/query_object.h"

namespace asl {

using drake::AutoDiffXd;
using drake::multibody::MultibodyPlant;
using drake::systems::Context;
using Eigen::MatrixXd;
using Eigen::Quaterniond;
using Eigen::RowVectorXd;
using Eigen::VectorXd;

void LcsModel::Finish() {
  n_q = plant->num_positions();
  n_v = plant->num_velocities();
  n_u = plant->num_actuators();
  n_x = n_q + n_v;
  if (!plant_ad) plant_ad = drake::systems::System<double>::ToAutoDiffXd(*plant);
  if (!context_ad) context_ad = plant_ad->CreateDefaultContext();
  if (n_q != actor.n_ee + 7 * actor.num_objects ||
      n_v != actor.n_ee + 6 * actor.num_objects || n_u != actor.n_ee) {
    throw std::logic_error("planning plant does not match its actor spec");
  }
}

void NormalizeObjectQuaternions(const LcsModel& model, VectorXd* state) {
  for (int object = 0; object < model.actor.num_objects; ++object) {
    auto quaternion = state->segment<4>(model.actor.n_ee + 7 * object);
    const double norm = quaternion.stableNorm();
    if (!(quaternion.allFinite() && std::isfinite(norm) && norm > 0)) {
      throw std::runtime_error("object quaternion is not finite");
    }
    quaternion /= norm;
  }
}

// LLMC3Controller::UpdateModelContext
void UpdateModelContext(LcsModel* m, const VectorXd& state) {
  VectorXd normalized = state;
  NormalizeObjectQuaternions(*m, &normalized);
  if (!m->actor.joint_space) {
    dairlib::UpdateContext(m->n_q, m->n_v, m->n_u, *m->plant, m->context,
                           *m->plant_ad, m->context_ad.get(), normalized);
    return;
  }
  m->plant->SetPositionsAndVelocities(m->context, normalized);
  VectorXd nominal = -m->plant->MakeActuationMatrix().transpose() *
                     m->plant->CalcGravityGeneralizedForces(*m->context);
  for (int i = 0; i < m->n_u; ++i) {
    const auto& actuator =
        m->plant->get_joint_actuator(drake::multibody::JointActuatorIndex(i));
    nominal[i] = std::clamp(nominal[i], -actuator.effort_limit(), actuator.effort_limit());
  }
  dairlib::UpdateContext(m->n_q, m->n_v, m->n_u, *m->plant, m->context,
                         *m->plant_ad, m->context_ad.get(), normalized, nominal);
}

// LLMC3Controller::GetResolvedContactPairs
std::vector<SortedPair<GeometryId>> ResolveContactPairs(
    const LcsModel& m, const std::vector<int>& resolve_to,
    std::vector<int>* pair_groups) {
  if (resolve_to.size() != m.contact_groups.size()) {
    throw std::invalid_argument(
        "resolve_contacts_to_lists has " + std::to_string(resolve_to.size()) +
        " entries but the task defines " + std::to_string(m.contact_groups.size()) +
        " contact groups");
  }
  std::vector<SortedPair<GeometryId>> resolved;
  pair_groups->clear();
  for (size_t i = 0; i < m.contact_groups.size(); ++i) {
    const int n = resolve_to[i];
    if (n < 0 || n > static_cast<int>(m.contact_groups[i].size())) {
      throw std::invalid_argument("contact group " + m.group_names[i] + " has " +
                                  std::to_string(m.contact_groups[i].size()) +
                                  " candidate pairs; cannot resolve to " + std::to_string(n));
    }
    const auto& groups1 = m.actor.one_contact_per_object_geometry_groups;
    const auto& groups2 = m.actor.one_contact_per_body_pair_groups;
    const bool one_per_geometry = std::find(groups1.begin(), groups1.end(), i) != groups1.end();
    const bool one_per_body_pair = std::find(groups2.begin(), groups2.end(), i) != groups2.end();
    std::vector<SortedPair<GeometryId>> active;
    if (n == 0) {
    } else if (one_per_geometry) {
      active = dairlib::systems::LLMC3Controller::GetClosestPairsOnePerObjectGeometry(
          *m.plant, *m.context, m.contact_groups[i], n);
    } else if (one_per_body_pair) {
      active = dairlib::systems::LLMC3Controller::GetClosestPairsOnePerBodyPair(
          *m.plant, *m.context, m.contact_groups[i], n, m.actor.contact_resolution_body_alias);
    } else {
      active = c3::multibody::LCSFactory::GetNClosestContactPairs(
          *m.plant, *m.context, m.contact_groups[i], n);
    }
    for (const auto& pair : active) {
      resolved.push_back(pair);
      pair_groups->push_back(static_cast<int>(i));
    }
  }
  return resolved;
}

static json DescribePairs(const LcsModel& m, const std::vector<SortedPair<GeometryId>>& pairs,
                          const std::vector<int>& groups) {
  const auto& query = m.plant->get_geometry_query_input_port()
                          .Eval<drake::geometry::QueryObject<double>>(*m.context);
  const auto& inspector = query.inspector();
  json out = json::array();
  for (size_t k = 0; k < pairs.size(); ++k) {
    const auto& p = pairs[k];
    const auto result = query.ComputeSignedDistancePairClosestPoints(p.first(), p.second());
    const auto* body_a = m.plant->GetBodyFromFrameId(inspector.GetFrameId(p.first()));
    const auto* body_b = m.plant->GetBodyFromFrameId(inspector.GetFrameId(p.second()));
    out.push_back({{"group", m.group_names.at(groups[k])},
                   {"geometry_a", inspector.GetName(p.first())},
                   {"geometry_b", inspector.GetName(p.second())},
                   {"body_a", body_a ? body_a->name() : ""},
                   {"body_b", body_b ? body_b->name() : ""},
                   {"distance", result.distance},
                   {"normal_BA_W", ToJson(VectorXd(result.nhat_BA_W))}});
  }
  return out;
}

LcsResult MakeLcs(LcsModel* m, const VectorXd& x_lcs, const SamplingC3Options& options,
                  bool pose_phase) {
  if (x_lcs.size() != m->n_x) throw std::invalid_argument("planning state has the wrong size");
  LcsResult r;
  r.x0 = x_lcs;
  NormalizeObjectQuaternions(*m, &r.x0);
  r.pose_phase = pose_phase;
  UpdateModelContext(m, r.x0);
  r.pairs = ResolveContactPairs(*m, options.resolve_contacts_to, &r.pair_groups);
  r.factory_options = options.GetLCSFactoryOptions(pose_phase);
  r.lcs = c3::multibody::LCSFactory(*m->plant, *m->context, *m->plant_ad, *m->context_ad,
                                    r.pairs, r.factory_options)
              .GenerateLCS();
  r.n_lambda = r.lcs.num_lambdas();
  r.contacts = DescribePairs(*m, r.pairs, r.pair_groups);
  return r;
}

bool PosePhase(const LcsModel& m, const VectorXd& x, const VectorXd& target,
               double threshold) {
  double diff = 0;
  for (int i = 0; i < m.actor.num_objects; ++i) {
    const int o = m.actor.n_ee + 4 + 7 * i;
    diff += (x.segment(o, 2) - target.segment(o, 2)).norm();
  }
  return diff < threshold * m.actor.num_objects;
}

// LLMC3Controller::UpdateCostMatrices
static c3::C3::CostMatrices CostMatrices(const LcsModel& m, const VectorXd& x0,
                                         const VectorXd& target, const C3Options& c3o,
                                         const SamplingC3Options& o, bool pose_phase) {
  const int N = o.N;
  std::vector<MatrixXd> Q, R, G, U;
  double discount = 1;
  for (int i = 0; i < N + 1; ++i) {
    Q.push_back(discount * c3o.Q);
    discount *= c3o.gamma;
    if (i < N) {
      R.push_back(discount * c3o.R);
      G.push_back(c3o.G);
      U.push_back(c3o.U);
    }
  }
  if (o.use_quaternion_dependent_cost && pose_phase) {
    for (int i = 0; i < m.actor.num_objects; ++i) {
      const int qo = m.actor.n_ee + 7 * i;
      VectorXd quat = x0.segment(qo, 4);
      VectorXd quat_desired = target.segment(qo, 4);
      MatrixXd H = dairlib::systems::hessian_of_squared_quaternion_angle_difference(quat, quat_desired);
      double min_eig = H.eigenvalues().real().minCoeff();
      MatrixXd reg1 = std::max(0.0, -min_eig) * MatrixXd::Identity(4, 4);
      MatrixXd reg2 = quat_desired * quat_desired.transpose();
      MatrixXd reg3 = 1e-4 * MatrixXd::Identity(4, 4);
      double discount_q = 1;
      for (int k = 0; k < N + 1; ++k) {
        Q[k].block(qo, qo, 4, 4) =
            discount_q * o.q_quaternion_dependent_weight *
            (H + reg1 + o.q_quaternion_dependent_regularizer_fraction * reg2 + reg3);
        discount_q *= o.gamma;
      }
    }
  }
  return c3::C3::CostMatrices(Q, R, G, U);
}

C3Result SolveC3(LcsModel* m, const LcsResult& lr, const VectorXd& target_in,
                 const SamplingC3Options& o, const drake::solvers::SolverOptions& qp_options,
                 const SolveSettings& s, const std::vector<LinearConstraint>& extra,
                 const std::vector<VectorXd>* nominal_inputs_in, double t_now) {
  const int N = o.N;
  const int n_x = m->n_x, n_q = m->n_q, n_u = m->n_u, n_ee = m->actor.n_ee;
  if (lr.lcs.N() != N) {
    throw std::invalid_argument("the LCS was made with N=" + std::to_string(lr.lcs.N()) +
                                " but these options have N=" + std::to_string(N) +
                                "; make the LCS with the same options");
  }
  if (target_in.size() != n_x) throw std::invalid_argument("target has the wrong size");
  VectorXd target = target_in;
  NormalizeObjectQuaternions(*m, &target);
  const VectorXd& x0 = lr.x0;
  UpdateModelContext(m, x0);
  const C3Options c3o = o.GetC3Options(lr.pose_phase);
  const auto costs = CostMatrices(*m, x0, target, c3o, o, lr.pose_phase);

  // Approximate quaternion-norm drift with the previous solve's inputs.
  std::vector<VectorXd> x_desired(N + 1, target);
  std::vector<VectorXd> nominal(N, VectorXd::Zero(n_u));
  if (nominal_inputs_in && static_cast<int>(nominal_inputs_in->size()) == N &&
      (*nominal_inputs_in)[0].size() == n_u) {
    nominal = *nominal_inputs_in;
  }
  c3::LCSSimulateConfig rollout;
  rollout.regularized = true;
  rollout.min_exp = -16;
  rollout.max_exp = -6;
  VectorXd nominal_state = x0;
  const auto& L = lr.lcs;
  for (int stage = 0; stage <= N; ++stage) {
    for (int object = 0; object < m->actor.num_objects; ++object) {
      const int qo = n_ee + 7 * object;
      const double norm = nominal_state.segment<4>(qo).stableNorm();
      if (!std::isfinite(norm)) throw std::runtime_error("quaternion rollout diverged");
      x_desired[stage].segment<4>(qo) *= norm;
    }
    if (stage == N) break;
    const c3::LCS stage_lcs(L.A()[stage], L.B()[stage], L.D()[stage], L.d()[stage],
                            L.E()[stage], L.F()[stage], L.H()[stage], L.c()[stage], 1,
                            L.dt());
    nominal_state = stage_lcs.Simulate(nominal_state, nominal[stage], rollout);
    if (!nominal_state.allFinite()) throw std::runtime_error("quaternion rollout diverged");
  }

  std::unique_ptr<c3::C3> c3;
  if (o.projection_type == "QP") {
    c3 = std::make_unique<c3::C3QP>(L, costs, x_desired, c3o);
  } else if (o.projection_type == "C3+") {
    c3 = std::make_unique<c3::C3Plus>(L, costs, x_desired, c3o);
  } else {
    throw std::invalid_argument("projection_type " + o.projection_type +
                                " is not available here (use 'C3+' or 'QP'; MIQP needs Gurobi)");
  }
  C3Result res;
  if (s.acceleration_cost > 0) {
    c3->AddAccelerationCost(n_q,
                            m->actor.acceleration_cost_num_v > 0 ? m->actor.acceleration_cost_num_v
                                                                 : m->n_v,
                            s.acceleration_cost);
  }
  auto add = [&](const RowVectorXd& row, double lo, double hi, c3::ConstraintVariable v,
                 const std::string& name) {
    c3->AddLinearConstraint(row, lo, hi, v);
    res.active_constraints.push_back(name);
  };
  const auto& wl = o.workspace_limits;
  if (!m->actor.joint_space && !o.include_walls && s.position_constraints) {
    for (int ee = 0; ee < m->actor.num_end_effectors; ++ee) {
      for (size_t i = 0; i < wl.size(); ++i) {
        RowVectorXd A = RowVectorXd::Zero(n_x);
        A.segment(3 * ee, 3) = wl[i].segment(0, 3).transpose();
        add(A, wl[i][3] - o.workspace_margins, wl[i][4] + o.workspace_margins,
            c3::ConstraintVariable::STATE,
            "workspace_limits[" + std::to_string(i) + "] end effector " + std::to_string(ee));
      }
    }
    for (size_t i = 0; i < wl.size(); ++i) {
      for (int j = 0; j < m->actor.num_objects; ++j) {
        RowVectorXd A = RowVectorXd::Zero(n_x);
        A.segment(n_ee + 4 + 7 * j, 3) = wl[i].segment(0, 3).transpose();
        add(A, wl[i][3] - o.workspace_margins, wl[i][4] + o.workspace_margins,
            c3::ConstraintVariable::STATE,
            "workspace_limits[" + std::to_string(i) + "] object " + std::to_string(j));
      }
    }
  }
  if (m->actor.joint_space) {
    const VectorXd lower = m->plant->GetPositionLowerLimits();
    const VectorXd upper = m->plant->GetPositionUpperLimits();
    for (int joint = 0; s.joint_limit_constraints && joint < n_ee; ++joint) {
      RowVectorXd row = RowVectorXd::Zero(n_x);
      row[joint] = 1;
      add(row, lower[joint], upper[joint], c3::ConstraintVariable::STATE,
          "joint limit " + m->state_names[joint]);
    }
    // No object pose limits in joint space (the reference dropped workspace_limits there).
  }
  for (int ee = 0; s.position_constraints &&
                   ee < static_cast<int>(o.end_effector_workspace_limits.size());
       ++ee) {
    for (const auto& limit : o.end_effector_workspace_limits[ee]) {
      if (limit.size() != 5) throw std::invalid_argument("end_effector_workspace_limits rows need 5 entries");
      RowVectorXd A = RowVectorXd::Zero(n_x);
      A.segment<3>(3 * ee) = limit.head<3>().transpose();
      add(A, limit[3], limit[4], c3::ConstraintVariable::STATE,
          "end_effector_workspace_limits end effector " + std::to_string(ee));
    }
  }
  for (int i = 0; s.velocity_constraints && i < n_ee; ++i) {
    RowVectorXd A = RowVectorXd::Zero(n_x);
    A(n_q + i) = 1.0;
    const double lo = m->actor.joint_space
                          ? std::max(m->plant->GetVelocityLowerLimits()[i], o.ee_velocity_limits[0])
                          : o.ee_velocity_limits[0];
    const double hi = m->actor.joint_space
                          ? std::min(m->plant->GetVelocityUpperLimits()[i], o.ee_velocity_limits[1])
                          : o.ee_velocity_limits[1];
    add(A, lo, hi, c3::ConstraintVariable::STATE, "ee_velocity_limits " + m->state_names[n_q + i]);
  }
  for (int i = 0; i < n_ee; ++i) {
    const auto& limits = i % 3 == 2 ? o.u_vertical_limits : o.u_horizontal_limits;
    RowVectorXd A = RowVectorXd::Zero(n_u);
    A(i) = 1.0;
    const double effort =
        m->actor.joint_space
            ? m->plant->get_joint_actuator(drake::multibody::JointActuatorIndex(i)).effort_limit()
            : std::numeric_limits<double>::infinity();
    add(A, m->actor.joint_space ? -effort : limits[0], m->actor.joint_space ? effort : limits[1],
        c3::ConstraintVariable::INPUT,
        (m->actor.joint_space ? "effort limit " : "input limits ") + m->input_names[i]);
  }
  for (const auto& c : extra) {
    if (c.variable == "stage") {
      auto* plus = dynamic_cast<c3::C3Plus*>(c3.get());
      if (!plus) throw std::invalid_argument("stage constraints need projection_type 'C3+'");
      MatrixXd A = c.row;
      plus->AddStageLinearConstraint(A, VectorXd::Constant(1, c.lower),
                                     VectorXd::Constant(1, c.upper));
      res.active_constraints.push_back(c.name);
      continue;
    }
    const auto v = c.variable == "state"   ? c3::ConstraintVariable::STATE
                   : c.variable == "input" ? c3::ConstraintVariable::INPUT
                                           : c3::ConstraintVariable::FORCE;
    add(c.row, c.lower, c.upper, v, c.name);
  }
  c3->SetSolverOptions(qp_options);

  const auto start = std::chrono::steady_clock::now();
  c3->Solve(x0);
  res.solve_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  res.x_sol = c3->GetStateSolution();
  res.u_sol = c3->GetInputSolution();
  res.lambda_sol = c3->GetForceSolution();
  for (int i = 0; i < N; ++i) {
    res.finite = res.finite && res.x_sol[i].allFinite() && res.u_sol[i].allFinite() &&
                 res.lambda_sol[i].allFinite();
  }
  res.x_terminal = L.A().back() * res.x_sol[N - 1] + L.B().back() * res.u_sol[N - 1] +
                   L.D().back() * res.lambda_sol[N - 1] + L.d().back();

  // LLMC3Controller::UpdateC3ExecutionTrajectory
  res.dt = lr.pose_phase ? o.planning_dt_pose : o.planning_dt_position;
  const bool predicted = o.use_predicted_x0_c3;
  const double offset =
      (!predicted && (m->actor.joint_space || m->actor.measurement_clock)) ? 0.
                                                                          : s.assumed_solve_time;
  res.timestamps = VectorXd(N);
  MatrixXd knots(n_x, N);
  for (int i = 0; i < N; ++i) {
    knots.col(i) = res.x_sol[i];
    res.timestamps[i] = t_now + offset + i * res.dt;
  }
  res.actor_positions = knots.topRows(n_ee);
  res.actor_inputs = MatrixXd(n_ee, N);
  for (int i = 0; i < N; ++i) res.actor_inputs.col(i) = res.u_sol[i];
  if (m->actor.remove_actor_gravity_from_force_target) {
    const VectorXd actor_gravity = m->plant->MakeActuationMatrix().transpose() *
                                   m->plant->CalcGravityGeneralizedForces(*m->context);
    res.actor_inputs.colwise() += actor_gravity;
  }
  if (m->actor.joint_space) {
    res.actor_velocities = knots.middleRows(n_q, n_ee);
    res.actor_accelerations = MatrixXd(n_ee, N);
    for (int i = 0; i < N; ++i) {
      const VectorXd& next = i + 1 < N ? res.x_sol[i + 1] : res.x_terminal;
      res.actor_accelerations.col(i) =
          (next.segment(n_q, n_ee) - res.x_sol[i].segment(n_q, n_ee)) / res.dt;
    }
  }
  return res;
}

// LLMC3Controller::ResolvePredictedEEState and ClampEndEffectorAcceleration.
VectorXd PredictPlanStart(const LcsModel& m, const SamplingC3Options& o, const VectorXd& x_measured,
                          PlanPrediction* p) {
  VectorXd x = x_measured;
  const VectorXd x_from_last = x_measured;
  if (p->x_pred_curr_plan.size() == m.n_x && o.use_predicted_x0_c3) {
    const int blocks = m.actor.joint_space ? 1 : m.actor.num_end_effectors;
    const int width = m.actor.n_ee / blocks;
    const double dt = std::min(0.1, p->filtered_solve_time);
    const double a = o.nominal_ee_accel;
    for (int b = 0; b < blocks; ++b) {
      const int start = b * width;
      const VectorXd curr = x.segment(start, width);
      const VectorXd last = x_from_last.segment(start, width);
      const bool have_last = p->x_pred_from_last_loop.size() == m.n_x && !p->x_pred_from_last_loop.isZero();
      if (have_last && o.use_predicted_x0_reset_mechanism) {
        const VectorXd pred = p->x_pred_from_last_loop.segment(start, width);
        if ((curr - last).norm() < (curr - pred).norm() && (curr - pred).norm() > 0.01) continue;
      }
      for (int i = start; i < start + width; ++i) {
        x[i] = std::clamp(p->x_pred_curr_plan[i], x[i] - a * dt * dt, x[i] + a * dt * dt);
        x[m.n_q + i] = std::clamp(p->x_pred_curr_plan[m.n_q + i], x[m.n_q + i] - a * dt, x[m.n_q + i] + a * dt);
      }
    }
  }
  p->x_pred_from_last_loop = x;
  return x;
}

// LLMC3Controller::UpdateC3ExecutionTrajectory: x_pred_curr_plan_.
void RecordPlan(const LcsModel& m, const C3Result& r, double planned_at, PlanPrediction* p) {
  const int N = static_cast<int>(r.x_sol.size());
  if (N == 0 || !r.finite) return;
  const double f = p->filtered_solve_time;
  if (f < (N - 1) * r.dt) {
    const int i = static_cast<int>(f / r.dt);
    const double frac = f / r.dt - i;
    p->x_pred_curr_plan = r.x_sol[i] + frac * (r.x_sol[i + 1] - r.x_sol[i]);
  } else {
    p->x_pred_curr_plan = r.x_sol[N - 1];
  }
  p->planned_at = planned_at;
  (void)m;
}

// The end of LLMC3Controller::ComputePlan (joint-space actors set it to the latest solve's time).
void UpdateSolveTime(const LcsModel& m, const SamplingC3Options& o, double elapsed, PlanPrediction* p) {
  if (m.actor.joint_space) {
    p->filtered_solve_time = elapsed;
  } else {
    const double alpha = o.solve_time_filter_alpha;
    p->filtered_solve_time = (1 - alpha) * elapsed + alpha * p->filtered_solve_time;
  }
}

static double Bound(const json& j, double fallback) {
  if (j.is_null()) return fallback;
  if (j.is_string()) {
    const auto s = j.get<std::string>();
    if (s == "inf" || s == "+inf") return std::numeric_limits<double>::infinity();
    if (s == "-inf") return -std::numeric_limits<double>::infinity();
    throw std::invalid_argument("bound must be a number, null, 'inf' or '-inf'");
  }
  return j.get<double>();
}

std::vector<LinearConstraint> ParseConstraints(const LcsModel& m, int n_lambda,
                                               const json& list) {
  std::vector<LinearConstraint> out;
  if (list.is_null()) return out;
  if (!list.is_array()) throw std::invalid_argument("constraints must be a list");
  for (size_t k = 0; k < list.size(); ++k) {
    const auto& e = list[k];
    LinearConstraint c;
    c.name = e.value("name", "constraint " + std::to_string(k));
    c.variable = e.value("variable", "state");
    const std::vector<std::string>* names = nullptr;
    std::vector<std::string> force_names;
    int width = 0;
    if (c.variable == "state") {
      names = &m.state_names;
      width = m.n_x;
    } else if (c.variable == "input") {
      names = &m.input_names;
      width = m.n_u;
    } else if (c.variable == "force") {
      for (int i = 0; i < n_lambda; ++i) force_names.push_back("lambda_" + std::to_string(i));
      names = &force_names;
      width = n_lambda;
    } else if (c.variable == "stage") {
      width = -1;  // checked when it is added: [x_k, lambda_k, u_k, eta_k, x_k+1]
    } else {
      throw std::invalid_argument(c.name + ": variable must be state, input, force or stage");
    }
    if (e.contains("A")) {
      c.row = VectorFromJson(e["A"], width, c.name + ".A").transpose();
    } else if (e.contains("coeffs") && names) {
      c.row = RowVectorXd::Zero(width);
      for (auto it = e["coeffs"].begin(); it != e["coeffs"].end(); ++it) {
        auto pos = std::find(names->begin(), names->end(), it.key());
        if (pos == names->end()) {
          throw std::invalid_argument(c.name + ": no " + c.variable + " variable named '" +
                                      it.key() + "' (see lcs.make's names)");
        }
        c.row[pos - names->begin()] = it.value().get<double>();
      }
    } else {
      throw std::invalid_argument(c.name + ": give coeffs (by name) or A (a full row)");
    }
    c.lower = Bound(e.value("lower", json()), -std::numeric_limits<double>::infinity());
    c.upper = Bound(e.value("upper", json()), std::numeric_limits<double>::infinity());
    if (c.lower > c.upper) throw std::invalid_argument(c.name + ": lower > upper");
    out.push_back(c);
  }
  return out;
}

SamplingC3Options LoadC3Options(const std::string& path) {
  static std::mutex mu;
  static std::map<std::string, std::pair<std::filesystem::file_time_type, SamplingC3Options>> cache;
  std::lock_guard<std::mutex> lock(mu);
  const auto mtime = std::filesystem::last_write_time(path);
  auto it = cache.find(path);
  if (it != cache.end() && it->second.first == mtime) return it->second.second;
  auto options = drake::yaml::LoadYamlFile<SamplingC3Options>(path);
  cache[path] = {mtime, options};
  return options;
}

}  // namespace asl
