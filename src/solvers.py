"""Solvers for bounded MICADO and sparse MILP/MIQP horizontal closed-orbit correction.

All solvers address the identical constrained sparse least-squares problem:
    min_{theta in R^n}  ||R_x @ theta + x_0||_2^2
    subject to          ||theta||_0 <= K,   -u_max <= theta_j <= u_max  for all j = 1..n.

Internal solver quantities are scaled to accelerator units (mm and urad):
    R_mm = R_x * 1e-3  [mm / urad],  x0_mm = x_0 * 1e3  [mm],  theta_urad = theta * 1e6  [urad],
so ||R_mm @ theta_urad + x0_mm||_2^2 == 1e6 * ||R_x @ theta + x_0||_2^2.

Note: Executing `solve_gurobi_benders_exact` or `solve_gurobi_direct_gram_miqp` requires
`gurobipy` and a valid Gurobi Optimizer license configured on the host machine.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.optimize import lsq_linear

try:
    import gurobipy as gp
    from gurobipy import GRB

    HAS_GUROBI = True
    GRB_STATUS_NAMES = {
        GRB.LOADED: "LOADED",
        GRB.OPTIMAL: "OPTIMAL",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.UNBOUNDED: "UNBOUNDED",
        GRB.CUTOFF: "CUTOFF",
        GRB.ITERATION_LIMIT: "ITERATION_LIMIT",
        GRB.NODE_LIMIT: "NODE_LIMIT",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.SOLUTION_LIMIT: "SOLUTION_LIMIT",
        GRB.INTERRUPTED: "INTERRUPTED",
        GRB.NUMERIC: "NUMERIC",
        GRB.SUBOPTIMAL: "SUBOPTIMAL",
        GRB.INPROGRESS: "INPROGRESS",
        GRB.USER_OBJ_LIMIT: "USER_OBJ_LIMIT",
    }
except ImportError:  # pragma: no cover - optional when running pure NumPy/SciPy unit tests
    gp = None  # type: ignore[assignment]
    GRB = None  # type: ignore[assignment]
    HAS_GUROBI = False
    GRB_STATUS_NAMES = {}


def _require_gurobi() -> None:
    if not HAS_GUROBI:
        raise ImportError(
            "gurobipy is required to run Gurobi solvers. Install gurobipy==14.0.0 "
            "and configure a valid Gurobi license."
        )


def evaluate_linear_solution(
    Rx: np.ndarray,
    x0: np.ndarray,
    theta_rad: np.ndarray,
    k_max: int,
    u_max_rad: float,
    corrector_names: np.ndarray | list[str] | None = None,
) -> dict[str, Any]:
    """Compute linearized residual metrics and check cardinality and box constraints."""
    theta_rad = np.asarray(theta_rad, dtype=float)
    res_m = Rx @ theta_rad + x0
    obj_mm2 = float(np.sum((res_m * 1e3) ** 2))
    rms_m = float(np.sqrt(np.mean(res_m**2)))
    std_m = float(np.std(res_m))
    peak_m = float(np.max(np.abs(res_m)))
    active_idx = np.flatnonzero(np.abs(theta_rad) > 0.0)
    max_kick_rad = float(np.max(np.abs(theta_rad))) if len(theta_rad) else 0.0
    bound_viol_rad = max(0.0, max_kick_rad - u_max_rad)
    n_saturated = int(np.sum(np.abs(theta_rad) >= (1.0 - 1e-3) * u_max_rad))

    active_kicks = []
    for idx in active_idx:
        entry: dict[str, Any] = {
            "index": int(idx),
            "kick_rad": float(theta_rad[idx]),
            "kick_urad": float(theta_rad[idx] * 1e6),
            "at_bound": bool(abs(theta_rad[idx]) >= (1.0 - 1e-3) * u_max_rad),
        }
        if corrector_names is not None:
            entry["name"] = str(corrector_names[idx])
        active_kicks.append(entry)

    return {
        "lin_obj_mm2": obj_mm2,
        "lin_rms_m": rms_m,
        "lin_std_m": std_m,
        "lin_peak_m": peak_m,
        "n_active": int(len(active_idx)),
        "active_indices": [int(i) for i in active_idx],
        "active_kicks": active_kicks,
        "max_abs_kick_rad": max_kick_rad,
        "max_abs_kick_urad": float(max_kick_rad * 1e6),
        "l1_kick_urad": float(np.sum(np.abs(theta_rad)) * 1e6),
        "l2_kick_urad": float(np.linalg.norm(theta_rad) * 1e6),
        "n_saturated": n_saturated,
        "bound_violation_rad": float(bound_viol_rad),
        "constraints_satisfied": bool(len(active_idx) <= k_max and bound_viol_rad <= 1e-12),
    }


def solve_subproblem_lsq(
    R_mm: np.ndarray,
    x0_mm: np.ndarray,
    active_idx: np.ndarray,
    u_urad: float,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Solve min_{|theta_S| <= u} ||R_S theta_S + x0||_2^2. Returns (theta_full, obj_mm2, res_mm)."""
    n = R_mm.shape[1]
    theta = np.zeros(n, dtype=float)
    if len(active_idx) > 0:
        res_lsq = lsq_linear(
            R_mm[:, active_idx],
            -x0_mm,
            bounds=(-u_urad, u_urad),
            tol=1e-12,
        )
        theta[active_idx] = res_lsq.x
    res = R_mm @ theta + x0_mm
    obj = float(res @ res)
    return theta, obj, res


def fenchel_dual_cut_from_residual(
    R_mm: np.ndarray,
    x0_mm: np.ndarray,
    res_mm: np.ndarray,
    u_urad: float,
) -> tuple[float, np.ndarray]:
    """Globally valid Benders/Fenchel cut for c(z) = min_{|theta_j|<=u z_j} ||R theta + x0||_2^2.

    For any residual vector r (with dual multiplier alpha = 2 * r):
        c(z) >= -0.25 * ||alpha||^2 + alpha^T x0 - u * sum_j |(R^T alpha)_j| * z_j   for all z in [0, 1]^n.
    Returns (rhs, coeffs) representing the linear inequality: eta + coeffs @ z >= rhs.
    """
    alpha = 2.0 * res_mm
    rhs = -0.25 * float(alpha @ alpha) + float(alpha @ x0_mm)
    coeffs = u_urad * np.abs(R_mm.T @ alpha)
    return rhs, coeffs


def solve_continuous_relaxation_fista(
    R_mm: np.ndarray,
    x0_mm: np.ndarray,
    k_max: int,
    u_urad: float,
    RtR: np.ndarray | None = None,
    L_lip: float | None = None,
    n_iter: int = 2500,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve continuous relaxation min ||R_mm theta + x0_mm||_2^2 s.t. |theta|<=u, ||theta||_1<=K*u."""
    n = R_mm.shape[1]
    if RtR is None:
        RtR = R_mm.T @ R_mm
    if L_lip is None:
        L_lip = float(np.linalg.eigvalsh(RtR).max()) * 2.0
    Rtx = R_mm.T @ x0_mm
    step = 1.0 / L_lip
    l1_rad = k_max * u_urad

    def proj(v: np.ndarray) -> np.ndarray:
        s = np.sign(v)
        abs_v = np.abs(v)
        clipped = np.minimum(abs_v, u_urad)
        if clipped.sum() <= l1_rad:
            return s * clipped
        lo, hi = 0.0, float(abs_v.max())
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if np.clip(abs_v - mid, 0.0, u_urad).sum() > l1_rad:
                lo = mid
            else:
                hi = mid
        return s * np.clip(abs_v - 0.5 * (lo + hi), 0.0, u_urad)

    x = np.zeros(n, dtype=float)
    y = np.zeros(n, dtype=float)
    t = 1.0
    for _ in range(n_iter):
        grad = 2.0 * (RtR @ y + Rtx)
        x_new = proj(y - step * grad)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = x_new + ((t - 1.0) / t_new) * (x_new - x)
        x = x_new
        t = t_new

    res = R_mm @ x + x0_mm
    return x, res, float(res @ res)


def solve_bounded_micado(
    Rx: np.ndarray,
    x0: np.ndarray,
    k_max: int,
    u_max_rad: float,
    corrector_names: np.ndarray | list[str] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run upstream Xsuite bounded MICADO (`xtrack.trajectory_correction._get_correction`)."""
    from xtrack.trajectory_correction import _get_correction

    n = Rx.shape[1]
    limits = (np.full(n, -u_max_rad, dtype=float), np.full(n, u_max_rad, dtype=float))
    t0 = time.perf_counter()
    theta_rad = _get_correction(
        x0,
        response_matrix=Rx,
        n_micado=k_max,
        corrector_limits=limits,
    )
    wall_s = time.perf_counter() - t0
    metrics = evaluate_linear_solution(Rx, x0, theta_rad, k_max, u_max_rad, corrector_names)
    info = {
        "method": "bounded_micado",
        "solver_wall_time_s": float(wall_s),
        "total_wall_time_s": float(wall_s),
        "solution_classification": "greedy_heuristic",
        "verified_optimal": False,
        **metrics,
    }
    return theta_rad, info


def solve_gurobi_benders_exact(
    Rx: np.ndarray,
    x0: np.ndarray,
    k_max: int,
    u_max_rad: float,
    time_limit_s: float = 12.0,
    mip_gap: float = 1e-4,
    threads: int = 4,
    mip_focus: int = 1,
    init_singleton_cuts: int = 10,
    warm_active: list[int] | None = None,
    corrector_names: np.ndarray | list[str] | None = None,
    RtR_mm: np.ndarray | None = None,
    L_lip_mm: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pure-binary Benders outer-approximation MILP (n + 1 variables, zero quadratic terms).

    Reformulates box-bounded cardinality-constrained least squares via Fenchel duality with
    lazy callback cuts. Under finite `time_limit_s`, returns either a verified optimum
    (if `MIPGap` is closed) or a time-limited feasible incumbent with a valid dual lower bound.
    Requires a valid Gurobi Optimizer license.
    """
    _require_gurobi()
    m, n = Rx.shape
    R_mm = Rx * 1e-3
    x0_mm = x0 * 1e3
    u_urad = u_max_rad * 1e6

    t0 = time.perf_counter()
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    model = gp.Model("sparse_orbit_benders_milp", env=env)
    model.setParam("TimeLimit", time_limit_s)
    model.setParam("MIPGap", mip_gap)
    model.setParam("Threads", threads)
    model.setParam("Seed", 0)
    model.setParam("LazyConstraints", 1)
    model.setParam("MIPFocus", mip_focus)

    z = model.addMVar(n, vtype=GRB.BINARY, name="z")
    eta = model.addVar(lb=0.0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS, name="eta")
    model.addConstr(z.sum() <= k_max, name="card")
    model.setObjective(eta, GRB.MINIMIZE)
    z_vars = z.tolist()

    # 1) Root cut at z = 0
    rhs0, c0 = fenchel_dual_cut_from_residual(R_mm, x0_mm, x0_mm, u_urad)
    model.addConstr(eta + gp.LinExpr(c0.tolist(), z_vars) >= rhs0, name="cut_zero")

    # 2) Fenchel dual cut from continuous L1-box relaxation
    theta_rel, res_rel, obj_rel = solve_continuous_relaxation_fista(
        R_mm, x0_mm, k_max, u_urad, RtR=RtR_mm, L_lip=L_lip_mm, n_iter=2500
    )
    rhs_r, c_r = fenchel_dual_cut_from_residual(R_mm, x0_mm, res_rel, u_urad)
    model.addConstr(eta + gp.LinExpr(c_r.tolist(), z_vars) >= rhs_r, name="cut_relax")

    # 3) Cuts at top correlated singletons
    n_init_cuts = 2
    if init_singleton_cuts > 0:
        corr_scores = np.abs(R_mm.T @ x0_mm) / (np.linalg.norm(R_mm, axis=0) + 1e-12)
        top_singletons = np.argsort(corr_scores)[-min(init_singleton_cuts, n) :]
        for j in top_singletons:
            _, _, res_j = solve_subproblem_lsq(R_mm, x0_mm, np.array([int(j)]), u_urad)
            rhs_j, c_j = fenchel_dual_cut_from_residual(R_mm, x0_mm, res_j, u_urad)
            model.addConstr(eta + gp.LinExpr(c_j.tolist(), z_vars) >= rhs_j)
            n_init_cuts += 1

    # 4) Cut at continuous-relaxation rounded top-K (independent of MICADO)
    top_k_rel = np.sort(np.argsort(np.abs(theta_rel))[-min(k_max, n) :])
    _, obj_rk, res_rk = solve_subproblem_lsq(R_mm, x0_mm, top_k_rel, u_urad)
    rhs_rk, c_rk = fenchel_dual_cut_from_residual(R_mm, x0_mm, res_rk, u_urad)
    model.addConstr(eta + gp.LinExpr(c_rk.tolist(), z_vars) >= rhs_rk, name="cut_rel_topk")
    n_init_cuts += 1

    if warm_active is not None:
        warm_arr = np.array(sorted(set(warm_active)), dtype=int)
        _, obj_w, res_w = solve_subproblem_lsq(R_mm, x0_mm, warm_arr, u_urad)
        rhs_w, c_w = fenchel_dual_cut_from_residual(R_mm, x0_mm, res_w, u_urad)
        model.addConstr(eta + gp.LinExpr(c_w.tolist(), z_vars) >= rhs_w, name="cut_warm")
        n_init_cuts += 1
        for j in range(n):
            z_vars[j].Start = 1.0 if j in warm_arr else 0.0
        eta.Start = obj_w
    else:
        for j in range(n):
            z_vars[j].Start = 1.0 if j in top_k_rel else 0.0
        eta.Start = obj_rk

    n_lazy = 0
    best_cb_obj = float("inf")

    def cb(cb_model: gp.Model, where: int) -> None:
        nonlocal n_lazy, best_cb_obj
        if where == GRB.Callback.MIPSOL:
            z_val = np.array(cb_model.cbGetSolution(z_vars), dtype=float)
            eta_val = float(cb_model.cbGetSolution(eta))
            active_idx = np.flatnonzero(z_val > 0.5)
            _, obj, res = solve_subproblem_lsq(R_mm, x0_mm, active_idx, u_urad)
            if obj < best_cb_obj:
                best_cb_obj = obj
            if obj - eta_val > 1e-8 * max(1.0, obj):
                rhs, coeffs = fenchel_dual_cut_from_residual(R_mm, x0_mm, res, u_urad)
                cb_model.cbLazy(eta + gp.LinExpr(coeffs.tolist(), z_vars) >= rhs)
                n_lazy += 1

        elif where == GRB.Callback.MIPNODE:
            if cb_model.cbGet(GRB.Callback.MIPNODE_STATUS) == GRB.OPTIMAL:
                node_cnt = int(cb_model.cbGet(GRB.Callback.MIPNODE_NODCNT))
                if node_cnt > 0 and node_cnt % 250 == 0:
                    z_rel = np.array(cb_model.cbGetNodeRel(z_vars), dtype=float)
                    cand = np.argsort(z_rel)[-min(k_max, n) :]
                    _, obj_c, _ = solve_subproblem_lsq(R_mm, x0_mm, cand, u_urad)
                    if obj_c < best_cb_obj:
                        best_cb_obj = obj_c
                        z_prop = np.zeros(n, dtype=float)
                        z_prop[cand] = 1.0
                        cb_model.cbSetSolution(z_vars, z_prop.tolist())
                        cb_model.cbSetSolution(eta, obj_c)
                        cb_model.cbUseSolution()

    t_build = time.perf_counter() - t0
    t1 = time.perf_counter()
    model.optimize(cb)
    t_solve = time.perf_counter() - t1
    t_total = time.perf_counter() - t0

    status = int(model.Status)
    status_name = GRB_STATUS_NAMES.get(status, f"STATUS_{status}")
    sol_count = int(model.SolCount)
    obj_bound_mm2 = float(model.ObjBound)

    if sol_count > 0:
        z_sol = np.asarray(z.X, dtype=float)
        act = np.flatnonzero(z_sol > 0.5)
        th_urad, exact_obj_mm2, _ = solve_subproblem_lsq(R_mm, x0_mm, act, u_urad)
        gurobi_obj_mm2 = float(model.ObjVal)
        gurobi_mip_gap = float(model.MIPGap)
        obj_err_mm2 = abs(gurobi_obj_mm2 - exact_obj_mm2)
        verified_exact_gap = max(0.0, (exact_obj_mm2 - obj_bound_mm2) / max(1e-12, exact_obj_mm2))
    else:
        act = np.array([], dtype=int)
        th_urad = np.zeros(n, dtype=float)
        exact_obj_mm2 = float(x0_mm @ x0_mm)
        gurobi_obj_mm2 = None
        gurobi_mip_gap = None
        obj_err_mm2 = None
        verified_exact_gap = None

    theta_rad = th_urad * 1e-6
    metrics = evaluate_linear_solution(Rx, x0, theta_rad, k_max, u_max_rad, corrector_names)
    lb_rms_m = float(np.sqrt(max(0.0, obj_bound_mm2) / m) * 1e-3)
    rms_gap = (
        max(0.0, (metrics["lin_rms_m"] - lb_rms_m) / max(1e-15, metrics["lin_rms_m"]))
        if sol_count > 0
        else None
    )

    verified_optimal = bool(
        status == GRB.OPTIMAL
        and sol_count > 0
        and verified_exact_gap is not None
        and verified_exact_gap <= mip_gap + 1e-6
    )
    classification = (
        "verified_optimal"
        if verified_optimal
        else ("feasible_incumbent" if sol_count > 0 else "no_incumbent")
    )

    info = {
        "method": "gurobi_benders_warm" if warm_active is not None else "gurobi_benders_cold",
        "warm_started": bool(warm_active is not None),
        "gurobi_status": status,
        "gurobi_status_name": status_name,
        "sol_count": sol_count,
        "solution_classification": classification,
        "verified_optimal": verified_optimal,
        "num_vars": int(model.NumVars),
        "num_constrs_initial": int(n_init_cuts + 1),
        "num_qnz": int(model.NumQNZs),
        "node_count": float(model.NodeCount),
        "n_lazy_cuts": int(n_lazy),
        "build_and_root_time_s": float(t_build),
        "solver_wall_time_s": float(t_solve),
        "gurobi_runtime_s": float(model.Runtime),
        "total_wall_time_s": float(t_total),
        "time_limit_s": float(time_limit_s),
        "mip_gap_target": float(mip_gap),
        "cont_relaxation_obj_mm2": float(obj_rel),
        "gurobi_obj_val_mm2": gurobi_obj_mm2,
        "gurobi_obj_bound_mm2": obj_bound_mm2,
        "obj_eval_discrepancy_mm2": obj_err_mm2,
        "gurobi_mip_gap": gurobi_mip_gap,
        "verified_exact_l2_gap": verified_exact_gap,
        "lb_rms_m": lb_rms_m,
        "verified_rms_gap": rms_gap,
        **metrics,
    }
    model.dispose()
    env.dispose()
    return theta_rad, info


def solve_gurobi_direct_gram_miqp(
    Rx: np.ndarray,
    x0: np.ndarray,
    k_max: int,
    u_max_rad: float,
    time_limit_s: float = 30.0,
    mip_gap: float = 1e-6,
    threads: int = 4,
    corrector_names: np.ndarray | list[str] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Direct Gram-matrix MIQP formulation (2 * n variables) for small-subproblem cross-checking.

    Requires a valid Gurobi Optimizer license supporting quadratic objectives of size 2 * n.
    """
    _require_gurobi()
    m, n = Rx.shape
    R_mm = Rx * 1e-3
    x0_mm = x0 * 1e3
    u_urad = u_max_rad * 1e6

    t0 = time.perf_counter()
    Q = R_mm.T @ R_mm
    Q = 0.5 * (Q + Q.T)
    min_eig = float(np.linalg.eigvalsh(Q).min())
    if min_eig < 0:
        Q = Q + (-min_eig + 1e-12) * np.eye(n)
    c = 2.0 * (R_mm.T @ x0_mm)
    const = float(x0_mm @ x0_mm)

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    model = gp.Model("sparse_orbit_direct_miqp", env=env)
    model.setParam("TimeLimit", time_limit_s)
    model.setParam("MIPGap", mip_gap)
    model.setParam("Threads", threads)
    model.setParam("Seed", 0)

    theta = model.addMVar(n, lb=-u_urad, ub=u_urad, name="theta")
    z = model.addMVar(n, vtype=GRB.BINARY, name="z")
    model.addConstr(theta <= u_urad * z, name="ub_link")
    model.addConstr(theta >= -u_urad * z, name="lb_link")
    model.addConstr(z.sum() <= k_max, name="card")
    model.setObjective(theta @ Q @ theta + c @ theta + const, GRB.MINIMIZE)

    t1 = time.perf_counter()
    model.optimize()
    t_solve = time.perf_counter() - t1
    t_total = time.perf_counter() - t0

    status = int(model.Status)
    sol_count = int(model.SolCount)
    z_sol = np.asarray(z.X, dtype=float) if sol_count > 0 else np.zeros(n)
    th_urad = np.where(z_sol > 0.5, np.asarray(theta.X, dtype=float), 0.0) if sol_count > 0 else np.zeros(n)
    theta_rad = th_urad * 1e-6
    metrics = evaluate_linear_solution(Rx, x0, theta_rad, k_max, u_max_rad, corrector_names)
    obj_bound_mm2 = float(model.ObjBound)
    gurobi_obj_mm2 = float(model.ObjVal) if sol_count > 0 else None
    gurobi_mip_gap = float(model.MIPGap) if sol_count > 0 else None
    verified_exact_gap = (
        max(0.0, (metrics["lin_obj_mm2"] - obj_bound_mm2) / max(1e-12, metrics["lin_obj_mm2"]))
        if sol_count > 0
        else None
    )
    verified_optimal = bool(
        status == GRB.OPTIMAL
        and sol_count > 0
        and verified_exact_gap is not None
        and verified_exact_gap <= mip_gap + 1e-6
    )

    info = {
        "method": "gurobi_direct_gram_miqp",
        "gurobi_status": status,
        "gurobi_status_name": GRB_STATUS_NAMES.get(status, f"STATUS_{status}"),
        "sol_count": sol_count,
        "solution_classification": "verified_optimal" if verified_optimal else "feasible_incumbent",
        "verified_optimal": verified_optimal,
        "num_vars": int(model.NumVars),
        "num_constrs": int(model.NumConstrs),
        "num_qnz": int(model.NumQNZs),
        "node_count": float(model.NodeCount),
        "solver_wall_time_s": float(t_solve),
        "gurobi_runtime_s": float(model.Runtime),
        "total_wall_time_s": float(t_total),
        "gurobi_obj_val_mm2": gurobi_obj_mm2,
        "gurobi_obj_bound_mm2": obj_bound_mm2,
        "gurobi_mip_gap": gurobi_mip_gap,
        "verified_exact_l2_gap": verified_exact_gap,
        "lb_rms_m": float(np.sqrt(max(0.0, obj_bound_mm2) / m) * 1e-3),
        **metrics,
    }
    model.dispose()
    env.dispose()
    return theta_rad, info
