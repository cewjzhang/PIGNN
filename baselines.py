import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize

from mechanics import (
    assemble_equilibrium_matrix_np,
    compute_force_finding_residual_np,
    compute_form_finding_state_np,
    compute_form_finding_errors,
    compute_rank_diagnostics,
    compute_tangent_stiffness_diagnostics,
    evaluate_force_finding_feasibility,
    evaluate_form_finding_feasibility,
)
from structures import StructureData


@dataclass
class BaselineResult:
    case: str
    method: str
    repeat: int
    success: bool
    iterations: Optional[int]
    time_sec: float
    R_eq: float
    coords: np.ndarray
    q: np.ndarray
    L: Optional[np.ndarray] = None
    N: Optional[np.ndarray] = None
    feasibility: Optional[Dict[str, object]] = None
    errors: Optional[Dict[str, float]] = None
    rank_diag: Optional[Dict[str, int]] = None
    stiff_diag: Optional[Dict[str, object]] = None


def form_finding_loss_and_grad_np(
    struct: StructureData, X: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    dX = struct.C @ X
    L = np.linalg.norm(dX, axis=1)
    L_safe = np.maximum(L, 1e-15)
    t = dX / L_safe[:, None]
    N = struct.N0 + struct.EA * (L - struct.L0) / struct.L0
    q = N / L_safe
    r_nodal = struct.C.T @ (dX * q[:, None])

    nd = float(X.size)
    denom_sq = nd * (struct.F_star ** 2)
    loss = float(np.sum(r_nodal * r_nodal) / denom_sq)
    R_eq = float(np.sqrt(loss))


    dr = struct.C @ r_nodal
    proj = np.sum(t * dr, axis=1, keepdims=True)
    k_ax = (struct.EA / struct.L0)[:, None]
    q_col = q[:, None]
    df = k_ax * proj * t + q_col * (dr - proj * t)
    grad_X = (2.0 / denom_sq) * (struct.C.T @ df) * struct.mask
    return loss, grad_X, L, N, q, R_eq


def run_force_direct_adam(
    struct: StructureData,
    repeat: int = 1,
    max_epochs: int = 10000,
    R_tol: float = 2e-3,
    lr: float = 1e-3,
    compute_diagnostics: bool = False,
) -> BaselineResult:
    t0 = time.perf_counter()
    A0 = assemble_equilibrium_matrix_np(struct.C, struct.coords)
    tau = struct.member_types.astype(np.float64)
    b = len(tau)
    nd = float(3 * struct.coords.shape[0])
    denom_sq = nd * (struct.L_star ** 2)


    rho = np.ones(b, dtype=np.float64)
    m = np.zeros(b, dtype=np.float64)
    v = np.zeros(b, dtype=np.float64)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    success = False
    rep_iter: Optional[int] = None
    rep_time = 0.0
    rep_R = float("inf")
    rep_q = tau.copy()

    for step in range(1, max_epochs + 1):
        abs_rho = np.abs(rho)
        mean_abs = float(np.mean(abs_rho)) + 1e-12
        q = (tau * abs_rho) / mean_abs

        r = A0 @ q
        grad_q = (2.0 / denom_sq) * (A0.T @ r)

        dot_qg = float(np.dot(q, grad_q))
        grad_abs = (tau * grad_q - dot_qg / float(b)) / mean_abs
        grad_rho = grad_abs * np.where(rho >= 0.0, 1.0, -1.0)

        m = beta1 * m + (1.0 - beta1) * grad_rho
        v = beta2 * v + (1.0 - beta2) * (grad_rho * grad_rho)
        m_hat = m / (1.0 - beta1 ** step)
        v_hat = v / (1.0 - beta2 ** step)
        rho = rho - lr * m_hat / (np.sqrt(v_hat) + eps)


        abs_rho = np.abs(rho)
        q_new = (tau * abs_rho) / (float(np.mean(abs_rho)) + 1e-12)
        _, R_eq = compute_force_finding_residual_np(struct, A0, q_new)

        if R_eq <= R_tol and evaluate_force_finding_feasibility(struct, q_new):
            success = True
            rep_iter = step
            rep_time = time.perf_counter() - t0
            rep_R = R_eq
            rep_q = q_new.copy()
            break

        if step == max_epochs:
            rep_time = time.perf_counter() - t0
            rep_R = R_eq
            rep_q = q_new.copy()

    rank_diag = compute_rank_diagnostics(struct, struct.coords) if compute_diagnostics else None
    stiff_diag = compute_tangent_stiffness_diagnostics(struct, struct.coords, rep_q) if compute_diagnostics else None

    return BaselineResult(
        case=struct.name,
        method="Direct Adam",
        repeat=repeat,
        success=success,
        iterations=rep_iter,
        time_sec=rep_time,
        R_eq=rep_R,
        coords=struct.coords.copy(),
        q=rep_q,
        rank_diag=rank_diag,
        stiff_diag=stiff_diag,
    )


def run_force_qp(
    struct: StructureData,
    repeat: int = 1,
    R_tol: float = 2e-3,
    compute_diagnostics: bool = False,
) -> BaselineResult:
    t0 = time.perf_counter()
    A0 = assemble_equilibrium_matrix_np(struct.C, struct.coords)
    tau = struct.member_types.astype(np.float64)
    b = len(tau)
    nd = float(3 * struct.coords.shape[0])
    denom_sq = nd * (struct.L_star ** 2)


    A_signed = A0 * tau[None, :]
    P_dense = (2.0 / denom_sq) * (A_signed.T @ A_signed)
    P_dense = 0.5 * (P_dense + P_dense.T)

    used_osqp = False
    try:
        import osqp

        P_csc = sparse.csc_matrix(sparse.triu(P_dense))
        q_vec = np.zeros(b, dtype=np.float64)

        A_con = sparse.vstack([sparse.eye(b, format="csc"), sparse.csc_matrix(np.ones((1, b)))], format="csc")
        l_con = np.concatenate([np.full(b, 1e-6), np.array([float(b)])])
        u_con = np.concatenate([np.full(b, np.inf), np.array([float(b)])])

        prob = osqp.OSQP()
        prob.setup(
            P=P_csc,
            q=q_vec,
            A=A_con,
            l=l_con,
            u=u_con,
            eps_abs=1e-12,
            eps_rel=1e-12,
            max_iter=200000,
            verbose=False,
        )
        res = prob.solve()
        a = np.asarray(res.x, dtype=np.float64)
        iters = int(res.info.iter)
        used_osqp = True
    except ImportError:

        def obj(a_vec):
            val = 0.5 * float(a_vec @ (P_dense @ a_vec))
            grad = P_dense @ a_vec
            return val, grad

        res = minimize(
            obj,
            x0=np.ones(b, dtype=np.float64),
            jac=True,
            method="SLSQP",
            bounds=[(1e-6, None)] * b,
            constraints=[{"type": "eq", "fun": lambda x: np.sum(x) - float(b), "jac": lambda x: np.ones(b)}],
            options={"ftol": 1e-15, "maxiter": 2000},
        )
        a = np.asarray(res.x, dtype=np.float64)
        iters = int(res.nit)

    q_sol = tau * a

    q_sol = q_sol / np.mean(np.abs(q_sol))
    _, R_eq = compute_force_finding_residual_np(struct, A0, q_sol)
    elapsed = time.perf_counter() - t0
    success = bool(R_eq <= R_tol and evaluate_force_finding_feasibility(struct, q_sol))

    rank_diag = compute_rank_diagnostics(struct, struct.coords) if compute_diagnostics else None
    stiff_diag = compute_tangent_stiffness_diagnostics(struct, struct.coords, q_sol) if compute_diagnostics else None

    return BaselineResult(
        case=struct.name,
        method="Direct QP" + ("" if used_osqp else " (SciPy fallback)"),
        repeat=repeat,
        success=success,
        iterations=iters,
        time_sec=elapsed,
        R_eq=R_eq,
        coords=struct.coords.copy(),
        q=q_sol,
        rank_diag=rank_diag,
        stiff_diag=stiff_diag,
    )


def run_force_svd_lp(
    struct: StructureData,
    repeat: int = 1,
    R_tol: float = 2e-3,
    svd_cutoff: float = 1e-10,
    compute_diagnostics: bool = False,
) -> BaselineResult:
    t0 = time.perf_counter()
    A0 = assemble_equilibrium_matrix_np(struct.C, struct.coords)
    tau = struct.member_types.astype(np.float64)
    b = len(tau)

    _, svals, Vt = np.linalg.svd(A0, full_matrices=True)
    rank = int(np.sum(svals > svd_cutoff * svals[0]))
    V_null = Vt[rank:].T
    s_dim = V_null.shape[1]

    if s_dim == 0:
        elapsed = time.perf_counter() - t0
        return BaselineResult(
            case=struct.name,
            method="SVD/null-space",
            repeat=repeat,
            success=False,
            iterations=0,
            time_sec=elapsed,
            R_eq=float("inf"),
            coords=struct.coords.copy(),
            q=np.zeros(b, dtype=np.float64),
        )


    B_signed = tau[:, None] * V_null
    c_obj = np.zeros(s_dim, dtype=np.float64)
    A_ub = -B_signed
    b_ub = np.full(b, -1e-6, dtype=np.float64)
    A_eq = np.sum(B_signed, axis=0, keepdims=True)
    b_eq = np.array([float(b)], dtype=np.float64)

    lp_res = linprog(
        c=c_obj,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(None, None),
        method="highs",
    )

    if lp_res.success:
        q_sol = V_null @ lp_res.x
        q_sol = q_sol / np.mean(np.abs(q_sol))
        _, R_eq = compute_force_finding_residual_np(struct, A0, q_sol)
        success = bool(R_eq <= R_tol and evaluate_force_finding_feasibility(struct, q_sol))
    else:
        q_sol = np.zeros(b, dtype=np.float64)
        R_eq = float("inf")
        success = False

    elapsed = time.perf_counter() - t0
    rank_diag = compute_rank_diagnostics(struct, struct.coords) if compute_diagnostics else None
    stiff_diag = (
        compute_tangent_stiffness_diagnostics(struct, struct.coords, q_sol)
        if (compute_diagnostics and success)
        else None
    )

    return BaselineResult(
        case=struct.name,
        method="SVD/null-space",
        repeat=repeat,
        success=success,
        iterations=int(lp_res.nit) if lp_res.success else 0,
        time_sec=elapsed,
        R_eq=R_eq,
        coords=struct.coords.copy(),
        q=q_sol,
        rank_diag=rank_diag,
        stiff_diag=stiff_diag,
    )


def run_form_direct_adam(
    struct: StructureData,
    repeat: int = 1,
    max_epochs: int = 25000,
    R_tol: float = 5e-2,
    lr_init: float = 1e-3,
    lr_late: float = 1e-4,
    lr_switch_step: int = 15000,
    disp_limit: float = 250.0,
    L_ref: Optional[np.ndarray] = None,
    N_ref: Optional[np.ndarray] = None,
    compute_diagnostics: bool = False,
) -> BaselineResult:
    t0 = time.perf_counter()
    X0 = struct.coords.copy()
    mask = struct.mask
    U_tilde = np.zeros_like(X0)
    m = np.zeros_like(X0)
    v = np.zeros_like(X0)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    idx1, idx2, idx4 = struct.frame_nodes

    success = False
    rep_iter: Optional[int] = None
    rep_time = 0.0
    rep_R = float("inf")
    rep_X = X0.copy()
    rep_L = struct.L0.copy()
    rep_N = struct.N0.copy()
    rep_q = struct.N0 / struct.L0
    rep_feas = None

    for step in range(1, max_epochs + 1):
        th = np.tanh(U_tilde)
        X = X0 + disp_limit * mask * th
        _, grad_X, _, _, _, _ = form_finding_loss_and_grad_np(struct, X)
        grad_u = grad_X * (disp_limit * mask * (1.0 - th * th))

        lr = lr_init if step <= lr_switch_step else lr_late
        m = beta1 * m + (1.0 - beta1) * grad_u
        v = beta2 * v + (1.0 - beta2) * (grad_u * grad_u)
        m_hat = m / (1.0 - beta1 ** step)
        v_hat = v / (1.0 - beta2 ** step)
        U_tilde = (U_tilde - lr * m_hat / (np.sqrt(v_hat) + eps)) * mask

        X_new = X0 + disp_limit * mask * np.tanh(U_tilde)
        if X_new[idx2, 0] < 1e-6:
            X_new[idx2, 0] = 1e-6
        if X_new[idx4, 1] < 1e-6:
            X_new[idx4, 1] = 1e-6

        L, N, q, _, R_eq = compute_form_finding_state_np(struct, X_new)
        if R_eq <= R_tol:
            feas = evaluate_form_finding_feasibility(struct, X_new, N)
            if feas["feasible"]:
                success = True
                rep_iter = step
                rep_time = time.perf_counter() - t0
                rep_R = R_eq
                rep_X, rep_L, rep_N, rep_q, rep_feas = X_new.copy(), L.copy(), N.copy(), q.copy(), feas
                break

        if step == max_epochs:
            rep_time = time.perf_counter() - t0
            rep_R = R_eq
            rep_X, rep_L, rep_N, rep_q = X_new.copy(), L.copy(), N.copy(), q.copy()
            rep_feas = evaluate_form_finding_feasibility(struct, X_new, N)

    errors = compute_form_finding_errors(rep_L, rep_N, L_ref, N_ref) if (L_ref is not None and N_ref is not None) else None
    rank_diag = compute_rank_diagnostics(struct, rep_X) if compute_diagnostics else None
    stiff_diag = compute_tangent_stiffness_diagnostics(struct, rep_X, rep_q, rep_N) if compute_diagnostics else None

    return BaselineResult(
        case=struct.name,
        method="Direct Adam",
        repeat=repeat,
        success=success,
        iterations=rep_iter,
        time_sec=rep_time,
        R_eq=rep_R,
        coords=rep_X,
        q=rep_q,
        L=rep_L,
        N=rep_N,
        feasibility=rep_feas,
        errors=errors,
        rank_diag=rank_diag,
        stiff_diag=stiff_diag,
    )


def run_form_lbfgsb(
    struct: StructureData,
    repeat: int = 1,
    R_tol: float = 5e-2,
    maxiter: int = 20000,
    maxfun: int = 80000,
    disp_limit: float = 250.0,
    L_ref: Optional[np.ndarray] = None,
    N_ref: Optional[np.ndarray] = None,
    compute_diagnostics: bool = False,
) -> BaselineResult:
    t0 = time.perf_counter()
    X0 = struct.coords.copy()
    free_idx = np.flatnonzero(struct.mask.ravel() > 0.5)
    idx1, idx2, idx4 = struct.frame_nodes


    x0_flat = X0.ravel()
    lb_flat = x0_flat - disp_limit
    ub_flat = x0_flat + disp_limit
    lb_flat[3 * idx2 + 0] = max(lb_flat[3 * idx2 + 0], 1e-6)
    lb_flat[3 * idx4 + 1] = max(lb_flat[3 * idx4 + 1], 1e-6)
    bounds = list(zip(lb_flat[free_idx], ub_flat[free_idx]))

    class _TargetReached(Exception):
        pass

    captured = {"hit": False, "X": X0.copy(), "L": None, "N": None, "q": None, "R_eq": float("inf"), "feas": None, "it": 0}

    def unpack(u_free: np.ndarray) -> np.ndarray:
        x_flat = x0_flat.copy()
        x_flat[free_idx] = u_free
        return x_flat.reshape(X0.shape)

    def fun_and_grad(u_free: np.ndarray) -> Tuple[float, np.ndarray]:
        X = unpack(u_free)
        loss, grad_X, L, N, q, R_eq = form_finding_loss_and_grad_np(struct, X)
        if R_eq <= R_tol:
            feas = evaluate_form_finding_feasibility(struct, X, N)
            if feas["feasible"]:
                captured.update(hit=True, X=X.copy(), L=L.copy(), N=N.copy(), q=q.copy(), R_eq=R_eq, feas=feas)
                raise _TargetReached()
        return loss, grad_X.ravel()[free_idx]

    def cb(_xk: np.ndarray) -> None:
        captured["it"] += 1

    try:
        res = minimize(
            fun_and_grad,
            x0=x0_flat[free_idx].copy(),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            callback=cb,
            options={"maxiter": maxiter, "maxfun": maxfun, "ftol": 1e-15, "gtol": 1e-12},
        )
        X_end = unpack(res.x)
        L_end, N_end, q_end, _, R_end = compute_form_finding_state_np(struct, X_end)
        feas_end = evaluate_form_finding_feasibility(struct, X_end, N_end)
        success = bool(R_end <= R_tol and feas_end["feasible"])
        rep_iter = int(res.nit) if success else None
        rep_X, rep_L, rep_N, rep_q, rep_R, rep_feas = X_end, L_end, N_end, q_end, R_end, feas_end
    except _TargetReached:
        success = True
        rep_iter = captured["it"] + 1
        rep_X, rep_L, rep_N, rep_q, rep_R, rep_feas = (
            captured["X"], captured["L"], captured["N"], captured["q"], captured["R_eq"], captured["feas"]
        )

    elapsed = time.perf_counter() - t0
    errors = compute_form_finding_errors(rep_L, rep_N, L_ref, N_ref) if (L_ref is not None and N_ref is not None) else None
    rank_diag = compute_rank_diagnostics(struct, rep_X) if compute_diagnostics else None
    stiff_diag = compute_tangent_stiffness_diagnostics(struct, rep_X, rep_q, rep_N) if compute_diagnostics else None

    return BaselineResult(
        case=struct.name,
        method="L-BFGS-B",
        repeat=repeat,
        success=success,
        iterations=rep_iter,
        time_sec=elapsed,
        R_eq=rep_R,
        coords=rep_X,
        q=rep_q,
        L=rep_L,
        N=rep_N,
        feasibility=rep_feas,
        errors=errors,
        rank_diag=rank_diag,
        stiff_diag=stiff_diag,
    )


def run_form_dynamic_relaxation(
    struct: StructureData,
    repeat: int = 1,
    R_tol: float = 5e-2,
    dt: float = 1.4,
    vel_damp: float = 0.98,
    max_steps: int = 100000,
    disp_limit: float = 250.0,
    L_ref: Optional[np.ndarray] = None,
    N_ref: Optional[np.ndarray] = None,
    compute_diagnostics: bool = False,
) -> BaselineResult:
    t0 = time.perf_counter()
    X0 = struct.coords.copy()
    X = X0.copy()
    V = np.zeros_like(X)
    mask = struct.mask
    C = struct.C
    abs_C_T = np.abs(C).T
    L0 = struct.L0
    N0 = struct.N0
    EA = struct.EA
    nd = float(X.size)
    denom_res = float(np.sqrt(nd) * struct.F_star)
    idx1, idx2, idx4 = struct.frame_nodes
    lower = X0 - disp_limit
    upper = X0 + disp_limit

    prev_ke = -1.0
    success = False
    rep_iter: Optional[int] = None
    rep_X = X
    rep_L = L0.copy()
    rep_N = N0.copy()
    rep_q = N0 / L0
    rep_R = float("inf")
    rep_feas = None

    for step in range(1, max_steps + 1):
        dX = C @ X
        L = np.linalg.norm(dX, axis=1)
        N = N0 + EA * (L - L0) / L0
        q = N / np.maximum(L, 1e-15)
        f_int = -(C.T @ (dX * q[:, None]))

        k_mem = EA / L0 + np.abs(q)
        M = 2.0 * (abs_C_T @ k_mem)[:, None]
        V_new = (vel_damp * V + dt * (f_int * mask) / M) * mask
        ke = 0.5 * float(np.sum(M * V_new * V_new))

        if prev_ke >= 0.0 and ke < prev_ke:
            V_new.fill(0.0)
            prev_ke = -1.0
        else:
            prev_ke = ke

        X = np.clip(X + dt * V_new, lower, upper)
        if X[idx2, 0] < 1e-6:
            X[idx2, 0] = 1e-6
        if X[idx4, 1] < 1e-6:
            X[idx4, 1] = 1e-6
        V = V_new

        L_new, N_new, q_new, _, R_eq = compute_form_finding_state_np(struct, X)
        if R_eq <= R_tol:
            feas = evaluate_form_finding_feasibility(struct, X, N_new)
            if feas["feasible"]:
                success = True
                rep_iter = step
                rep_X, rep_L, rep_N, rep_q, rep_R, rep_feas = X.copy(), L_new.copy(), N_new.copy(), q_new.copy(), R_eq, feas
                break

        if step == max_steps:
            rep_X, rep_L, rep_N, rep_q, rep_R = X.copy(), L_new.copy(), N_new.copy(), q_new.copy(), R_eq
            rep_feas = evaluate_form_finding_feasibility(struct, X, N_new)

    elapsed = time.perf_counter() - t0
    errors = compute_form_finding_errors(rep_L, rep_N, L_ref, N_ref) if (L_ref is not None and N_ref is not None) else None
    rank_diag = compute_rank_diagnostics(struct, rep_X) if compute_diagnostics else None
    stiff_diag = compute_tangent_stiffness_diagnostics(struct, rep_X, rep_q, rep_N) if compute_diagnostics else None

    return BaselineResult(
        case=struct.name,
        method="Dynamic relaxation",
        repeat=repeat,
        success=success,
        iterations=rep_iter,
        time_sec=elapsed,
        R_eq=rep_R,
        coords=rep_X,
        q=rep_q,
        L=rep_L,
        N=rep_N,
        feasibility=rep_feas,
        errors=errors,
        rank_diag=rank_diag,
        stiff_diag=stiff_diag,
    )
