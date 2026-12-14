from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from structures import StructureData, align_to_canonical_frame


def assemble_equilibrium_matrix_np(C: np.ndarray, X: np.ndarray) -> np.ndarray:
    dX = C @ X
    Ax = C.T * dX[:, 0][None, :]
    Ay = C.T * dX[:, 1][None, :]
    Az = C.T * dX[:, 2][None, :]
    return np.vstack([Ax, Ay, Az])


def compute_form_finding_state_np(
    struct: StructureData, X: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    dX = struct.C @ X
    L = np.linalg.norm(dX, axis=1)
    N = struct.N0 + struct.EA * (L - struct.L0) / struct.L0
    q = N / np.maximum(L, 1e-15)

    r_nodal = struct.C.T @ (dX * q[:, None])
    nd = X.size
    r_norm = float(np.linalg.norm(r_nodal))
    R_eq = r_norm / (np.sqrt(nd) * struct.F_star)
    return L, N, q, r_nodal, R_eq


def compute_force_finding_residual_np(
    struct: StructureData, A0: np.ndarray, q: np.ndarray
) -> Tuple[np.ndarray, float]:
    r = A0 @ q
    nd = 3 * struct.coords.shape[0]
    R_eq = float(np.linalg.norm(r)) / (np.sqrt(nd) * struct.L_star)
    return r, R_eq


def compute_form_finding_state_torch(
    C: torch.Tensor,
    X: torch.Tensor,
    L0: torch.Tensor,
    N0: torch.Tensor,
    EA: torch.Tensor,
    F_star: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dX = C @ X
    L = torch.linalg.norm(dX, dim=1)
    N = N0 + EA * (L - L0) / L0
    q = N / torch.clamp(L, min=1e-12)
    r_nodal = C.T @ (dX * q.unsqueeze(1))
    nd = X.numel()

    R_eq_sq = torch.sum(r_nodal * r_nodal) / (nd * (F_star ** 2))
    R_eq = torch.sqrt(R_eq_sq + 0.0)
    return L, N, q, R_eq, R_eq_sq


def evaluate_form_finding_feasibility(
    struct: StructureData, X: np.ndarray, N: np.ndarray, eta_N: float = 1e-8
) -> Dict[str, object]:
    cables = struct.member_types == 1
    struts = struct.member_types == -1
    N_c = N[cables]
    N_s = N[struts]
    margin = eta_N * struct.F_star

    N_c_min = float(np.min(N_c))
    N_s_max = float(np.max(N_s))
    n_v_cable = int(np.sum(N_c < margin))
    n_v_strut = int(np.sum(N_s > -margin))
    n_v = n_v_cable + n_v_strut

    idx1, idx2, idx4 = struct.frame_nodes
    frame_ok = bool((X[idx2, 0] > 0.0) and (X[idx4, 1] > 0.0))
    feasible = bool((n_v == 0) and frame_ok)
    return {
        "feasible": feasible,
        "frame_ok": frame_ok,
        "N_c_min": N_c_min,
        "N_s_max": N_s_max,
        "n_v": n_v,
        "n_v_cable": n_v_cable,
        "n_v_strut": n_v_strut,
    }


def evaluate_force_finding_feasibility(
    struct: StructureData, q: np.ndarray, eps: float = 0.0
) -> bool:
    cables = struct.member_types == 1
    struts = struct.member_types == -1
    if not np.all(np.isfinite(q)):
        return False
    return bool(np.all(q[cables] > eps) and np.all(q[struts] < -eps))


def compute_form_finding_errors(
    L: np.ndarray, N: np.ndarray, L_ref: np.ndarray, N_ref: np.ndarray
) -> Dict[str, float]:
    eta_k = np.abs(L - L_ref) / L_ref
    xi_k = np.abs(N - N_ref) / np.abs(N_ref)
    mape_l = float(100.0 * np.mean(eta_k))
    mape_N = float(100.0 * np.mean(xi_k))

    N_rms_ref = float(np.sqrt(np.mean(N_ref ** 2)))
    e_k_N = np.abs(N - N_ref) / N_rms_ref
    E_N2 = float(100.0 * np.linalg.norm(N - N_ref) / np.linalg.norm(N_ref))
    E_Nmax = float(100.0 * np.max(e_k_N))
    E_N95 = float(100.0 * np.percentile(e_k_N, 95, method="linear"))
    return {
        "MAPE_l": mape_l,
        "MAPE_N": mape_N,
        "E_N2": E_N2,
        "E_Nmax": E_Nmax,
        "E_N95": E_N95,
    }


def kabsch_align(X: np.ndarray, X_ref: np.ndarray) -> np.ndarray:
    mu_X = X.mean(axis=0)
    mu_ref = X_ref.mean(axis=0)
    Xc = X - mu_X
    Rc = X_ref - mu_ref
    H = Xc.T @ Rc
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    Q = Vt.T @ D @ U.T
    t = mu_ref - mu_X @ Q.T
    return X @ Q.T + t


@dataclass
class DRResult:
    coords: np.ndarray
    L: np.ndarray
    N: np.ndarray
    q: np.ndarray
    R_eq: float
    iterations: int
    converged: bool


def run_dynamic_relaxation_reference(
    struct: StructureData,
    mass: float = 1.0,
    dt: float = 0.4,
    damping: float = 1.0,
    max_steps: int = 150000,
    tol: float = 1e-10,
) -> DRResult:
    X = struct.coords.copy()
    V = np.zeros_like(X)
    C = struct.C
    L0 = struct.L0
    N0 = struct.N0
    EA = struct.EA
    nd = X.size
    denom_res = np.sqrt(nd) * struct.F_star
    step_cap = float(np.max(L0)) / 5.0
    decay = 1.0 - dt * damping / mass
    gain = dt / mass

    prev_ke = 0.0

    for it in range(1, max_steps + 1):
        dX = C @ X
        L = np.linalg.norm(dX, axis=1)
        N = N0 + EA * (L - L0) / L0
        q = N / np.maximum(L, 1e-15)
        f_int = -(C.T @ (dX * q[:, None]))
        R_eq = float(np.linalg.norm(f_int)) / denom_res
        if R_eq <= tol:
            X = align_to_canonical_frame(X, *struct.frame_nodes)
            L, N, q, _, R_eq = compute_form_finding_state_np(struct, X)
            return DRResult(X, L, N, q, R_eq, it - 1, True)

        V_new = decay * V + gain * f_int
        ke = float(np.sum(V_new * V_new))
        peak = ke < prev_ke

        step = dt * V_new
        max_step = float(np.max(np.linalg.norm(step, axis=1)))
        if max_step > step_cap:
            step = step * (step_cap / max_step)

        X = X + step
        if peak:
            V_new.fill(0.0)
            prev_ke = 0.0
        else:
            prev_ke = ke
        V = V_new

    X = align_to_canonical_frame(X, *struct.frame_nodes)
    L, N, q, _, R_eq = compute_form_finding_state_np(struct, X)
    return DRResult(X, L, N, q, R_eq, max_steps, R_eq <= tol)


def compute_rank_diagnostics(
    struct: StructureData, X: np.ndarray, rel_cutoff: float = 1e-3
) -> Dict[str, int]:
    A = assemble_equilibrium_matrix_np(struct.C, X) / struct.L_star
    svals = np.linalg.svd(A, compute_uv=False)
    r_A = int(np.sum(svals > rel_cutoff * svals[0]))
    n = X.shape[0]
    b = struct.edges.shape[0]
    s = b - r_A
    nu = 3 * n - r_A
    m = nu - 6
    return {
        "rows": 3 * n,
        "cols": b,
        "r_A": r_A,
        "s": s,
        "nu": nu,
        "m": m,
    }


def compute_tangent_stiffness_diagnostics(
    struct: StructureData,
    X: np.ndarray,
    q: np.ndarray,
    N: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    n = X.shape[0]
    b = struct.edges.shape[0]
    K_T = np.zeros((3 * n, 3 * n), dtype=np.float64)

    if struct.task == "form":
        EA = struct.EA
        L0 = struct.L0
    else:

        EA = np.where(struct.member_types == 1, 100.0 * struct.F_star, 1000.0 * struct.F_star)
        L0 = struct.L0

    I3 = np.eye(3, dtype=np.float64)
    for k in range(b):
        i, j = int(struct.edges[k, 0]), int(struct.edges[k, 1])
        vec = X[i] - X[j]
        lk = float(np.linalg.norm(vec))
        t_k = vec / lk
        tt = np.outer(t_k, t_k)
        qk = float(q[k]) if N is None else float(N[k] / lk)
        D_k = (EA[k] / L0[k]) * tt + qk * (I3 - tt)

        si = slice(3 * i, 3 * i + 3)
        sj = slice(3 * j, 3 * j + 3)
        K_T[si, si] += D_k
        K_T[sj, sj] += D_k
        K_T[si, sj] -= D_k
        K_T[sj, si] -= D_k


    Xc = X - X.mean(axis=0, keepdims=True)
    R_modes = np.zeros((3 * n, 6), dtype=np.float64)
    for i in range(n):
        xi, yi, zi = Xc[i]

        R_modes[3 * i + 0, 0] = 1.0
        R_modes[3 * i + 1, 1] = 1.0
        R_modes[3 * i + 2, 2] = 1.0

        R_modes[3 * i : 3 * i + 3, 3] = [0.0, -zi, yi]
        R_modes[3 * i : 3 * i + 3, 4] = [zi, 0.0, -xi]
        R_modes[3 * i : 3 * i + 3, 5] = [-yi, xi, 0.0]


    U, _, _ = np.linalg.svd(R_modes, full_matrices=True)
    P = U[:, 6:]


    K_hat = (struct.L_star / struct.F_star) * (P.T @ K_T @ P)
    K_hat = 0.5 * (K_hat + K_hat.T)
    eigvals = np.linalg.eigvalsh(K_hat)

    tau_K = 1e-8 * max(1.0, float(np.max(np.abs(eigvals))))
    n_neg = int(np.sum(eigvals < -tau_K))
    n_zero = int(np.sum(np.abs(eigvals) <= tau_K))
    lam_min = float(eigvals[0])
    positive_definite = bool(lam_min > tau_K)
    return {
        "lam_min": lam_min,
        "lam_max": float(eigvals[-1]),
        "n_neg": n_neg,
        "n_zero": n_zero,
        "positive_definite": positive_definite,
        "tau_K": tau_K,
    }
