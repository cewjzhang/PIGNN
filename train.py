import random
import time
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch

from mechanics import (
    assemble_equilibrium_matrix_np,
    compute_form_finding_errors,
    compute_form_finding_state_torch,
    compute_rank_diagnostics,
    compute_tangent_stiffness_diagnostics,
    evaluate_form_finding_feasibility,
)
from models import (
    ForceFindingMeanPoolingPIGNN,
    ForceFindingPIGNN,
    ForceFindingPINN,
    FormFindingPIGNN,
    FormFindingPINN,
)
from structures import StructureData, normalize_coordinates


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def build_directed_edge_index(edges: np.ndarray, device: torch.device) -> torch.Tensor:
    u = edges[:, 0]
    v = edges[:, 1]
    src = np.concatenate([u, v])
    dst = np.concatenate([v, u])
    return torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long, device=device)


@dataclass
class RunResult:
    seed: int
    method: str
    case: str
    success: bool
    reported_epoch: int
    reported_time: float
    R_eq: float
    coords: np.ndarray
    q: np.ndarray
    L: Optional[np.ndarray] = None
    N: Optional[np.ndarray] = None
    feasibility: Optional[Dict[str, object]] = None
    errors: Optional[Dict[str, float]] = None
    rank_diag: Optional[Dict[str, int]] = None
    stiff_diag: Optional[Dict[str, object]] = None
    residual_history: Optional[np.ndarray] = None
    time_history: Optional[np.ndarray] = None
    feasibility_history: Optional[np.ndarray] = None


def train_force_finding(
    struct: StructureData,
    method: str,
    seed: int,
    max_epochs: int = 10000,
    R_tol: float = 2e-3,
    lr: float = 1e-4,
    norm_mode: str = "mean_max_span",
    device_str: str = "cuda",
    record_full_budget: bool = True,
    compute_diagnostics: bool = False,
) -> RunResult:
    torch.set_default_dtype(torch.float64)
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")

    A0_np = assemble_equilibrium_matrix_np(struct.C, struct.coords)
    A0 = torch.tensor(A0_np, dtype=torch.float64, device=device)
    tau = torch.tensor(struct.member_types.astype(np.float64), dtype=torch.float64, device=device)
    nd = 3 * struct.coords.shape[0]
    b = struct.edges.shape[0]
    denom_sq = float(nd * (struct.L_star ** 2))

    if method == "PINN":
        s_np = -1.0 + 2.0 * np.arange(b, dtype=np.float64) / float(b - 1)
        s_in = torch.tensor(s_np[:, None], dtype=torch.float64, device=device)
    else:
        z_np = normalize_coordinates(struct.coords, mode=norm_mode)
        z = torch.tensor(z_np, dtype=torch.float64, device=device)
        edge_index = build_directed_edge_index(struct.edges, device)
        member_endpoints = torch.tensor(struct.edges, dtype=torch.long, device=device)

    set_all_seeds(seed)
    if method == "PINN":
        model = ForceFindingPINN().to(device=device, dtype=torch.float64)
    elif method == "PIGNN":
        model = ForceFindingPIGNN().to(device=device, dtype=torch.float64)
    elif method == "Mean-pooling PIGNN":
        model = ForceFindingMeanPoolingPIGNN().to(device=device, dtype=torch.float64)
    else:
        raise ValueError(f"Unknown force-finding method: {method}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    time_hist = np.empty(max_epochs, dtype=np.float64)
    res_hist = np.empty(max_epochs, dtype=np.float64)
    feas_hist = np.empty(max_epochs, dtype=bool)
    q_hist = torch.empty((max_epochs, b), dtype=torch.float64, device=device)

    def forward_and_eval():
        if method == "PINN":
            q = model(s_in, tau)
        else:
            q = model(z, edge_index, member_endpoints, tau)
        r = A0 @ q
        loss = torch.sum(r * r) / denom_sq
        R_eq = torch.sqrt(loss)
        return q, R_eq, loss

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        _, _, loss = forward_and_eval()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            q_eval, R_eq_eval, _ = forward_and_eval()
            feas_tensor = torch.all(torch.isfinite(q_eval)) & torch.all((tau * q_eval) > 0.0)
            idx = epoch - 1
            q_hist[idx] = q_eval
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_e = time.perf_counter() - t0
            r_val = float(R_eq_eval.item())
            is_feas = bool(feas_tensor.item())
            time_hist[idx] = t_e
            res_hist[idx] = r_val
            feas_hist[idx] = is_feas

            if (not record_full_budget) and is_feas and (r_val <= R_tol):
                time_hist = time_hist[:epoch]
                res_hist = res_hist[:epoch]
                feas_hist = feas_hist[:epoch]
                q_hist = q_hist[:epoch]
                break

    qualifying = np.flatnonzero((res_hist <= R_tol) & feas_hist)
    if qualifying.size > 0:
        found = True
        sel_idx = int(qualifying[0])
    else:
        found = False
        sel_idx = int(res_hist.shape[0] - 1)

    rep_epoch = sel_idx + 1
    rep_time = float(time_hist[sel_idx])
    rep_R_eq = float(res_hist[sel_idx])
    rep_q = q_hist[sel_idx].detach().cpu().numpy().copy()

    rank_diag = compute_rank_diagnostics(struct, struct.coords) if compute_diagnostics else None
    stiff_diag = compute_tangent_stiffness_diagnostics(struct, struct.coords, rep_q) if compute_diagnostics else None

    return RunResult(
        seed=seed,
        method=method,
        case=struct.name,
        success=found,
        reported_epoch=rep_epoch,
        reported_time=rep_time,
        R_eq=rep_R_eq,
        coords=struct.coords.copy(),
        q=rep_q,
        rank_diag=rank_diag,
        stiff_diag=stiff_diag,
        residual_history=res_hist,
        time_history=time_hist,
        feasibility_history=feas_hist,
    )


def train_form_finding(
    struct: StructureData,
    method: str,
    seed: int,
    max_epochs: int = 25000,
    R_tol: float = 5e-2,
    lr: float = 1e-4,
    s_u: float = 250.0,
    norm_mode: str = "mean_max_span",
    device_str: str = "cuda",
    record_full_budget: bool = True,
    L_ref: Optional[np.ndarray] = None,
    N_ref: Optional[np.ndarray] = None,
    compute_diagnostics: bool = False,
    pinn_activation: str = "tanh",
    pignn_encoder_activation: str = "relu",
    pignn_decoder_activation: str = "tanh",
) -> RunResult:
    torch.set_default_dtype(torch.float64)
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")

    z_np = normalize_coordinates(struct.coords, mode=norm_mode)
    z = torch.tensor(z_np, dtype=torch.float64, device=device)
    X_init = torch.tensor(struct.coords, dtype=torch.float64, device=device)
    mask = torch.tensor(struct.mask, dtype=torch.float64, device=device)
    C = torch.tensor(struct.C, dtype=torch.float64, device=device)
    L0 = torch.tensor(struct.L0, dtype=torch.float64, device=device)
    N0 = torch.tensor(struct.N0, dtype=torch.float64, device=device)
    EA = torch.tensor(struct.EA, dtype=torch.float64, device=device)
    F_star = struct.F_star
    tau = torch.tensor(struct.member_types.astype(np.float64), dtype=torch.float64, device=device)
    margin = 1e-8 * F_star
    _, idx2, idx4 = struct.frame_nodes
    n_nodes = struct.coords.shape[0]
    b = struct.edges.shape[0]

    edge_index = build_directed_edge_index(struct.edges, device) if method == "PIGNN" else None

    set_all_seeds(seed)
    if method == "PINN":
        model = FormFindingPINN(s_u=s_u, activation=pinn_activation).to(device=device, dtype=torch.float64)
    elif method == "PIGNN":
        model = FormFindingPIGNN(
            s_u=s_u,
            encoder_activation=pignn_encoder_activation,
            decoder_activation=pignn_decoder_activation,
        ).to(device=device, dtype=torch.float64)
    else:
        raise ValueError(f"Unknown form-finding method: {method}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    time_hist = np.empty(max_epochs, dtype=np.float64)
    res_hist = np.empty(max_epochs, dtype=np.float64)
    feas_hist = np.empty(max_epochs, dtype=bool)
    X_hist = torch.empty((max_epochs, n_nodes, 3), dtype=torch.float64, device=device)
    L_hist = torch.empty((max_epochs, b), dtype=torch.float64, device=device)
    N_hist = torch.empty((max_epochs, b), dtype=torch.float64, device=device)
    q_hist = torch.empty((max_epochs, b), dtype=torch.float64, device=device)

    def forward_and_eval():
        if method == "PINN":
            X = model(z, X_init, mask)
        else:
            X = model(z, edge_index, X_init, mask)
        L, N, q, R_eq, loss = compute_form_finding_state_torch(C, X, L0, N0, EA, F_star)
        return X, L, N, q, R_eq, loss

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        _, _, _, _, _, loss = forward_and_eval()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            X_e, L_e, N_e, q_e, R_eq_e, _ = forward_and_eval()
            feas_tensor = (
                torch.all(torch.isfinite(X_e))
                & torch.all(torch.isfinite(N_e))
                & torch.all((tau * N_e) >= margin)
                & (X_e[idx2, 0] > 0.0)
                & (X_e[idx4, 1] > 0.0)
            )
            idx = epoch - 1
            X_hist[idx] = X_e
            L_hist[idx] = L_e
            N_hist[idx] = N_e
            q_hist[idx] = q_e
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_e = time.perf_counter() - t0
            r_val = float(R_eq_e.item())
            is_feas = bool(feas_tensor.item())
            time_hist[idx] = t_e
            res_hist[idx] = r_val
            feas_hist[idx] = is_feas

            if (not record_full_budget) and is_feas and (r_val <= R_tol):
                time_hist = time_hist[:epoch]
                res_hist = res_hist[:epoch]
                feas_hist = feas_hist[:epoch]
                X_hist = X_hist[:epoch]
                L_hist = L_hist[:epoch]
                N_hist = N_hist[:epoch]
                q_hist = q_hist[:epoch]
                break

    qualifying = np.flatnonzero((res_hist <= R_tol) & feas_hist)
    if qualifying.size > 0:
        found = True
        sel_idx = int(qualifying[0])
    else:
        found = False
        sel_idx = int(res_hist.shape[0] - 1)

    rep_epoch = sel_idx + 1
    rep_time = float(time_hist[sel_idx])
    rep_R_eq = float(res_hist[sel_idx])
    rep_X = X_hist[sel_idx].detach().cpu().numpy().copy()
    rep_L = L_hist[sel_idx].detach().cpu().numpy().copy()
    rep_N = N_hist[sel_idx].detach().cpu().numpy().copy()
    rep_q = q_hist[sel_idx].detach().cpu().numpy().copy()
    rep_feas = evaluate_form_finding_feasibility(struct, rep_X, rep_N)

    errors = (
        compute_form_finding_errors(rep_L, rep_N, L_ref, N_ref)
        if (L_ref is not None and N_ref is not None)
        else None
    )
    rank_diag = compute_rank_diagnostics(struct, rep_X) if compute_diagnostics else None
    stiff_diag = (
        compute_tangent_stiffness_diagnostics(struct, rep_X, rep_q, rep_N)
        if compute_diagnostics
        else None
    )

    return RunResult(
        seed=seed,
        method=method,
        case=struct.name,
        success=found,
        reported_epoch=rep_epoch,
        reported_time=rep_time,
        R_eq=rep_R_eq,
        coords=rep_X,
        q=rep_q,
        L=rep_L,
        N=rep_N,
        feasibility=rep_feas,
        errors=errors,
        rank_diag=rank_diag,
        stiff_diag=stiff_diag,
        residual_history=res_hist,
        time_history=time_hist,
        feasibility_history=feas_hist,
    )
