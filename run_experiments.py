import argparse
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from baselines import (
    BaselineResult,
    run_force_direct_adam,
    run_force_qp,
    run_force_svd_lp,
    run_form_direct_adam,
    run_form_dynamic_relaxation,
    run_form_lbfgsb,
)
from mechanics import run_dynamic_relaxation_reference
from models import (
    ForceFindingMeanPoolingPIGNN,
    ForceFindingPIGNN,
    ForceFindingPINN,
    FormFindingPIGNN,
    FormFindingPINN,
    count_parameters,
)
from structures import StructureData, build_force_finding_grid, build_form_finding_structure
from train import RunResult, train_force_finding, train_form_finding


def mean_std(vals: List[float]) -> Optional[Tuple[float, float]]:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    ddof = 1 if arr.size > 1 else 0
    return float(np.mean(arr)), float(np.std(arr, ddof=ddof))


def fmt_ms(ms: Optional[Tuple[float, float]], spec: str = ".2f") -> str:
    return "-" if ms is None else f"{ms[0]:{spec}} ({ms[1]:{spec}})"


def fmt_sci(ms: Optional[Tuple[float, float]]) -> str:
    return "-" if ms is None else f"{ms[0]:.2e} ({ms[1]:.2e})"


def fmt_ep(ms: Optional[Tuple[float, float]]) -> str:
    return "-" if ms is None else f"{ms[0]:.0f} ({ms[1]:.0f})"


def print_force_summary(struct: StructureData, method: str, runs: List[RunResult]) -> None:
    n_runs = len(runs)
    n_ok = sum(1 for r in runs if r.success)
    succ_epochs = [float(r.reported_epoch) for r in runs if r.success]
    r_ms = mean_std([r.R_eq for r in runs])
    e_ms = mean_std(succ_epochs)
    t_ms = mean_std([r.reported_time for r in runs])

    parts = [
        f"  Summary [{struct.name} | {method}]",
        f"success={n_ok}/{n_runs}",
        f"R_eq={fmt_sci(r_ms)}",
        f"epochs={fmt_ep(e_ms)}",
        f"time={fmt_ms(t_ms)}s",
    ]
    accepted_q_min = [float(np.min(struct.member_types * r.q)) for r in runs if r.success]
    if accepted_q_min:
        parts.append(f"q_signed_min={min(accepted_q_min):.4f}")
    if runs[0].stiff_diag is not None:
        lams = [float(r.stiff_diag["lam_min"]) for r in runs]
        n_pos = sum(1 for r in runs if r.stiff_diag["positive_definite"])
        parts.append(f"lam_min=[{min(lams):.6f}, {max(lams):.6f}]")
        parts.append(f"pos_stiff={n_pos}/{n_runs}")
    print(" | ".join(parts), flush=True)


def print_form_summary(struct: StructureData, method: str, runs: List[RunResult]) -> None:
    n_runs = len(runs)
    n_ok = sum(1 for r in runs if r.success)
    succ_epochs = [float(r.reported_epoch) for r in runs if r.success]
    r_ms = mean_std([r.R_eq for r in runs])
    e_ms = mean_std(succ_epochs)
    t_ms = mean_std([r.reported_time for r in runs])

    parts = [
        f"  Summary [{struct.name} | {method}]",
        f"success={n_ok}/{n_runs}",
        f"R_eq={fmt_sci(r_ms)}",
        f"epochs={fmt_ep(e_ms)}",
        f"time={fmt_ms(t_ms)}s",
    ]
    if runs[0].errors is not None:
        parts.append(f"MAPE_l={fmt_ms(mean_std([r.errors['MAPE_l'] for r in runs]))}%")
        parts.append(f"MAPE_N={fmt_ms(mean_std([r.errors['MAPE_N'] for r in runs]))}%")
        parts.append(f"E_N2={fmt_ms(mean_std([r.errors['E_N2'] for r in runs]))}%")
        parts.append(f"E_Nmax={fmt_ms(mean_std([r.errors['E_Nmax'] for r in runs]))}%")
        parts.append(f"E_N95={fmt_ms(mean_std([r.errors['E_N95'] for r in runs]))}%")
    if runs[0].feasibility is not None:
        nc_min = min(float(r.feasibility["N_c_min"]) for r in runs)
        ns_max = max(float(r.feasibility["N_s_max"]) for r in runs)
        nv_total = sum(int(r.feasibility["n_v"]) for r in runs)
        parts.append(f"Nc_min={nc_min:.2f}")
        parts.append(f"Ns_max={ns_max:.2f}")
        parts.append(f"nv_total={nv_total}")
    if runs[0].stiff_diag is not None:
        lams = [float(r.stiff_diag["lam_min"]) for r in runs]
        n_pos = sum(1 for r in runs if r.stiff_diag["positive_definite"])
        parts.append(f"lam_min=[{min(lams):.6f}, {max(lams):.6f}]")
        parts.append(f"pos_stiff={n_pos}/{n_runs}")
    print(" | ".join(parts), flush=True)


def run_main_suite(args, dr_refs: Dict[str, object]) -> None:
    seeds = args.seeds
    tower, dr_tower = dr_refs["tower"]
    arch, dr_arch = dr_refs["arch"]

    force_methods = ["PINN", "PIGNN"] if args.skip_mean_pool else ["PINN", "PIGNN", "Mean-pooling PIGNN"]
    for irregular in (False, True):
        struct = build_force_finding_grid(3, irregular=irregular, member_order=args.member_order)
        for method in force_methods:
            print(f"\n=== Main Force-Finding: {struct.name} | {method} ({len(seeds)} seeds) ===", flush=True)
            runs: List[RunResult] = []
            for seed in seeds:
                res = train_force_finding(
                    struct=struct,
                    method=method,
                    seed=seed,
                    max_epochs=10000,
                    R_tol=2e-3,
                    lr=1e-4,
                    norm_mode=args.norm_mode,
                    device_str=args.device,
                    record_full_budget=not args.early_stop,
                    compute_diagnostics=True,
                )
                runs.append(res)
                q_smin = float(np.min(struct.member_types * res.q))
                print(
                    f"  seed={seed} | success={res.success} | epoch={res.reported_epoch} | "
                    f"time={res.reported_time:.2f}s | R_eq={res.R_eq:.3e} | "
                    f"q_signed_min={q_smin:.4f} | lam_min={res.stiff_diag['lam_min']:.6f} | "
                    f"pos_stiff={res.stiff_diag['positive_definite']}",
                    flush=True,
                )
            print_force_summary(struct, method, runs)

    for struct, dr_ref in ((tower, dr_tower), (arch, dr_arch)):
        for method in ("PINN", "PIGNN"):
            print(f"\n=== Main Form-Finding: {struct.name} | {method} ({len(seeds)} seeds) ===", flush=True)
            runs = []
            for seed in seeds:
                res = train_form_finding(
                    struct=struct,
                    method=method,
                    seed=seed,
                    max_epochs=25000,
                    R_tol=5e-2,
                    lr=1e-4,
                    s_u=250.0,
                    norm_mode=args.norm_mode,
                    device_str=args.device,
                    record_full_budget=not args.early_stop,
                    L_ref=dr_ref.L,
                    N_ref=dr_ref.N,
                    compute_diagnostics=True,
                    pinn_activation=args.pinn_activation,
                    pignn_encoder_activation=args.pignn_encoder_activation,
                    pignn_decoder_activation=args.pignn_decoder_activation,
                )
                runs.append(res)
                print(
                    f"  seed={seed} | success={res.success} | epoch={res.reported_epoch} | "
                    f"time={res.reported_time:.2f}s | R_eq={res.R_eq:.3e} | "
                    f"MAPE_l={res.errors['MAPE_l']:.2f}% | MAPE_N={res.errors['MAPE_N']:.2f}% | "
                    f"Nc_min={res.feasibility['N_c_min']:.2f} | Ns_max={res.feasibility['N_s_max']:.2f} | "
                    f"n_v={res.feasibility['n_v']} | lam_min={res.stiff_diag['lam_min']:.6f}",
                    flush=True,
                )
            print_form_summary(struct, method, runs)


def run_supplementary_suite(args) -> None:
    seeds = args.seeds

    for irregular in (False, True):
        for grid_size in (1, 2):
            struct = build_force_finding_grid(grid_size, irregular=irregular, member_order=args.member_order)
            for method in ("PINN", "PIGNN"):
                print(f"\n=== Supplementary Force-Finding: {struct.name} | {method} ({len(seeds)} seeds) ===", flush=True)
                runs: List[RunResult] = []
                for seed in seeds:
                    res = train_force_finding(
                        struct=struct,
                        method=method,
                        seed=seed,
                        max_epochs=10000,
                        R_tol=2e-3,
                        lr=1e-4,
                        norm_mode=args.norm_mode,
                        device_str=args.device,
                        record_full_budget=not args.early_stop,
                        compute_diagnostics=False,
                    )
                    runs.append(res)
                    print(
                        f"  seed={seed} | success={res.success} | epoch={res.reported_epoch} | "
                        f"time={res.reported_time:.2f}s | R_eq={res.R_eq:.3e}",
                        flush=True,
                    )
                print_force_summary(struct, method, runs)

    for kind in ("tower", "arch"):
        for n_units in (1, 5):
            struct = build_form_finding_structure(kind, n_units)
            for method in ("PINN", "PIGNN"):
                print(f"\n=== Supplementary Form-Finding: {struct.name} | {method} ({len(seeds)} seeds) ===", flush=True)
                runs = []
                for seed in seeds:
                    res = train_form_finding(
                        struct=struct,
                        method=method,
                        seed=seed,
                        max_epochs=25000,
                        R_tol=5e-2,
                        lr=1e-4,
                        s_u=250.0,
                        norm_mode=args.norm_mode,
                        device_str=args.device,
                        record_full_budget=not args.early_stop,
                        compute_diagnostics=False,
                        pinn_activation=args.pinn_activation,
                        pignn_encoder_activation=args.pignn_encoder_activation,
                        pignn_decoder_activation=args.pignn_decoder_activation,
                    )
                    runs.append(res)
                    print(
                        f"  seed={seed} | success={res.success} | epoch={res.reported_epoch} | "
                        f"time={res.reported_time:.2f}s | R_eq={res.R_eq:.3e}",
                        flush=True,
                    )
                print_form_summary(struct, method, runs)


def run_baselines_suite(args, dr_refs: Dict[str, object]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    n_rep = args.baseline_repeats

    print(f"\n=== Non-Neural Force-Finding Baselines ({n_rep} repeats, 1 CPU thread) ===", flush=True)
    for irregular in (False, True):
        struct = build_force_finding_grid(3, irregular=irregular, member_order=args.member_order)
        for solver in (run_force_direct_adam, run_force_qp, run_force_svd_lp):
            runs: List[BaselineResult] = [solver(struct, repeat=r) for r in range(1, n_rep + 1)]
            n_ok = sum(1 for r in runs if r.success)
            r_ms = mean_std([r.R_eq for r in runs])
            t_ms = mean_std([r.time_sec for r in runs])
            print(
                f"  {struct.name:14s} | {runs[0].method:26s} | success={n_ok}/{n_rep} | "
                f"R_eq={fmt_sci(r_ms)} | time={fmt_ms(t_ms, '.3f')}s",
                flush=True,
            )

    print(f"\n=== Non-Neural Form-Finding Baselines ({n_rep} repeats, 1 CPU thread) ===", flush=True)
    tower, dr_tower = dr_refs["tower"]
    arch, dr_arch = dr_refs["arch"]
    for struct, dr_ref in ((tower, dr_tower), (arch, dr_arch)):
        for solver in (run_form_direct_adam, run_form_lbfgsb, run_form_dynamic_relaxation):
            runs = [solver(struct, repeat=r, L_ref=dr_ref.L, N_ref=dr_ref.N) for r in range(1, n_rep + 1)]
            n_ok = sum(1 for r in runs if r.success)
            r_ms = mean_std([r.R_eq for r in runs])
            t_ms = mean_std([r.time_sec for r in runs])
            nc_min = min(float(r.feasibility["N_c_min"]) for r in runs)
            ns_max = max(float(r.feasibility["N_s_max"]) for r in runs)
            nv_total = sum(int(r.feasibility["n_v"]) for r in runs)
            ml_ms = mean_std([r.errors["MAPE_l"] for r in runs])
            mn_ms = mean_std([r.errors["MAPE_N"] for r in runs])
            print(
                f"  {struct.name:14s} | {runs[0].method:26s} | success={n_ok}/{n_rep} | "
                f"R_eq={fmt_sci(r_ms)} | time={fmt_ms(t_ms, '.3f')}s | "
                f"MAPE_l={fmt_ms(ml_ms)}% | MAPE_N={fmt_ms(mn_ms)}% | "
                f"Nc_min={nc_min:.2f} | Ns_max={ns_max:.2f} | nv_total={nv_total}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-seed (101-110) runner for all tensegrity PIGNN/PINN and baseline examples."
    )
    parser.add_argument("--suite", type=str, default="main", choices=["main", "supplementary", "baselines", "all"])
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(range(101, 111)),
        help="Random seeds for neural runs (default: 101 102 ... 110).",
    )
    parser.add_argument(
        "--baseline-repeats",
        type=int,
        default=10,
        help="Number of repeated timing runs for each non-neural baseline (default: 10).",
    )
    parser.add_argument("--norm-mode", type=str, default="mean_max_span")
    parser.add_argument("--member-order", type=str, default="struts_cables_grouped")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--early-stop", action="store_true", help="Stop once target residual and feasibility are reached.")
    parser.add_argument("--skip-mean-pool", action="store_true", help="Skip Mean-pooling PIGNN ablation.")
    parser.add_argument("--pinn-activation", type=str, default="tanh", choices=["tanh", "relu"])
    parser.add_argument("--pignn-encoder-activation", type=str, default="relu", choices=["tanh", "relu"])
    parser.add_argument("--pignn-decoder-activation", type=str, default="tanh", choices=["tanh", "relu"])
    args = parser.parse_args()

    param_counts = {
        "ForceFindingPINN": count_parameters(ForceFindingPINN()),
        "ForceFindingPIGNN": count_parameters(ForceFindingPIGNN()),
        "ForceFindingMeanPoolingPIGNN": count_parameters(ForceFindingMeanPoolingPIGNN()),
        "FormFindingPINN": count_parameters(FormFindingPINN()),
        "FormFindingPIGNN": count_parameters(FormFindingPIGNN()),
    }
    print(f"Model parameter counts: {param_counts}", flush=True)

    if args.device == "cuda" and torch.cuda.is_available():
        _ = torch.zeros(1, dtype=torch.float64, device="cuda") + 1.0
        torch.cuda.synchronize()

    dr_refs = {}
    if args.suite in ("main", "baselines", "all"):
        print("\nComputing high-accuracy DR references (R_eq <= 1e-10)...", flush=True)
        tower = build_form_finding_structure("tower", 10)
        arch = build_form_finding_structure("arch", 10)
        t0 = time.perf_counter()
        dr_tower = run_dynamic_relaxation_reference(tower)
        print(
            f"  Tower 10 DR: converged={dr_tower.converged}, iters={dr_tower.iterations}, "
            f"R_eq={dr_tower.R_eq:.4e} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        t0 = time.perf_counter()
        dr_arch = run_dynamic_relaxation_reference(arch)
        print(
            f"  Arch  10 DR: converged={dr_arch.converged}, iters={dr_arch.iterations}, "
            f"R_eq={dr_arch.R_eq:.4e} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        dr_refs = {"tower": (tower, dr_tower), "arch": (arch, dr_arch)}

    if args.suite in ("main", "all"):
        run_main_suite(args, dr_refs)
    if args.suite in ("supplementary", "all"):
        run_supplementary_suite(args)
    if args.suite in ("baselines", "all"):
        run_baselines_suite(args, dr_refs)


if __name__ == "__main__":
    main()
