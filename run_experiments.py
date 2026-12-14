import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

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
from structures import build_force_finding_grid, build_form_finding_structure
from train import RunResult, train_force_finding, train_form_finding


def serialize_neural_run(res: RunResult) -> Dict[str, object]:
    out: Dict[str, object] = {
        "case": res.case,
        "method": res.method,
        "seed": res.seed,
        "success": res.success,
        "reported_epoch": res.reported_epoch,
        "reported_time_sec": res.reported_time,
        "R_eq": res.R_eq,
    }
    if res.errors is not None:
        out["errors"] = res.errors
    if res.feasibility is not None:
        out["feasibility"] = res.feasibility
    if res.rank_diag is not None:
        out["rank_diag"] = res.rank_diag
    if res.stiff_diag is not None:
        out["stiff_diag"] = res.stiff_diag
    return out


def serialize_baseline_run(res: BaselineResult) -> Dict[str, object]:
    out: Dict[str, object] = {
        "case": res.case,
        "method": res.method,
        "success": res.success,
        "iterations": res.iterations,
        "time_sec": res.time_sec,
        "R_eq": res.R_eq,
    }
    if res.errors is not None:
        out["errors"] = res.errors
    if res.feasibility is not None:
        out["feasibility"] = res.feasibility
    return out


def run_main_suite(args, out_dir: Path, dr_refs: Dict[str, object]) -> None:
    seed = args.seed
    tower, dr_tower = dr_refs["tower"]
    arch, dr_arch = dr_refs["arch"]
    dr_info = {
        "tower": {"converged": dr_tower.converged, "iterations": dr_tower.iterations, "R_eq": dr_tower.R_eq},
        "arch": {"converged": dr_arch.converged, "iterations": dr_arch.iterations, "R_eq": dr_arch.R_eq},
    }

    records: List[Dict[str, object]] = []


    force_methods = ["PINN", "PIGNN"] if args.skip_mean_pool else ["PINN", "PIGNN", "Mean-pooling PIGNN"]
    for irregular in (False, True):
        struct = build_force_finding_grid(3, irregular=irregular, member_order=args.member_order)
        for method in force_methods:
            print(f"\n=== Main Force-Finding: {struct.name} | {method} (seed={seed}) ===", flush=True)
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
            records.append(serialize_neural_run(res))
            print(
                f"  success={res.success} | epoch={res.reported_epoch} | "
                f"time={res.reported_time:.2f}s | R_eq={res.R_eq:.3e} | "
                f"lam_min={res.stiff_diag['lam_min']:.6f} | "
                f"pos_stiff={res.stiff_diag['positive_definite']}",
                flush=True,
            )


    for struct, dr_ref in ((tower, dr_tower), (arch, dr_arch)):
        for method in ("PINN", "PIGNN"):
            print(f"\n=== Main Form-Finding: {struct.name} | {method} (seed={seed}) ===", flush=True)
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
            records.append(serialize_neural_run(res))
            print(
                f"  success={res.success} | epoch={res.reported_epoch} | "
                f"time={res.reported_time:.2f}s | R_eq={res.R_eq:.3e} | "
                f"MAPE_l={res.errors['MAPE_l']:.2f}% | MAPE_N={res.errors['MAPE_N']:.2f}% | "
                f"Nc_min={res.feasibility['N_c_min']:.2f} | Ns_max={res.feasibility['N_s_max']:.2f} | "
                f"n_v={res.feasibility['n_v']} | lam_min={res.stiff_diag['lam_min']:.5f}",
                flush=True,
            )

    if args.save_json:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"main_seed{seed}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"config": vars(args), "dr_references": dr_info, "results": records}, f, indent=2)
        print(f"\nSaved main run outputs to {out_path.resolve()}", flush=True)


def run_supplementary_suite(args, out_dir: Path) -> None:
    seed = args.seed
    records: List[Dict[str, object]] = []


    for irregular in (False, True):
        for grid_size in (1, 2):
            struct = build_force_finding_grid(grid_size, irregular=irregular, member_order=args.member_order)
            for method in ("PINN", "PIGNN"):
                print(f"\n=== Supplementary Force-Finding: {struct.name} | {method} (seed={seed}) ===", flush=True)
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
                records.append(serialize_neural_run(res))
                print(
                    f"  success={res.success} | epoch={res.reported_epoch} | "
                    f"time={res.reported_time:.2f}s | R_eq={res.R_eq:.3e}",
                    flush=True,
                )


    for kind in ("tower", "arch"):
        for n_units in (1, 5):
            struct = build_form_finding_structure(kind, n_units)
            for method in ("PINN", "PIGNN"):
                print(f"\n=== Supplementary Form-Finding: {struct.name} | {method} (seed={seed}) ===", flush=True)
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
                records.append(serialize_neural_run(res))
                print(
                    f"  success={res.success} | epoch={res.reported_epoch} | "
                    f"time={res.reported_time:.2f}s | R_eq={res.R_eq:.3e}",
                    flush=True,
                )

    if args.save_json:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"supplementary_seed{seed}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"config": vars(args), "results": records}, f, indent=2)
        print(f"\nSaved supplementary run outputs to {out_path.resolve()}", flush=True)


def run_baselines_suite(args, out_dir: Path, dr_refs: Dict[str, object]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    records: List[Dict[str, object]] = []

    print("\n=== Non-Neural Force-Finding Baselines (1 CPU thread) ===", flush=True)
    for irregular in (False, True):
        struct = build_force_finding_grid(3, irregular=irregular, member_order=args.member_order)
        for solver in (run_force_direct_adam, run_force_qp, run_force_svd_lp):
            res = solver(struct, repeat=1)
            records.append(serialize_baseline_run(res))
            print(
                f"  {struct.name:14s} | {res.method:26s} | success={res.success} | "
                f"R_eq={res.R_eq:.3e} | time={res.time_sec:.3f}s",
                flush=True,
            )

    print("\n=== Non-Neural Form-Finding Baselines (1 CPU thread) ===", flush=True)
    tower, dr_tower = dr_refs["tower"]
    arch, dr_arch = dr_refs["arch"]
    for struct, dr_ref in ((tower, dr_tower), (arch, dr_arch)):
        for solver in (run_form_direct_adam, run_form_lbfgsb, run_form_dynamic_relaxation):
            res = solver(struct, repeat=1, L_ref=dr_ref.L, N_ref=dr_ref.N)
            records.append(serialize_baseline_run(res))
            print(
                f"  {struct.name:14s} | {res.method:26s} | success={res.success} | "
                f"R_eq={res.R_eq:.3e} | time={res.time_sec:.3f}s | "
                f"Nc_min={res.feasibility['N_c_min']:.2f} | Ns_max={res.feasibility['N_s_max']:.2f} | "
                f"n_v={res.feasibility['n_v']}",
                flush=True,
            )

    if args.save_json:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "baselines.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"config": vars(args), "results": records}, f, indent=2)
        print(f"\nSaved baseline run outputs to {out_path.resolve()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single-run (seed 101) demonstration of all tensegrity PIGNN/PINN and baseline examples."
    )
    parser.add_argument("--suite", type=str, default="main", choices=["main", "supplementary", "baselines", "all"])
    parser.add_argument("--seed", type=int, default=101, help="Random seed for the single neural run (default: 101).")
    parser.add_argument("--norm-mode", type=str, default="mean_max_span")
    parser.add_argument("--member-order", type=str, default="struts_cables_grouped")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--early-stop", action="store_true", help="Stop once target residual and feasibility are reached.")
    parser.add_argument("--skip-mean-pool", action="store_true", help="Skip Mean-pooling PIGNN ablation.")
    parser.add_argument("--pinn-activation", type=str, default="tanh", choices=["tanh", "relu"])
    parser.add_argument("--pignn-encoder-activation", type=str, default="relu", choices=["tanh", "relu"])
    parser.add_argument("--pignn-decoder-activation", type=str, default="tanh", choices=["tanh", "relu"])
    parser.add_argument("--save-json", action="store_true", help="Write run results to JSON in --out-dir.")
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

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
        run_main_suite(args, out_dir, dr_refs)
    if args.suite in ("supplementary", "all"):
        run_supplementary_suite(args, out_dir)
    if args.suite in ("baselines", "all"):
        run_baselines_suite(args, out_dir, dr_refs)


if __name__ == "__main__":
    main()
