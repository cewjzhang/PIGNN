# Physics-Informed Graph Neural Networks (PIGNN) for 3D Tensegrity Force-Finding and Form-Finding

Self-contained PyTorch / PyTorch Geometric implementation of all force-finding and form-finding examples, ablation studies, size-scaling experiments, stability diagnostics, and non-neural numerical baselines from:

> **Form-finding of tensegrity structures based on a physics-informed graph neural network**

By default, each neural experiment runs across **10 random seeds (`101–110`)** through the full comparison epoch budget (`10000` epochs for force-finding and `25000` epochs for form-finding), retains all training records, selects the earliest qualifying state afterward following Algorithm 1, and prints per-seed and 10-seed summary statistics directly to standard output. Non-neural numerical baselines run **10 repeated timing trials** on 1 CPU thread by default.

---

## Repository Structure

| File | Description |
|---|---|
| `structures.py` | Geometry, topology, coordinate normalization, and canonical frames for all 12 tensegrity structures |
| `mechanics.py` | Equilibrium mechanics, unilateral feasibility, dynamic relaxation reference, rank & stiffness diagnostics |
| `models.py` | All 5 neural architectures (Force/Form PINN, PIGNN, Mean-pooling PIGNN) |
| `train.py` | Algorithm 1 training loop, full-budget record retention, and post-training reported-state selection |
| `baselines.py` | Non-neural baselines (Direct Adam, Direct QP, SVD/LP, L-BFGS-B, Dynamic Relaxation) |
| `run_experiments.py` | 10-seed (`101–110`) CLI runner for main, supplementary, and baseline suites |
| `requirements.txt` | Software dependencies (`float64` precision) |
| `LICENSE` | MIT License |

---

## Included Examples

- **Main Force-Finding Examples**: Regular 3×3 and Irregular 3×3 two-layer tensegrity grids (PINN, PIGNN, and Mean-pooling PIGNN ablation).
- **Main Form-Finding Examples**: 10-unit tensegrity tower and 10-unit tensegrity arch (PINN and PIGNN), evaluated against dynamic relaxation references ($R_{\mathrm{eq}} \le 10^{-10}$).
- **Supplementary Size-Scaling Examples**: Regular and Irregular 1×1 & 2×2 force-finding grids; 1-unit & 5-unit tensegrity tower and arch form-finding structures.
- **Non-Neural Numerical Baselines**: Direct Adam, Direct QP (OSQP / SciPy fallback), and SVD + HiGHS LP for force-finding; Direct Adam, L-BFGS-B, and Dynamic Relaxation for form-finding.

---

## Network Architectures

| Task | Model | Encoder / Main Layers | Decoder / Output | Trainable Params |
|---|---|---|---|---:|
| Force-finding | `ForceFindingPINN` | MLP `1 → 176 → 176` (`ReLU`) | Linear `176 → 1` + sign-aware norm | 31,681 |
| Force-finding | `ForceFindingPIGNN` | GraphSAGE `3 → 96 → 128` (`ReLU`) + Gate (`ReLU/Sigmoid`) | Edge MLP `512 → 10 → 10 → 1` (`ReLU`) | 31,668 |
| Force-finding | `ForceFindingMeanPoolingPIGNN` | GraphSAGE `3 → 96 → 128` (`ReLU`) + Mean pool | Edge MLP `128 → 10 → 10 → 1` (`ReLU`) | 26,787 |
| Form-finding | `FormFindingPINN` | MLP `3 → 404 → 404` (`Tanh`) | Linear `404 → 3` + `250 · M ⊙ tanh(·)` | 166,451 |
| Form-finding | `FormFindingPIGNN` | GraphSAGE `3 → 112 → 224 → 224` (`ReLU`) | Node MLP `224 → 64 → 3` (`Tanh` hidden) + `250 · M ⊙ tanh(·)` | 166,355 |

---

## Installation

Python 3.12 with `float64` precision:

```bash
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## Usage

All commands below execute **10 random seeds (`101–110`)** through the full epoch budget by default and print results to the console without writing image or data files. Optional flags: `--seeds <int ...>` to specify a custom list of seeds, `--baseline-repeats <int>` to set baseline repetitions, `--device cpu` to run on CPU, and `--early-stop` to stop once the target residual and feasibility are reached.

### 1. Run Main Examples (Force-Finding 3×3 & Form-Finding 10-Unit Tower/Arch)

```bash
python run_experiments.py --suite main --device cuda
```

### 2. Run Supplementary Size-Scaling Examples (1×1, 2×2, 1-Unit, 5-Unit)

```bash
python run_experiments.py --suite supplementary --device cuda
```

### 3. Run Non-Neural Numerical Baselines

```bash
python run_experiments.py --suite baselines --device cpu
```

### 4. Run All Examples in Sequence

```bash
python run_experiments.py --suite all --device cuda
```

---

## License

This project is released under the [MIT License](LICENSE).
