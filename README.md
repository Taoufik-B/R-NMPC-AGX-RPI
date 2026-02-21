# Real-Time Embedded NMPC for Autonomous Vehicles

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

**Manuscript:** _Real-Time Embedded NMPC for Autonomous Vehicle Path Tracking with Curvature-Aware Velocity Adaptation and Sensitivity Analysis_

**Authors:** Taoufik Belkebir, Hicham Belkebir, Anass Mansouri  
**Institution:** LRSI, FST/ENSAF, University Sidi Mohammed Ben Abdellah

---

## Overview

This repository provides a complete, reproducible implementation of a Nonlinear Model Predictive Control (NMPC) framework for autonomous vehicle path tracking. The controller integrates curvature-aware velocity adaptation directly into the optimization structure, achieving real-time performance on low-cost embedded hardware (Raspberry Pi 5, NVIDIA Xavier AGX).

### Key Features

**Unified NMPC Framework** - Integrates path tracking and velocity planning  
**Curvature-Aware Control** - Exponential velocity penalty for smooth cornering  
**Real-Time Performance** - Sub-50ms execution on Raspberry Pi 5  
**Stability Guarantees** - Formal proofs via Lyapunov analysis (Theorems 1-2)  
**ISS Validation** - Proven robustness under model mismatch and disturbances  
**Complete Reproducibility** - Single-command result generation  
**Publication-Quality Figures** - Vector graphics at 600 DPI

---

## Quick Start (5 minutes)

### 1. Clone and Install

```bash
git clone https://github.com/Taoufik-B/R-NMPC-AGX-RPI.git
cd R-NMPC-AGX-RPI

# Create conda environment
conda create -n nmpc python=3.9
conda activate nmpc

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Your First Simulation

```bash
# Standalone simulation (2 minutes)
python main_nmpc.py --mode simulation --scenario sc_carla_town_03_straight_0#010_10
```

**Expected Output:**

```
====================================================================
  NMPC SIMULATION - Mode: SIMULATION
====================================================================
Scenario: sc_carla_town_03_straight_0#010_10
Horizon N=16, Timestep dT=0.068s
...
SUCCESS: Goal reached!
  Traveled distance: 150.12m
  Lateral RMSE: 0.629m
  Solver time: 38.7ms (average)
====================================================================
```

### 3. Validate Implementation

```bash
# Quick validation (no data dependencies)
python scripts/validate_implementation.py --quick

# Full validation (after running simulations)
python scripts/validate_implementation.py --full
```

---

## Reproducing Manuscript Results

### Option 1: Run All Studies (Recommended)

```bash
# All validation studies (2-4 hours on RPi5)
python scripts/run_all_studies.py --studies all --export-figures
```

This single command reproduces:

- Section 4.2: Trajectory tracking (Table 3, Figure 1)
- Section 4.3: Platform comparison (Table 5, Figures 2-3)
- Section 4.4: Ablation study (Table 6, Figure 4)
- Section 4.5: Sensitivity analysis (Tables A4-A5, Figures 5-7)
- NEW: Curvature-aware control study
- NEW: ISS validation (model mismatch + disturbances)

### Option 2: Run Individual Studies

```bash
# Ablation study (Section 4.4)
python scripts/run_all_studies.py --studies ablation

# Sensitivity analysis (Section 4.5)
python scripts/run_all_studies.py --studies sensitivity

# NEW: Curvature study (hard vs soft constraints)
python scripts/run_all_studies.py --studies curvature

# NEW: ISS validation via model mismatch (requires CARLA)
python scripts/run_all_studies.py --studies model_mismatch

# NEW: Disturbance rejection study
python scripts/run_all_studies.py --studies disturbance
```

### Regenerate Figures

```bash
# All figures in PDF + PNG (600 DPI)
python scripts/regenerate_figures.py --all --dpi 600

# Specific figures
python scripts/regenerate_figures.py --figures 1,4,5,7
```

---

## Repository Structure

```
R-NMPC-AGX-RPI/
├── controller/
│   └── nmpc_controller.py      # NMPC implementation (Eq. 6-14)
├── model/
│   └── vehicle.py               # Kinematic bicycle model (Eq. 1-3)
├── utils/
│   ├── publication_plots.py    # High-quality figure generation
│   ├── history.py              # Simulation data management
│   ├── config.py               # YAML configuration loading
│   └── trajectory.py           # Spline-based path planning (Eq. 17-20)
├── studies/
│   ├── curvature_study.py      # NEW: Hard vs soft constraints
│   ├── model_mismatch_study.py # NEW: ISS via CARLA comparison
│   └── disturbance_study.py    # NEW: Disturbance rejection
├── scripts/
│   ├── run_all_studies.py      # Master automation script
│   ├── regenerate_figures.py   # Publication figure generation
│   └── validate_implementation.py # Validation suite
├── tests/
│   └── test_reproducibility.py # Automated test suite
├── simu/
│   ├── carla_simu.py           # CARLA integration
│   └── carla_utils.py          # CARLA utilities
├── config/                      # Scenario configurations
├── data/                        # Simulation data (generated)
├── results/                     # Study results (generated)
├── main_nmpc.py                # Main simulation runner
├── REPRODUCIBILITY.md          # Detailed reproduction guide
└── requirements.txt            # Python dependencies
```

---

## Implementation Highlights

### Code-Manuscript Traceability

Every code module is fully annotated with equation and section references:

```python
# controller/nmpc_controller.py

def _set_objective(self):
    """Build objective function J.

    Implements Eq. (6): min J = Σ ℓ(X_k, U_k) + V_f(X_N)

    Stage cost from Eq. (7):
        ℓ = ||X_k - X_r,k||²_Q + ||U_k - U_r,k||²_R + ρ(κ_k)v_k²

    Curvature penalty from Eq. (8):
        ρ(κ) = λ_κ * exp(|κ| / κ_crit)
    """
    # ... implementation ...
```

### Stability Analysis (Section 3.5)

Formal stability guarantees implemented:

- **Theorem 1 (Recursive Feasibility):** Warm-starting + terminal constraints
- **Theorem 2 (Asymptotic Stability):** Lyapunov-based terminal cost (Eq. 12-14)
- **Assumption 4:** Terminal set invariance

### Real-Time Performance (Section 4.3)

Computational benchmarks on embedded platforms:

| Platform   | Straight | Intersection | Roundabout | Cost |
| ---------- | -------- | ------------ | ---------- | ---- |
| RPi5       | 38.7 ms  | 44.4 ms      | 38.8 ms    | $80  |
| Xavier AGX | 60.6 ms  | 67.0 ms      | 61.9 ms    | $700 |

**Key Finding:** Raspberry Pi 5 outperforms Xavier AGX by 1.5-1.6× despite being 9× cheaper!

---

## Validation Studies

### 1. Ablation Study (Section 4.4)

**Purpose:** Quantify contribution of each NMPC component

**Configurations:**

- `ablation_00`: Full system (baseline)
- `ablation_01`: Q = 0 → +10% error, +477% steering effort unstable
- `ablation_02`: R = 0 → +907% acceleration effort chattering
- `ablation_03`: Euler integration → +25% error, -24% solver time
- `ablation_04/05`: Terminal cost scaling → affects conservatism

**Key Finding:** State weighting (Q) and input weighting (R) are both critical for stability.

### 2. Sensitivity Analysis (Section 4.5)

**Purpose:** Identify dominant parameters via Latin Hypercube Sampling

**Parameter Space:**

- Horizon: N ∈ [5, 20]
- Timestep: Δt ∈ [0.05, 0.15] s
- Q scale: [0.5, 1.5]×
- R scale: [0.5, 1.5]×

**Pareto-Optimal Configurations:**

- `sens_11`: N=14, Δt=0.094s → Best accuracy (0.777m RMSE)
- `sens_19`: N=12, Δt=0.086s → Balanced (1.021m, 0.085s)

**Key Finding:** Horizon (N) and timestep (Δt) account for >70% of performance variance.

### 3. Curvature-Aware Control Study (NEW)

**Purpose:** Justify soft penalty over hard constraints

**Configurations:**

- Soft penalty (Eq. 8): ρ(κ) = λ_κ exp(|κ|/κ_crit)
- Hard constraint: |v²κ| ≤ a_lat_max
- No penalty: λ_κ = 0

**Key Finding:** Soft penalty prevents infeasibility while maintaining comfort.

### 4. ISS Validation Studies (NEW)

#### Model Mismatch (CARLA vs Kinematic)

**Purpose:** Prove bounded deviation under model mismatch

**Methodology:**

- Run identical scenarios in both modes
- Compare state trajectories: ||x_sim - x_carla||
- Estimate ISS gain: γ = max(||Δx||) / max(||Δu||)

**Key Finding:** Deviation remains bounded (γ < 5.0), confirming ISS property.

#### Disturbance Rejection

**Purpose:** Demonstrate robustness to disturbances

**Disturbance Types:**

- Gaussian: N(0, σ²) - sensor noise
- Bounded: U[-d, d] - modeling uncertainty
- Sinusoidal: A·sin(2πft) - crosswind
- Combined: Multiple simultaneous

**Key Finding:** Recovery time < 5s for all tested disturbances.

---

## Key Results

### Tracking Performance (Table 3)

| Scenario     | Lateral RMSE | Longitudinal RMSE | Heading RMSE |
| ------------ | ------------ | ----------------- | ------------ |
| Straight     | 0.629 m      | 0.917 m           | 0.276 rad    |
| Intersection | 0.360 m      | 1.801 m           | 0.438 rad    |
| Roundabout   | 0.664 m      | 1.465 m           | 0.154 rad    |

### Computational Performance (Table 5)

**Raspberry Pi 5 consistently achieves:**

- Sub-45ms solver times across all scenarios
- 1.5-1.6× speedup vs Xavier AGX
- <10 IPOPT iterations (mean)
- 100% real-time success rate

---

## Advanced Usage

### CARLA Hardware-in-Loop Simulation

```bash
# Terminal 1: Start CARLA server
./CarlaUE4.sh -quality-level=Low -RenderOffScreen

# Terminal 2: Run NMPC with CARLA
python main_nmpc.py --mode carla --scenario sc_carla_town_03_roundabout_0#010_10
```

### Custom Scenario Configuration

Create YAML config in `config/sc_carla_town_03#/`:

```yaml
id: my_custom_scenario
objective: "Custom test scenario"

NMPC.internals:
  N: 16 # Prediction horizon
  dT: 0.06795 # Timestep
  Q: [100, 100, 5, 5, 0] # State weights
  R: [10, 2] # Control weights
  lambda_kappa: 1.0 # Curvature penalty
  kappa_crit: 0.1 # Critical curvature

NMPC.environment:
  trajectory:
    wps_file: "maps/my_path.npy"
    wps_factor: 2
    wps_ds: 5
```

### Running Automated Tests

```bash
# Full test suite
pytest tests/test_reproducibility.py -v

# Specific section
pytest tests/test_reproducibility.py -k "Section42" -v

# Quick tests (no data dependencies)
python tests/test_reproducibility.py --quick
```

---

## Documentation

- **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)** - Comprehensive reproduction guide
- **[IMPLEMENTATION_COMPLETE.md](IMPLEMENTATION_COMPLETE.md)** - Implementation summary
- **Code docstrings** - Equation references throughout

### Manuscript Sections

- **Section 3.2** - Vehicle model (Eq. 1-3) → `model/vehicle.py`
- **Section 3.4** - NMPC formulation (Eq. 6-9) → `controller/nmpc_controller.py`
- **Section 3.5** - Stability analysis (Theorems 1-2) → `controller/nmpc_controller.py`
- **Section 4.2** - Tracking validation → `main_nmpc.py`
- **Section 4.4** - Ablation study → `studies/` (integrated in main)
- **Section 4.5** - Sensitivity analysis → `studies/` (integrated in main)

---

## Troubleshooting

### Issue: CARLA Connection Timeout

```bash
# Check CARLA server is running
ps aux | grep CarlaUE4

# Verify port is open
netstat -an | grep 2000

# Update server IP in simu/carla_simu.py
CARLA_SERVER_IP = 'localhost'  # or your server IP
```

### Issue: Solver Convergence Failure

```python
# Reduce horizon length
N: 16 → 12

# Increase initial velocity
v_init: 0.1 → 0.5

# Relax terminal constraints
# Edit terminal_weight in config
```

### Issue: Import Errors

```bash
# Verify environment
conda activate nmpc

# Reinstall dependencies
pip install -r requirements.txt --force-reinstall

# Test imports
python -c "import casadi; print('CasADi OK')"
```

**For more troubleshooting, see [REPRODUCIBILITY.md](REPRODUCIBILITY.md#troubleshooting)**

---

## Performance Benchmarks

Expected execution times:

| Study            | Description    | RPi5           | Xavier AGX   | Desktop i7  |
| ---------------- | -------------- | -------------- | ------------ | ----------- |
| Single scenario  | Basic tracking | 2-3 min        | 1-2 min      | 30-60 s     |
| Ablation         | 6 configs      | 15-20 min      | 10-12 min    | 5-8 min     |
| Sensitivity      | 20 configs     | 45-60 min      | 30-40 min    | 15-25 min   |
| Curvature        | 7 configs      | 20-25 min      | 12-15 min    | 8-12 min    |
| Model mismatch\* | 3 scenarios    | N/A            | 15-20 min    | 10-15 min   |
| Disturbance      | 9 configs      | 25-30 min      | 15-20 min    | 10-15 min   |
| **TOTAL**        | All studies    | **~3-4 hours** | **~2 hours** | **~1 hour** |

\*Requires CARLA server

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{belkebir2025nmpc,
  title={Real-Time Embedded NMPC for Autonomous Vehicle Path Tracking with
         Curvature-Aware Velocity Adaptation and Sensitivity Analysis},
  author={Belkebir, Taoufik and Belkebir, Hicham and Mansouri, Anass},
  journal={Automation},
  volume={1},
  number={1},
  year={2025},
  publisher={MDPI},
  doi={10.3390/automation1010000}
}
```

---

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## Contact

- **Taoufik Belkebir** - taoufik.belkebir@outlook.de
- **GitHub Issues** - https://github.com/Taoufik-B/R-NMPC-AGX-RPI/issues
- **Project Link** - https://github.com/Taoufik-B/R-NMPC-AGX-RPI

---

## License

This project is licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0).

You are free to:

- **Share** - copy and redistribute the material
- **Adapt** - remix, transform, and build upon the material

Under the following terms:

- **Attribution** - You must give appropriate credit

See [LICENSE](LICENSE) for details.

---

## Acknowledgments

- **CARLA Simulator** - Open-source autonomous driving simulator
- **CasADi** - Symbolic framework for automatic differentiation and optimization
- **IPOPT** - Interior Point OPTimizer for large-scale nonlinear optimization

---

**If you find this work useful, please consider starring the repository!**

---

_Last Updated: October 29, 2025_
