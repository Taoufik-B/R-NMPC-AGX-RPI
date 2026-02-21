# Reproducibility Guide

**Manuscript:** Real-Time Embedded NMPC for Autonomous Vehicle Path Tracking with Curvature-Aware Velocity Adaptation and Sensitivity Analysis

**Authors:** Taoufik Belkebir, Hicham Belkebir, Anass Mansouri

**Date:** October 2025

---

## Table of Contents

1. [Overview](#overview)
2. [System Requirements](#system-requirements)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
5. [Reproducing Manuscript Results](#reproducing-manuscript-results)
6. [Study-by-Study Instructions](#study-by-study-instructions)
7. [Troubleshooting](#troubleshooting)
8. [Citation](#citation)

---

## Overview

This repository contains the complete implementation of the NMPC framework presented in the manuscript, including:

- **Core NMPC controller** with curvature-aware velocity adaptation (Section 3.4)
- **Kinematic bicycle model** with rate-based control inputs (Section 3.2)
- **Stability analysis** implementation (Theorems 1-2, Section 3.5)
- **CARLA simulator integration** for hardware-in-loop validation
- **Publication-quality figure generation** for all manuscript plots
- **Five comprehensive validation studies:**
  1. Basic trajectory tracking (Section 4.2)
  2. Ablation study (Section 4.4)
  3. Sensitivity analysis (Section 4.5)
  4. Curvature-aware control study (NEW)
  5. ISS validation studies (NEW)

---

## System Requirements

### Minimum Requirements

- **OS:** Ubuntu 20.04+ / Windows 10+ / macOS 11+
- **CPU:** Intel Core i5 or equivalent (4 cores)
- **RAM:** 8 GB
- **Storage:** 5 GB free space
- **Python:** 3.8 or newer

### Recommended for Full Validation

- **CPU:** Intel Core i7/i9 or AMD Ryzen 7/9 (8+ cores)
- **RAM:** 16 GB
- **GPU:** NVIDIA GTX 1060 or better (for CARLA simulation)
- **Storage:** 50 GB (for CARLA assets)

### Tested Platforms

- Raspberry Pi 5 (8GB RAM) - Standalone simulation
- NVIDIA Xavier AGX - Full validation including CARLA
- Ubuntu 22.04 Desktop - Development and analysis
- Windows 11 - Standalone simulation (CARLA requires WSL2)

---

## Installation

### Step 1: Clone Repository

```bash
git clone https://github.com/Taoufik-B/R-NMPC-AGX-RPI.git
cd R-NMPC-AGX-RPI
```

### Step 2: Create Python Environment

Using conda (recommended):

```bash
conda create -n nmpc python=3.9
conda activate nmpc
```

Using venv:

```bash
python3 -m venv venv
source venv/bin/activate  # Linux/macOS
# or
venv\Scripts\activate  # Windows
```

### Step 3: Install Dependencies

```bash
# Core dependencies
pip install -r requirements.txt

# Optional: CARLA Python API (for hardware-in-loop validation)
# Download from: https://github.com/carla-simulator/carla/releases
pip install carla==0.9.16  # Adjust version as needed
```

**Key Dependencies:**

- `casadi>=3.5.5` - Optimization framework
- `numpy>=1.21.0` - Numerical computing
- `scipy>=1.7.0` - Scientific computing
- `matplotlib>=3.4.0` - Visualization
- `pandas>=1.3.0` - Data analysis
- `pyyaml>=5.4.0` - Configuration management
- `pyDOE>=0.3.8` - Latin Hypercube Sampling

### Step 4: Verify Installation

```bash
python -c "import casadi; print('CasADi version:', casadi.__version__)"
python -c "from controller.nmpc_controller import NMPC; print('NMPC module loaded')"
```

---

## Quick Start

### Run a Single Scenario

```bash
# Standalone simulation (fast, no 3D visualization)
python main_nmpc.py --mode simulation --scenario sc_carla_town_03_straight_0#010_10

# With CARLA visualization (requires CARLA server running)
# Terminal 1: Start CARLA server
./CarlaUE4.sh -quality-level=Low

# Terminal 2: Run simulation
python main_nmpc.py --mode carla --scenario sc_carla_town_03_straight_0#010_10
```

### Expected Output

```
====================================================================
  NMPC SIMULATION - Mode: SIMULATION
====================================================================
Scenario: sc_carla_town_03_straight_0#010_10
Objective: Straight road baseline performance
Horizon N=16, Timestep dT=0.068s
====================================================================

Using Standalone Simulation (kinematic model)
Initial state:
  Position: (7.09, -200.48)
  Heading: 1.571 rad
  Velocity: 0.10 m/s

Goal state:
  Position: (7.09, -50.00)
  Path length: 150.00 m

──────────────────────────────────────────────────────────────────
Iter    0 | t=  0.00s | s=  0.00m | v=  0.10m/s
──────────────────────────────────────────────────────────────────
→ Computing reference waypoints...
→ Solving NMPC optimization...
  Solver: 12 iter, 42.35ms
  Tracking error: 0.023m
  → Current position: (7.09, -200.46)
  → Distance to goal: 149.98m

[... simulation continues ...]

====================================================================
SUCCESS: Goal reached!
  Target distance: 150.00m
  Traveled distance: 150.12m
  Error: 0.12m
====================================================================
```

---

## Reproducing Manuscript Results

### Master Script (Recommended)

Run all validation studies with a single command:

```bash
# Run all studies (estimated time: 4-6 hours on RPi5)
python scripts/run_all_studies.py --studies all --export-figures

# Run specific studies
python scripts/run_all_studies.py --studies ablation,sensitivity

# Quick validation (single scenario)
python scripts/run_all_studies.py --studies ablation --scenarios roundabout
```

### Expected Directory Structure After Execution

```
results/
├── ablation/
│   ├── configurations.csv
│   ├── ablation_results.csv
│   ├── ablation_study.pdf
│   └── ablation_study.png
├── sensitivity/
│   ├── configurations.csv
│   ├── sensitivity_results.csv
│   ├── sensitivity_analysis.pdf
│   └── pareto_frontier.pdf
├── curvature_study/
│   ├── configurations.csv
│   ├── curvature_study_results.csv
│   └── curvature_comparison.pdf
├── model_mismatch/
│   ├── model_mismatch_results.csv
│   ├── trajectory_comparison_*.pdf
│   └── iss_summary.pdf
└── disturbance_study/
    ├── configurations.csv
    ├── disturbance_study_results.csv
    └── disturbance_comparison.pdf
```

---

## Study-by-Study Instructions

### Study 1: Basic Trajectory Tracking (Section 4.2)

**Purpose:** Validate tracking accuracy across diverse scenarios

**Manuscript References:**

- Section 4.2: Trajectory Tracking Accuracy
- Table 3: Tracking performance summary
- Figure 1: NMPC validation trajectories

**Run:**

```bash
# All scenarios
python main_nmpc.py --config sc_carla_town_03#.yaml --mode simulation

# Specific scenario
python main_nmpc.py --scenario sc_carla_town_03_straight_0#010_10 --mode simulation
```

**Expected Metrics:**
| Scenario | Lateral RMSE | Longitudinal RMSE | Heading RMSE |
|----------|--------------|-------------------|--------------|
| Straight | < 0.63 m | < 0.92 m | < 0.28 rad |
| Intersection | < 0.36 m | < 1.80 m | < 0.44 rad |
| Roundabout | < 0.67 m | < 1.47 m | < 0.16 rad |

**Verification:**

```python
import numpy as np
import pandas as pd

# Load results
x = np.load('data/histories/x_sc_carla_town_03_straight_0#010_10.npy')
p_x = np.load('data/histories/p_x_sc_carla_town_03_straight_0#010_10.npy')

# Compute RMSE
lateral_error = x[1, 0, :] - p_x[1, 0, :]
rmse = np.sqrt(np.mean(lateral_error**2))
print(f"Lateral RMSE: {rmse:.3f} m")
assert rmse < 0.70, "Tracking accuracy degraded!"
```

---

### Study 2: Ablation Study (Section 4.4)

**Purpose:** Quantify contribution of each NMPC component

**Manuscript References:**

- Section 4.4: Systematic Ablation Study
- Table 6: Performance degradation
- Figure 4: Component impact visualization

**Run:**

```bash
python scripts/run_all_studies.py --studies ablation
```

**Configurations Tested:**

1. `ablation_00`: Full system (baseline)
2. `ablation_01`: Q = 0 (no state weighting)
3. `ablation_02`: R = 0 (no input weighting)
4. `ablation_03`: Euler integration (vs RK4)
5. `ablation_04`: 10% terminal cost
6. `ablation_05`: 50× terminal cost

**Key Findings (from Table 6):**

- Q = 0: +10% lateral error, +477% steering effort → unstable
- R = 0: -10% lateral error, +907% acceleration effort → chattering
- Euler: +25% lateral error, +8% solver time → accuracy loss
- Terminal scaling: Affects conservatism, not core stability

**Verification:**

```python
results = pd.read_csv('results/ablation/ablation_results.csv')
baseline = results[results['label'] == 'ablation_00']
q_zero = results[results['label'] == 'ablation_01']

# Verify state weighting criticality
assert q_zero['lateral_rmse'].values[0] > baseline['lateral_rmse'].values[0]
print("Ablation study reproduced correctly")
```

---

### Study 3: Sensitivity Analysis (Section 4.5)

**Purpose:** Identify dominant parameters via Latin Hypercube Sampling

**Manuscript References:**

- Section 4.5: Sensitivity Analysis
- Tables A4-A5: Configuration metrics
- Figures 5-7: Parameter effects and Pareto frontier

**Run:**

```bash
python scripts/run_all_studies.py --studies sensitivity
```

**Parameter Ranges:**

- Horizon: N ∈ [5, 20]
- Timestep: Δt ∈ [0.05, 0.15] s
- Q scale: [0.5, 1.5]×
- R scale: [0.5, 1.5]×

**Expected Pareto-Optimal Configurations:**

- `sens_11`: N=14, Δt=0.094s → Best accuracy (0.777m RMSE)
- `sens_14`: N=6, Δt=0.102s → Fastest (0.046s solver time)
- `sens_19`: N=12, Δt=0.086s → Balanced (1.021m, 0.085s)

**Verification:**

```python
results = pd.read_csv('results/sensitivity/sensitivity_results.csv')

# Check sens_11 accuracy
sens_11 = results[results['label'] == 'sens_11']
assert sens_11['mean_lateral_error'].values[0] < 0.80
print("Pareto-optimal configuration verified")
```

---

### Study 4: Curvature-Aware Control (NEW)

**Purpose:** Compare hard constraints vs soft exponential penalty

**Manuscript Section:** (NEW) Section 4.X - Hard vs Soft Constraint Comparison

**Run:**

```bash
python scripts/run_all_studies.py --studies curvature
```

**Configurations:**

1. Baseline: ρ(κ) = λ*κ exp(|κ|/κ_crit) with λ*κ=1.0, κ_crit=0.1
2. No penalty: λ_κ = 0
3. Hard constraint: |v²κ| ≤ a_lat_max = 3.0 m/s²
4. Aggressive: λ_κ=10.0, κ_crit=0.05
5. Conservative: λ_κ=0.1, κ_crit=0.2

**Expected Results:**

- Soft penalty: Smooth velocity profiles, no violations
- Hard constraint: Possible infeasibility at sharp curves
- No penalty: Higher speeds, more constraint violations

---

### Study 5: ISS Validation (NEW)

**Purpose:** Demonstrate Input-to-State Stability under model mismatch and disturbances

**Manuscript Section:** (NEW) Sections 4.X-4.Y - ISS Validation

#### 5a. Model Mismatch Study

**Run:**

```bash
python scripts/run_all_studies.py --studies model_mismatch
```

**Requires:** CARLA server running

**Validation:**

- Kinematic model (NMPC) vs dynamic model (CARLA)
- Bounded deviation: ||x_sim - x_carla|| ≤ threshold
- ISS gain estimation: γ = max(||Δx||) / max(||Δu||)

**Expected ISS Properties:**

- Max deviation < 2.0 m (typical)
- ISS gain γ < 5.0
- Wilcoxon p-value indicates statistical similarity

#### 5b. Disturbance Rejection Study

**Run:**

```bash
python scripts/run_all_studies.py --studies disturbance
```

**Disturbance Types:**

- Gaussian noise: N(0, σ²)
- Bounded uniform: U[-d_max, d_max]
- Sinusoidal: A·sin(2πft)
- Combined

**Expected ISS Properties:**

- Bounded deviation under all disturbances
- Recovery time < 5s (typical)
- Control effort increase < 50%

---

## Troubleshooting

### Issue: CARLA Connection Timeout

**Symptom:**

```
RuntimeError: time-out of 10000ms while waiting for the simulator
```

**Solution:**

1. Ensure CARLA server is running:
   ```bash
   ./CarlaUE4.sh -quality-level=Low -RenderOffScreen
   ```
2. Check firewall settings (port 2000)
3. Verify CARLA server IP in `simu/carla_simu.py`:
   ```python
   CARLA_SERVER_IP = 'localhost'  # or '192.168.x.x'
   ```

---

### Issue: Solver Convergence Failure

**Symptom:**

```
RuntimeError: Infeasible_Problem_Detected
```

**Solution:**

1. Check parameter bounds in scenario config
2. Reduce horizon length: N = 10 → 8
3. Increase initial velocity: v_init = 0.1 → 0.5
4. Relax terminal constraints

---

### Issue: Import Errors

**Symptom:**

```
ModuleNotFoundError: No module named 'casadi'
```

**Solution:**

```bash
# Verify environment activation
conda activate nmpc  # or source venv/bin/activate

# Reinstall dependencies
pip install -r requirements.txt --upgrade

# Test imports
python -c "import casadi, numpy, scipy, matplotlib"
```

---

### Issue: Figure Generation Fails

**Symptom:**

```
ValueError: could not convert string to float
```

**Solution:**

1. Check that simulations completed successfully
2. Verify history files exist:
   ```bash
   ls data/histories/
   ```
3. Regenerate figures manually:
   ```python
   from scripts.regenerate_figures import regenerate_all
   regenerate_all(output_dir='figures')
   ```

---

## Performance Benchmarks

Expected execution times on reference platforms:

| Study                        | RPi5 (8GB)     | Xavier AGX   | Desktop (i7) |
| ---------------------------- | -------------- | ------------ | ------------ |
| Single scenario              | 2-3 min        | 1-2 min      | 30-60 s      |
| Ablation (6 configs)         | 15-20 min      | 10-12 min    | 5-8 min      |
| Sensitivity (20 configs)     | 45-60 min      | 30-40 min    | 15-25 min    |
| Curvature (7 configs)        | 20-25 min      | 12-15 min    | 8-12 min     |
| Model mismatch (3 scenarios) | N/A\*          | 15-20 min    | 10-15 min    |
| Disturbance (9 configs)      | 25-30 min      | 15-20 min    | 10-15 min    |
| **Total (all studies)**      | **~3-4 hours** | **~2 hours** | **~1 hour**  |

\*Model mismatch requires CARLA, not tested on RPi5

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{belkebir2025nmpc,
  title={Real-Time Embedded NMPC for Autonomous Vehicle Path Tracking with Curvature-Aware Velocity Adaptation and Sensitivity Analysis},
  author={Belkebir, Taoufik and Belkebir, Hicham and Mansouri, Anass},
  journal={Automation},
  volume={1},
  number={1},
  pages={0--30},
  year={2025},
  publisher={MDPI}
}
```

---

## Support

For issues and questions:

- **GitHub Issues:** https://github.com/Taoufik-B/R-NMPC-AGX-RPI/issues
- **Email:** taoufik.belkebir@outlook.de
- **Documentation:** See `docs/` directory

---

## License

This project is licensed under the Creative Commons Attribution (CC BY 4.0) License - see LICENSE file for details.

---

**Last Updated:** October 29, 2025
