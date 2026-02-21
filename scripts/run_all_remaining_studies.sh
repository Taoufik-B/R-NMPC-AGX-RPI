#!/bin/bash
################################################################################
# Master Script: Run All Remaining Studies (Post Bug Fix)
# 
# Runs: ISS experiments, Model Mismatch, and Curvature studies
# Strategy:
#   - Simulation studies: Run in parallel (fast, no CARLA needed)
#   - CARLA studies: Run sequentially (requires CARLA server)
#   - Prefer CARLA mode when available for realism
#
# Author: R-NMPC-AGX-RPI Project
# Date: November 10, 2025
################################################################################

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Activate virtual environment
source "$PROJECT_DIR/../.venv/bin/activate"

echo ""
echo "════════════════════════════════════════════════════════════════════════"
echo "  RUNNING ALL REMAINING STUDIES (POST BUG FIX)"
echo "════════════════════════════════════════════════════════════════════════"
echo ""
echo "Studies to run:"
echo "  1. ISS Margin Study (simulation, parallel)"
echo "  2. Model Mismatch Study (CARLA, sequential)"
echo "  3. Curvature Study (CARLA, sequential)"
echo ""
echo "Note: This will take several hours to complete."
echo "      - Simulation studies: ~30-45 min (parallel)"
echo "      - CARLA studies: ~2-3 hours (sequential)"
echo ""
read -p "Continue? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 1
fi

# Create logs directory
LOGS_DIR="$PROJECT_DIR/logs/studies"
mkdir -p "$LOGS_DIR"

# Timestamp for this run
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

################################################################################
# PHASE 1: ISS MARGIN STUDY (Simulation, Fast, Parallel)
################################################################################

echo ""
echo "${BLUE}════════════════════════════════════════════════════════════════════════${NC}"
echo "${BLUE}  PHASE 1/3: ISS MARGIN STUDY (Simulation Mode)${NC}"
echo "${BLUE}════════════════════════════════════════════════════════════════════════${NC}"
echo ""
echo "Running ISS margin experiments with disturbances..."
echo "Mode: Simulation (no CARLA needed)"
echo "Parallelization: Automatic (via script's internal multiprocessing)"
echo ""

LOG_FILE="$LOGS_DIR/iss_margin_study_${TIMESTAMP}.log"

python "$SCRIPT_DIR/run_iss_margin_study.py" \
    --mode simulation \
    --disturbances position velocity heading steering \
    2>&1 | tee "$LOG_FILE"

if [ $? -eq 0 ]; then
    echo "${GREEN}✅ ISS Margin Study completed successfully!${NC}"
else
    echo "${RED}❌ ISS Margin Study failed! Check log: $LOG_FILE${NC}"
    exit 1
fi

################################################################################
# PHASE 2: MODEL MISMATCH STUDY (CARLA, Sequential)
################################################################################

echo ""
echo "${BLUE}════════════════════════════════════════════════════════════════════════${NC}"
echo "${BLUE}  PHASE 2/3: MODEL MISMATCH STUDY (CARLA Mode)${NC}"
echo "${BLUE}════════════════════════════════════════════════════════════════════════${NC}"
echo ""
echo "Testing robustness to model parameter mismatches..."
echo "Mode: CARLA (sequential execution)"
echo "Scenarios: All 3 (straight, roundabout, intersection)"
echo ""
echo "⚠️  IMPORTANT: Ensure CARLA server is running!"
echo "   If not running, start it now in another terminal:"
echo "   cd /home/taoufik/CARLA_0.9.15 && ./CarlaUE4.sh -quality-level=Low"
echo ""
read -p "CARLA server running? Continue? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Skipping Model Mismatch Study. Run it manually later:"
    echo "  python scripts/run_model_mismatch_study.py --mode carla"
else
    LOG_FILE="$LOGS_DIR/model_mismatch_study_${TIMESTAMP}.log"
    
    python "$SCRIPT_DIR/run_model_mismatch_study.py" \
        --mode carla \
        --scenarios straight_0 roundabout_r intersection_g \
        2>&1 | tee "$LOG_FILE"
    
    if [ $? -eq 0 ]; then
        echo "${GREEN}✅ Model Mismatch Study completed successfully!${NC}"
    else
        echo "${RED}❌ Model Mismatch Study failed! Check log: $LOG_FILE${NC}"
        echo "   You can retry with: python scripts/run_model_mismatch_study.py --mode carla"
    fi
fi

################################################################################
# PHASE 3: CURVATURE STUDY (CARLA, Sequential)
################################################################################

echo ""
echo "${BLUE}════════════════════════════════════════════════════════════════════════${NC}"
echo "${BLUE}  PHASE 3/3: CURVATURE STUDY (CARLA Mode)${NC}"
echo "${BLUE}════════════════════════════════════════════════════════════════════════${NC}"
echo ""
echo "Analyzing tracking performance across varying path curvatures..."
echo "Mode: CARLA (sequential execution)"
echo "Scenarios: All 3 (straight, roundabout, intersection)"
echo ""

if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "CARLA server still running from previous phase."
    read -p "Continue with Curvature Study? (y/n) " -n 1 -r
    echo
fi

if [[ $REPLY =~ ^[Yy]$ ]]; then
    LOG_FILE="$LOGS_DIR/curvature_study_${TIMESTAMP}.log"
    
    python "$SCRIPT_DIR/run_curvature_study.py" \
        --mode carla \
        --scenarios straight_0 roundabout_r intersection_g \
        2>&1 | tee "$LOG_FILE"
    
    if [ $? -eq 0 ]; then
        echo "${GREEN}✅ Curvature Study completed successfully!${NC}"
    else
        echo "${RED}❌ Curvature Study failed! Check log: $LOG_FILE${NC}"
        echo "   You can retry with: python scripts/run_curvature_study.py --mode carla"
    fi
else
    echo "Skipping Curvature Study. Run it manually later:"
    echo "  python scripts/run_curvature_study.py --mode carla"
fi

################################################################################
# SUMMARY
################################################################################

echo ""
echo "════════════════════════════════════════════════════════════════════════"
echo "  STUDY EXECUTION SUMMARY"
echo "════════════════════════════════════════════════════════════════════════"
echo ""
echo "Completed studies:"
echo "  ✓ ISS Margin Study"
echo "  ✓ Model Mismatch Study (if CARLA was available)"
echo "  ✓ Curvature Study (if CARLA was available)"
echo ""
echo "Results locations:"
echo "  - ISS: results/iss_experiments/"
echo "  - Model Mismatch: results/model_mismatch/"
echo "  - Curvature: results/curvature/"
echo ""
echo "Logs saved to: $LOGS_DIR"
echo ""
echo "Next steps:"
echo "  1. Verify results: python scripts/verify_study_results.py"
echo "  2. Generate figures: python scripts/generate_all_figures.py"
echo "  3. Update manuscript with new (corrected) data"
echo ""
echo "════════════════════════════════════════════════════════════════════════"
echo ""
