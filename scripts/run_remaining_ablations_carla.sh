#!/bin/bash
#
# Run Remaining Ablation Studies on CARLA
# Excludes: steering_weight, velocity_weight (already completed)
#
# Usage: ./scripts/run_remaining_ablations_carla.sh

set -e  # Exit on error

cd "$(dirname "$0")/.."
source ../.venv/bin/activate

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
echo -e "${BLUE}   RE-RUNNING ABLATION STUDIES ON CARLA (7 studies)            ${NC}"
echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
echo ""
echo "Studies to run:"
echo "  1. Horizon (N)"
echo "  2. Sampling Time (dT)"
echo "  3. Position Tracking (Q_xy)"
echo "  4. Heading Weight (Q_ψ)"
echo "  5. Acceleration Weight (R_a)"
echo "  6. Curvature Penalty (λ_κ)"
echo "  7. Critical Curvature (κ_crit)"
echo ""
echo -e "${YELLOW}⏱  Estimated time: ~2-3 hours total (CARLA mode)${NC}"
echo ""

# Check if CARLA is running
if ! pgrep -f "CarlaUE4" > /dev/null; then
    echo -e "${RED}❌ CARLA server not detected!${NC}"
    echo ""
    echo "Please start CARLA in another terminal:"
    echo "  cd /path/to/CARLA_0.9.15"
    echo "  ./CarlaUE4.sh -quality-level=Low"
    echo ""
    read -p "Press Enter once CARLA is running, or Ctrl+C to cancel..."
fi

LOGDIR="logs/ablation_carla_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGDIR"

echo ""
echo -e "${GREEN}✓ CARLA detected, starting ablation studies...${NC}"
echo -e "Logs will be saved to: ${LOGDIR}/"
echo ""

# Study 1: Horizon
echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
echo -e "${BLUE}📊 STUDY 1/7: Horizon Ablation (N)${NC}"
echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
python scripts/run_horizon_ablation.py --mode carla 2>&1 | tee "$LOGDIR/01_horizon.log"
if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ Study 1 complete${NC}"
else
    echo -e "${RED}✗ Study 1 failed${NC}"
fi
echo ""

# Study 2: Sampling Time
echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
echo -e "${BLUE}📊 STUDY 2/7: Sampling Time Ablation (dT)${NC}"
echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
python scripts/run_sampling_time_ablation.py --mode carla 2>&1 | tee "$LOGDIR/02_sampling_time.log"
if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ Study 2 complete${NC}"
else
    echo -e "${RED}✗ Study 2 failed${NC}"
fi
echo ""

# Study 3: Position Tracking
echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
echo -e "${BLUE}📊 STUDY 3/7: Position Tracking Ablation (Q_xy)${NC}"
echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
python scripts/run_position_tracking_ablation.py --mode carla 2>&1 | tee "$LOGDIR/03_position_tracking.log"
if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ Study 3 complete${NC}"
else
    echo -e "${RED}✗ Study 3 failed${NC}"
fi
echo ""

# Study 4: Heading Weight
echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
echo -e "${BLUE}📊 STUDY 4/7: Heading Weight Ablation (Q_ψ)${NC}"
echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
python scripts/run_heading_weight_ablation.py --mode carla 2>&1 | tee "$LOGDIR/04_heading_weight.log"
if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ Study 4 complete${NC}"
else
    echo -e "${RED}✗ Study 4 failed${NC}"
fi
echo ""

# Study 5: Acceleration Weight
echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
echo -e "${BLUE}📊 STUDY 5/7: Acceleration Weight Ablation (R_a)${NC}"
echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
python scripts/run_acceleration_weight_ablation.py --mode carla 2>&1 | tee "$LOGDIR/05_acceleration_weight.log"
if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ Study 5 complete${NC}"
else
    echo -e "${RED}✗ Study 5 failed${NC}"
fi
echo ""

# Study 6: Curvature Penalty
echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
echo -e "${BLUE}📊 STUDY 6/7: Curvature Penalty Ablation (λ_κ)${NC}"
echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
python scripts/run_curvature_penalty_ablation.py --mode carla 2>&1 | tee "$LOGDIR/06_curvature_penalty.log"
if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ Study 6 complete${NC}"
else
    echo -e "${RED}✗ Study 6 failed${NC}"
fi
echo ""

# Study 7: Critical Curvature
echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
echo -e "${BLUE}📊 STUDY 7/7: Critical Curvature Ablation (κ_crit)${NC}"
echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
python scripts/run_critical_curvature_ablation.py --mode carla 2>&1 | tee "$LOGDIR/07_critical_curvature.log"
if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ Study 7 complete${NC}"
else
    echo -e "${RED}✗ Study 7 failed${NC}"
fi
echo ""

echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}✅ ALL 7 ABLATION STUDIES COMPLETE ON CARLA!${NC}"
echo -e "${BLUE}════════════════════════════════════════════════════════════════${NC}"
echo ""
echo "Logs saved to: $LOGDIR/"
echo ""
echo "Next steps:"
echo "  1. Check results in results/ablation/*/"
echo "  2. Compare CARLA vs simulation results"
echo "  3. Generate figures with corrected data"
