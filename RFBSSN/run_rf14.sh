#!/bin/bash
# rf14: centred explicit controls (E4c, E6c) with ko_shift 1, and h = 0.01 for the
# best CFD runs (C4h, C6h + ko_shift) and their controls.
cd "$(dirname "$0")"
C="--sigma 0.1 --width 0.5 --conformal-var dchi --ko-shift 1.0"
R03="--levels 0 --refine 2.6666666666666665 --label h0.03 --cfl 0.08333333333333333"
python gen_runs.py --campaign rf13 --configs C6h C4h E6c E4c --levels 3 $C --run -j 4 > rf14_L3.log 2>&1 &
python gen_runs.py --campaign rf13 --configs E6c E4c --levels 1 2 $C --run -j 2 > rf14_L12.log 2>&1 &
python gen_runs.py --campaign rf13 --configs E6c E4c $R03 $C --run -j 2 > rf14_h03.log 2>&1 &
wait
echo ALL DONE
