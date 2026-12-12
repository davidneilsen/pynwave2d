#!/bin/bash
# rf13: shift-weighted KO (ko_shift = 1) + h = 0.03 level.  See bssn_puncture_plan.md.
cd "$(dirname "$0")"
C="--sigma 0.1 --width 0.5 --conformal-var dchi"
R03="--levels 0 --refine 2.6666666666666665 --label h0.03 --cfl 0.08333333333333333"
python gen_runs.py --campaign rf13 --configs C6h C6hm E6cm C4h C4hm E4cm --levels 1 2 $C --ko-shift 1.0 --run -j 4 > rf13_L12.log 2>&1 &
python gen_runs.py --campaign rf13 --configs C6h C6hm E6cm C4h C4hm E4cm $R03 $C --ko-shift 1.0 --run -j 2 > rf13_h03.log 2>&1 &
python gen_runs.py --campaign rf13base --configs E4 E6 C4h C4hm C6h C6hm E6cm E4cm $R03 $C --run -j 3 > rf13base_h03.log 2>&1 &
wait
echo ALL DONE
