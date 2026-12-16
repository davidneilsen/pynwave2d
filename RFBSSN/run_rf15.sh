#!/bin/bash
# rf15: A-family with shift-weighted KO (A4h-bKO; A6h-bKO = BYU A6 D1 + 2C6_1 D2, ME6 core).
cd "$(dirname "$0")"
C="--sigma 0.1 --width 0.5 --conformal-var dchi --ko-shift 1.0"
R03="--levels 0 --refine 2.6666666666666665 --label h0.03 --cfl 0.08333333333333333"
python gen_runs.py --campaign rf13 --configs A4h A6C6h --levels 3 2 1 $C --run -j 4 > rf15_L.log 2>&1 &
python gen_runs.py --campaign rf13 --configs A4h A6C6h $R03 $C --run -j 2 > rf15_h03.log 2>&1 &
wait
echo ALL DONE
