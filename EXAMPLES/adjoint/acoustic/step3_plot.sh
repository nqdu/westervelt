#!/bin/bash
# kernels_l2.png and kernels_cc.png from the slice of step2. CLIP: the percentile
# of |K| where the symmetric colour scale ends (default 99, 100 = max|K|), SMOOTH: the
# sigma of the Gaussian smoothing, model length units (default 1% of the slice width, 0: none)
set -e
python3 ../kernel_slice.py plot --clip ${CLIP:-99} ${SMOOTH:+--smooth $SMOOTH}
