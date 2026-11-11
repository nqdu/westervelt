#!/bin/bash
# kernels_l2.png and kernels_cc.png from the slice of step2. CLIP: the percentile
# of |K| where the symmetric colour scale ends (default 99, 100 = max|K|)
set -e
python3 ../kernel_slice.py plot --clip ${CLIP:-99}
