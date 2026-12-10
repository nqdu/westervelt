#!/bin/bash
# Rorqual environment of the pure-elastic scaling study: the ASI harness
# (../../scaling_asi/lib.sh via its rorqual/env.sh) with PHYSICS=el.
export PHYSICS=el
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../../scaling_asi/rorqual/env.sh"
