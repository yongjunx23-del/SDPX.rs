#!/usr/bin/env bash
# End-to-end 3D Ising mixed-correlator conformal bootstrap PMP benchmark
# (Lambda=27, kappa_max=40, 1024-bit precision): sdpx-pmp2sdp + sdpx solve.
#
# Usage:
#   ./run_ising3d_pmp_e2e.sh /path/to/ising_L27_pmp.xml [threads=64] [ranks=1]
set -euo pipefail

PMP_XML="${1:?Usage: $0 /path/to/pmp.xml [threads] [ranks]}"
THREADS="${2:-64}"
RANKS="${3:-1}"
WORKDIR="${WORKDIR:-./work_ising3d}"
SDPX_BIN="${SDPX_BIN:-sdpx}"
PMP2SDP_BIN="${PMP2SDP_BIN:-sdpx-pmp2sdp}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$WORKDIR"
rm -rf "$WORKDIR/sdp_sdpx"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

echo ">>> Step 1: sdpx-pmp2sdp (1024-bit, threads=${THREADS})"
/usr/bin/time -f "TIME pmp2sdp wall_s=%e max_rss_kb=%M" \
    "$PMP2SDP_BIN" --input "$PMP_XML" --output "$WORKDIR/sdp_sdpx" \
    --precision 1024 --threads "$THREADS"

echo ">>> Step 2: sdpx solve (1024-bit, ranks=${RANKS} x threads=${THREADS})"
if [ "$RANKS" -gt 1 ]; then
    /usr/bin/time -f "TIME solve wall_s=%e max_rss_kb=%M" \
        mpirun -np "$RANKS" "$SDPX_BIN" "$WORKDIR/sdp_sdpx" \
        --precision 1024 --threads "$THREADS" \
        --settings "$SCRIPT_DIR/settings_ising3d.json" \
        --output "$WORKDIR/solution.json"
else
    /usr/bin/time -f "TIME solve wall_s=%e max_rss_kb=%M" \
        "$SDPX_BIN" "$WORKDIR/sdp_sdpx" \
        --precision 1024 --threads "$THREADS" \
        --settings "$SCRIPT_DIR/settings_ising3d.json" \
        --output "$WORKDIR/solution.json"
fi
