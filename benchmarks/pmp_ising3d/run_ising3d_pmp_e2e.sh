#!/usr/bin/env bash
# End-to-end 3D Ising conformal bootstrap PMP benchmark (Section 4.6, Tables 7-8):
# sdpx-pmp2sdp + sdpx solve across working precisions (256, 512, 1024 bits)
# and thread/rank counts.
#
# Usage:
#   ./run_ising3d_pmp_e2e.sh /path/to/ising_L27_pmp.xml [threads=64] [precision=1024] [ranks=1]
set -euo pipefail

PMP_XML="${1:?Usage: $0 /path/to/pmp.xml [threads=64] [precision=1024] [ranks=1]}"
THREADS="${2:-64}"
PREC="${3:-1024}"
RANKS="${4:-1}"
WORKDIR="${WORKDIR:-./work_ising3d_p${PREC}}"
SDPX_BIN="${SDPX_BIN:-sdpx}"
PMP2SDP_BIN="${PMP2SDP_BIN:-sdpx-pmp2sdp}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$WORKDIR"
rm -rf "$WORKDIR/sdp_sdpx"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

SETTINGS_FILE="$SCRIPT_DIR/settings_ising3d.json"
if [ "$PREC" -lt 512 ]; then
    SETTINGS_FILE="$WORKDIR/settings_p${PREC}.json"
    cat > "$SETTINGS_FILE" <<'EOF'
{
  "tol_gap_abs": "1e-15",
  "tol_gap_rel": "1e-15",
  "tol_feas": "1e-15",
  "tol_infeas_abs": "1e-15",
  "tol_infeas_rel": "1e-15",
  "max_iter": 500
}
EOF
fi

echo ">>> Step 1: sdpx-pmp2sdp (${PREC}-bit, threads=${THREADS})"
/usr/bin/time -f "TIME pmp2sdp wall_s=%e max_rss_kb=%M" \
    "$PMP2SDP_BIN" --input "$PMP_XML" --output "$WORKDIR/sdp_sdpx" \
    --precision "$PREC" --threads "$THREADS"

echo ">>> Step 2: sdpx solve (${PREC}-bit, ranks=${RANKS} x threads=${THREADS})"
if [ "$RANKS" -gt 1 ]; then
    /usr/bin/time -f "TIME solve wall_s=%e max_rss_kb=%M" \
        mpirun -np "$RANKS" "$SDPX_BIN" "$WORKDIR/sdp_sdpx" \
        --precision "$PREC" --threads "$THREADS" \
        --settings "$SETTINGS_FILE" \
        --output "$WORKDIR/solution.json"
else
    /usr/bin/time -f "TIME solve wall_s=%e max_rss_kb=%M" \
        "$SDPX_BIN" "$WORKDIR/sdp_sdpx" \
        --precision "$PREC" --threads "$THREADS" \
        --settings "$SETTINGS_FILE" \
        --output "$WORKDIR/solution.json"
fi
