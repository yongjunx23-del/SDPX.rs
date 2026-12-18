#!/usr/bin/env bash
# Compatibility for the positional XML driver. Only the MPI launcher needs
# a directory shared by all ranks. The ordinary benchmark samples in memory.
set -euo pipefail
input="${1:?Usage: $0 PMP.xml [threads=64] [precision=1024] [ranks=1]}"
threads="${2:-64}"
precision="${3:-1024}"
ranks="${4:-1}"
here="$(cd "$(dirname "$0")" && pwd)"
work="${WORKDIR:-./work_ising3d_p$precision}"
mkdir -p "$work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

if [[ "$ranks" == 1 ]]; then
    exec python3 "$here/../bench.py" pmp_ising3d --input "$input" \
        --precision "$precision" --threads "$threads" --profile "${PROFILE:-release}" \
        --result "$work/solution.json"
fi

# Preserve SDPB normalization, block metadata and original objectives in
# the MPI CLI. Every run owns its directory, including incomplete runs.
run=$(mktemp -d "$work/mpi.XXXXXXXX")
"${PMP2SDP_BIN:-sdpx-pmp2sdp}" --input "$input" --output "$run/sdp" \
    --precision "$precision" --threads "$threads"
exec mpirun -np "$ranks" "${SDPX_BIN:-sdpx}" "$run/sdp" --threads "$threads" \
    --precision "$precision" --settings "$here/settings_ising3d.json" \
    --output "$work/solution.json"
