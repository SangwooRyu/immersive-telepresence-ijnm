#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
LOCAL_PROFILE_SOURCE="${PROJECT_ROOT}/emulation/profiling/result"
LOCAL_ROOT="${SCRIPT_DIR}"
QOE_ROOT="${LOCAL_ROOT}/qoe"
NODE_SPECS="${SCRIPT_DIR}/node_specs.json"

if [[ ! -f "${NODE_SPECS}" ]]; then
    echo "Missing ${NODE_SPECS}. Create it from node_specs.json.example." >&2
    exit 1
fi

REMOTE_USER="$(
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["defaults"]["remote_user"])' \
        "${NODE_SPECS}"
)"
REMOTE_PATH="$(
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["defaults"]["remote_path"])' \
        "${NODE_SPECS}"
)"
mapfile -t SERVERS < <(
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); nodes=d["nodes"]; [print(str(k) + "\t" + v["ip"]) for k,v in sorted(nodes.items(), key=lambda kv: int(kv[0])) if int(k) != 0 and v.get("ip")]' \
        "${NODE_SPECS}"
)

if [[ "${#SERVERS[@]}" -eq 0 ]]; then
    echo "No remote nodes with an ip were found in ${NODE_SPECS}." >&2
    exit 1
fi

mkdir -p "${LOCAL_ROOT}/0" "${QOE_ROOT}"

echo "Copying local profiling results..."

rsync -avP --delete \
    --delete-excluded \
    --exclude='/qoe/' \
    "${LOCAL_PROFILE_SOURCE}/" \
    "${LOCAL_ROOT}/0/"

rsync -avP --delete \
    "${LOCAL_PROFILE_SOURCE}/qoe/" \
    "${QOE_ROOT}/"

for server in "${SERVERS[@]}"; do
    IDX="${server%%$'\t'*}"
    IP="${server#*$'\t'}"

    DEST="${LOCAL_ROOT}/${IDX}"
    mkdir -p "${DEST}"

    echo "Fetching results from server ${IDX} (${IP})..."

    rsync -avP --delete \
        --delete-excluded \
        --exclude='/qoe/' \
        "${REMOTE_USER}@${IP}:${REMOTE_PATH}/" \
        "${DEST}/"

done

echo "Done."
