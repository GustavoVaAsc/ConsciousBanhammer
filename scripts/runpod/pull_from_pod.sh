#!/usr/bin/env bash
# Copy the guard's results back from a RunPod pod, then show how to wipe and tear it down.
#
#   EXPECTED_FINGERPRINT=SHA256:... scripts/runpod/pull_from_pod.sh <host> <port> <fold>...
#   EXPECTED_FINGERPRINT=SHA256:... scripts/runpod/pull_from_pod.sh <host> <port> all
#   EXPECTED_FINGERPRINT=SHA256:... scripts/runpod/pull_from_pod.sh <host> <port> benchmark
#
# Copies <output>/llama-guard/qlora/fold_<k>/ (predictions, adapter, reports, run.log,
# environment.json, timing.json, gpu_telemetry.csv, step metrics, truncated_pairs.json) for each
# fold, qlora/all/ for `all`, or the benchmark directory, and the logs of the pod. Only regular
# files and directories are accepted from the pod (no links, devices or special files). Files
# here are 0600, directories 0700. LOCAL_OUTPUT overrides where they go.
set -euo pipefail
umask 077

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/runpod/common.sh
source "${here}/common.sh"
require_arguments "pull_from_pod.sh <host> <port> <fold>... | all | benchmark" "$@"
host="$1"
port="$2"
shift 2
validate_target "${host}" "${port}"
validate_environment
for item in "$@"; do
    [[ "${item}" =~ ^([1-9][0-9]{0,2}|all|benchmark)$ ]] ||
        fail "not a fold number, \"all\" or \"benchmark\": ${item}"
done

repository="$(cd "${here}/../.." && pwd)"
destination="${LOCAL_OUTPUT:-${repository}/${GUARD_OUTPUT}}"
warn_old_rsync
pin_host_key "${host}" "${port}"
build_ssh "${port}"
target="${REMOTE_USER}@${host}"
mkdir -p "${destination}/qlora"
chmod 700 "${destination}" "${destination}/qlora"

pull() {
    rsync -az --chmod=D700,F600 --no-links --no-devices --no-specials -e "${RSYNC_SHELL}" \
        "${target}:${REMOTE_ROOT}/${GUARD_OUTPUT}/$1/" "${destination}/$2/"
}

for item in "$@"; do
    case "${item}" in
        benchmark) pull benchmark benchmark ;;
        all) pull qlora/all qlora/all ;;
        *) pull "qlora/fold_${item}" "qlora/fold_${item}" ;;
    esac
done
rsync -az --chmod=D700,F600 --no-links --no-devices --no-specials -e "${RSYNC_SHELL}" \
    "${target}:${GUARD_LOGS_REMOTE:-/root/logs}/" "${destination}/pod_logs/" || true

printf 'copied to %s\n' "${destination}"
printf 'NOW wipe the private data and logs on the pod (check the copy first):\n'
printf "  ssh %s%s@%s 'cd %s && scripts/runpod/run_on_pod.sh wipe'\n" \
    "$(printf '%q ' "${SSH_OPTIONS[@]}")" "${REMOTE_USER}" "${host}" "${REMOTE_ROOT}"
printf 'THEN terminate the pod and delete its volume in the RunPod console (billing continues otherwise)\n'
