#!/usr/bin/env bash
# Run one mode of the Llama Guard baseline on a RunPod pod, from the pushed checkout.
#
#   scripts/runpod/run_on_pod.sh check
#   scripts/runpod/run_on_pod.sh download
#   scripts/runpod/run_on_pod.sh benchmark <fold> [--price-per-hour P]
#   scripts/runpod/run_on_pod.sh smoke <fold>
#   scripts/runpod/run_on_pod.sh run <fold> [<fold> ...] [--price-per-hour P]
#   scripts/runpod/run_on_pod.sh run --all-data [--price-per-hour P]
#   scripts/runpod/run_on_pod.sh wipe
#
# `check` tests the driver, the card and bitsandbytes and nothing else, so run it first: it fails
# before anything big is downloaded. `download` fetches the public model snapshot into
# HF_HOME (/workspace/hf-cache, a network volume, public data only); it needs HF_TOKEN, a
# RunPod Secret, and no GPU. Every other mode runs with HF_HUB_OFFLINE=1 and without HF_TOKEN.
# `run` obeys llama_guard.max_hours of params.yaml and exits non-zero if the limit cut training
# short. The checkout, the private data, the outputs and the logs are on the container disk
# (/root); `wipe` deletes the data and the logs there, to run after `pull_from_pod.sh`.
# GPU telemetry every 10 s goes to gpu_telemetry.csv in each run directory.
set -euo pipefail
umask 077
set +x

REQUIRED_CUDA="13.2"
TELEMETRY_SECONDS=10
TELEMETRY_QUERY="timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm"
USAGE="usage: run_on_pod.sh check | download | benchmark <fold> | smoke <fold> | run <fold>... | run --all-data | wipe"
GUARD_OUTPUT="data/models/training/llama-guard"

fail_usage() {
    printf '%s\n' "${USAGE}" >&2
    exit 2
}

mode="${1:-}"
[[ -n "${mode}" ]] || fail_usage
shift
folds=()
flags=()
case "${mode}" in
    check | download | wipe)
        [[ "$#" -eq 0 ]] || fail_usage
        ;;
    benchmark | smoke)
        [[ "$#" -ge 1 && "$1" =~ ^[1-9][0-9]*$ ]] || fail_usage
        folds=("$1")
        shift
        flags=("--${mode}" "--fold" "${folds[0]}" "$@")
        ;;
    run)
        if [[ "${1:-}" == "--all-data" ]]; then
            shift
            flags=("--all-data" "$@")
        else
            while [[ "$#" -gt 0 && "$1" =~ ^[1-9][0-9]*$ ]]; do
                folds+=("$1")
                shift
            done
            [[ "${#folds[@]}" -ge 1 ]] || fail_usage
            flags=("--fold" "${folds[@]}" "$@")
        fi
        ;;
    *)
        fail_usage
        ;;
esac

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${root}"
export HF_HOME="${HF_HOME:-/workspace/hf-cache}"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"
export HF_HUB_DISABLE_TELEMETRY="1"
logs="${GUARD_LOGS:-/root/logs}"

wipe_private_data() {
    for directory in "${root}/data" "${logs}"; do
        if [[ -d "${directory}" ]]; then
            find "${directory}" -delete
            printf 'removed %s\n' "${directory}"
        fi
    done
}

if [[ "${mode}" == "wipe" ]]; then
    wipe_private_data
    printf 'the private data and the logs are gone from this pod; now terminate it and delete its volume\n'
    exit 0
fi

driver_cuda_ok() {
    local reported
    reported="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
    if [[ -z "${reported}" ]]; then
        printf 'nvidia-smi reports no CUDA version: this pod has no usable GPU driver\n' >&2
        return 1
    fi
    printf 'the pod driver supports CUDA %s (this torch build needs %s)\n' "${reported}" "${REQUIRED_CUDA}"
    [[ "$(printf '%s\n%s\n' "${REQUIRED_CUDA}" "${reported}" | sort -V | head -n 1)" == "${REQUIRED_CUDA}" ]]
}

require_token() {
    if [[ -z "${HF_TOKEN:-}" ]]; then
        printf 'HF_TOKEN is not set: expose the RunPod Secret as the environment variable HF_TOKEN\n' >&2
        printf '(in an interactive ssh shell, or after: source /etc/rp_environment)\n' >&2
        exit 4
    fi
}

install_uv() {
    local requirements="${root}/scripts/runpod/uv-requirements.txt" pinned installed
    pinned="$(sed -n 's/^uv==\([0-9][0-9.]*\).*/\1/p' "${requirements}")"
    [[ -n "${pinned}" ]] || { printf '%s has no pinned uv\n' "${requirements}" >&2; exit 6; }
    export PATH="${HOME}/.local/bin:${PATH}"
    installed="$(uv --version 2>/dev/null | awk '{print $2}')"
    if [[ "${installed}" == "${pinned}" ]]; then
        return
    fi
    python3 -m pip install --quiet --require-hashes --only-binary :all: --no-deps -r "${requirements}"
}

install_environment() {
    install_uv
    uv sync --locked --extra gpu --no-dev
}

guard() {
    uv run --no-sync python -m banhammer.models.llama_guard_main "$@"
}

prepare_directories() {
    mkdir -p "${HF_HOME}" "${logs}"
    chmod 700 "${HF_HOME}" "${logs}"
}

if [[ "${mode}" == "download" ]]; then
    require_token
    prepare_directories
    install_environment
    guard --download
    exit 0
fi

# S5: after the download no mode needs the network or the token, so neither is available to it
export HF_HUB_OFFLINE=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN

if ! driver_cuda_ok; then
    printf 'choose another pod: filter Secure Cloud by CUDA version %s or newer\n' "${REQUIRED_CUDA}" >&2
    exit 3
fi
prepare_directories
install_environment
guard --check-gpu
if [[ "${mode}" == "check" ]]; then
    printf 'the card, its driver and bitsandbytes work\n'
    exit 0
fi

run_directories=()
case "${mode}" in
    benchmark) run_directories=("${GUARD_OUTPUT}/benchmark") ;;
    smoke) run_directories=("${GUARD_OUTPUT}/qlora-smoke/fold_${folds[0]}") ;;
    run)
        if [[ "${#folds[@]}" -eq 0 ]]; then
            run_directories=("${GUARD_OUTPUT}/qlora/all")
        else
            for fold in "${folds[@]}"; do
                run_directories+=("${GUARD_OUTPUT}/qlora/fold_${fold}")
            done
        fi
        ;;
esac

stamp="$(date +%Y%m%dT%H%M%S)"
log="${logs}/${mode}-${stamp}.log"
telemetry="${logs}/gpu_telemetry-${mode}-${stamp}.csv"
nvidia-smi --query-gpu="${TELEMETRY_QUERY}" --format=csv -l "${TELEMETRY_SECONDS}" >"${telemetry}" 2>/dev/null &
telemetry_pid=$!
stop_telemetry() {
    kill "${telemetry_pid}" 2>/dev/null || true
}
trap stop_telemetry EXIT

set +e
guard "${flags[@]}" 2>&1 | tee "${log}"
status="${PIPESTATUS[0]}"
set -e
stop_telemetry
chmod 600 "${log}" "${telemetry}"
for directory in "${run_directories[@]}"; do
    if [[ -d "${directory}" ]]; then
        cp "${telemetry}" "${directory}/gpu_telemetry.csv"
    fi
done

printf '\n== finished with exit status %s; log %s ==\n' "${status}" "${log}"
printf 'copy back from your own machine (nothing else on the pod is worth keeping):\n'
case "${mode}" in
    run) printf '  scripts/runpod/pull_from_pod.sh <host> <port> %s\n' "${folds[*]:-all}" ;;
    benchmark) printf '  scripts/runpod/pull_from_pod.sh <host> <port> benchmark\n' ;;
    smoke) printf '  (a smoke run keeps nothing worth copying; read the printed report)\n' ;;
esac
printf 'THEN run `scripts/runpod/run_on_pod.sh wipe` here, and terminate the pod and delete its volume in the RunPod console: billing runs until you do.\n'
if [[ "${status}" -ne 0 ]]; then
    printf 'a non-zero status after a "run" can mean the wall-clock limit ended training early:\n'
    printf 'the folds were still scored and written; read the fold report before deciding.\n'
fi
exit "${status}"
