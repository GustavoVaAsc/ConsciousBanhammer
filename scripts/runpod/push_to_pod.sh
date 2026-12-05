#!/usr/bin/env bash
# Copy the code, and unless --code-only the private training data, to a RunPod pod over ssh.
#
#   EXPECTED_FINGERPRINT=SHA256:... scripts/runpod/push_to_pod.sh <host> <port> [--code-only]
#
# `--code-only` is for the pod that only downloads the public model: no private data goes there.
# Environment: EXPECTED_FINGERPRINT (required, the pod's ed25519 fingerprint read in the RunPod
# web terminal), SSH_KEY, DATA_DIR (default data/models/training_data), REMOTE_ROOT (default
# /root/banhammer, the container disk: the private data never goes on a network volume).
# Files on the pod are 0600 and directories 0700. The Hugging Face token is never copied: it
# reaches the pod only as the environment variable of a RunPod Secret.
set -euo pipefail
umask 077

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/runpod/common.sh
source "${here}/common.sh"
require_arguments "push_to_pod.sh <host> <port> [--code-only]" "$@"
host="$1"
port="$2"
code_only="no"
if [[ "${3:-}" == "--code-only" ]]; then
    code_only="yes"
elif [[ -n "${3:-}" ]]; then
    fail "usage: push_to_pod.sh <host> <port> [--code-only]"
fi
validate_target "${host}" "${port}"
validate_environment
repository="$(cd "${here}/../.." && pwd)"
if [[ "${code_only}" == "no" && ! -f "${repository}/${DATA_DIR}/training_examples.jsonl" ]]; then
    fail "no training data in ${repository}/${DATA_DIR}" 1
fi

pin_host_key "${host}" "${port}"
build_ssh "${port}"
target="${REMOTE_USER}@${host}"
root_q="$(printf '%q' "${REMOTE_ROOT}")"
data_q="$(printf '%q' "${REMOTE_ROOT}/${DATA_DIR}")"

remote "${target}" "umask 077 && mkdir -p ${root_q} && chmod 700 ${root_q}"
if [[ "${code_only}" == "no" ]]; then
    remote "${target}" "umask 077 && mkdir -p ${data_q} && chmod 700 ${data_q}"
fi

commit="$(git -C "${repository}" rev-parse HEAD)"
if [[ -n "$(git -C "${repository}" status --porcelain)" ]]; then
    commit="${commit}-dirty"
fi
printf '%s\n' "${commit}" | remote "${target}" "umask 077 && cat > ${root_q}/GIT_COMMIT"

cd "${repository}"
rsync -az --chmod=D700,F600 --no-links --no-devices --no-specials -e "${RSYNC_SHELL}" --relative \
    pyproject.toml uv.lock params.yaml src scripts/runpod "${target}:${REMOTE_ROOT}/"
if [[ "${code_only}" == "no" ]]; then
    rsync -az --chmod=D700,F600 --no-links --no-devices --no-specials -e "${RSYNC_SHELL}" \
        "${DATA_DIR}/" "${target}:${REMOTE_ROOT}/${DATA_DIR}/"
fi

printf 'pushed the code%s to %s:%s\n' \
    "$([[ "${code_only}" == "no" ]] && printf ' and %s' "${DATA_DIR}")" "${host}" "${REMOTE_ROOT}"
printf 'next: ssh in (an interactive shell, so the RunPod Secret is in the environment) and run\n'
printf '  cd %s && scripts/runpod/run_on_pod.sh %s\n' "${REMOTE_ROOT}" \
    "$([[ "${code_only}" == "yes" ]] && printf 'download' || printf 'check')"
