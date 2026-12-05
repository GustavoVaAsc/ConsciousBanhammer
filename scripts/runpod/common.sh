#!/usr/bin/env bash
# Shared by the local scripts: validation of what reaches a command line, the pinned host key and
# the ssh options. Source it; it defines functions and a few defaults and runs nothing.

REMOTE_ROOT="${REMOTE_ROOT:-/root/banhammer}"
REMOTE_USER="${REMOTE_USER:-root}"
DATA_DIR="${DATA_DIR:-data/models/training_data}"
GUARD_OUTPUT="data/models/training/llama-guard"
KNOWN_HOSTS_DIR="${KNOWN_HOSTS_DIR:-${HOME}/.cache/banhammer-runpod}"
MINIMUM_RSYNC="3.4.0"

fail() {
    printf '%s\n' "$1" >&2
    exit "${2:-2}"
}

require_arguments() {
    local usage="$1"
    shift
    if [[ "$#" -lt 2 ]]; then
        printf 'usage: %s\n' "${usage}" >&2
        exit 2
    fi
}

validate_target() {
    [[ "$1" =~ ^[A-Za-z0-9.-]+$ ]] || fail "not a host name or address: refused"
    [[ "$2" =~ ^[0-9]{1,5}$ && "$2" -ge 1 && "$2" -le 65535 ]] || fail "not a port: refused"
}

validate_path() {
    local name="$1" value="$2" kind="$3"
    [[ "${value}" =~ ^[A-Za-z0-9._/-]+$ ]] || fail "${name}: only letters, digits and . _ / - are allowed"
    [[ "${value}" != *..* ]] || fail "${name}: '..' is refused"
    if [[ "${kind}" == "relative" ]]; then
        [[ "${value}" != /* ]] || fail "${name}: a path relative to the checkout is required"
    else
        [[ "${value}" == /* && "${value}" != "/" ]] || fail "${name}: an absolute path other than / is required"
    fi
}

validate_environment() {
    validate_path REMOTE_ROOT "${REMOTE_ROOT}" absolute
    validate_path DATA_DIR "${DATA_DIR}" relative
    [[ "${REMOTE_USER}" =~ ^[a-z_][a-z0-9_-]*$ ]] || fail "REMOTE_USER: refused"
}

# Pin the host key of the pod: its ed25519 fingerprint, read by you in the RunPod web terminal,
# must equal EXPECTED_FINGERPRINT before the key is trusted and before anything is transferred.
pin_host_key() {
    local host="$1" port="$2" scanned fingerprint
    [[ "${EXPECTED_FINGERPRINT:-}" =~ ^SHA256:[A-Za-z0-9+/]{43}$ ]] ||
        fail "EXPECTED_FINGERPRINT (SHA256:...) is required: see the runbook, 'The host key'" 5
    scanned="$(ssh-keyscan -p "${port}" -t ed25519 "${host}" 2>/dev/null)"
    [[ -n "${scanned}" ]] || fail "no ed25519 host key from ${host}:${port}" 5
    fingerprint="$(printf '%s\n' "${scanned}" | ssh-keygen -lf - | awk '{print $2}')"
    [[ "${fingerprint}" == "${EXPECTED_FINGERPRINT}" ]] ||
        fail "the host key of ${host}:${port} is not the expected one: nothing was sent" 5
    mkdir -p "${KNOWN_HOSTS_DIR}"
    chmod 700 "${KNOWN_HOSTS_DIR}"
    KNOWN_HOSTS_FILE="${KNOWN_HOSTS_DIR}/${host}_${port}"
    printf '%s\n' "${scanned}" >"${KNOWN_HOSTS_FILE}"
    chmod 600 "${KNOWN_HOSTS_FILE}"
}

build_ssh() {
    local port="$1"
    SSH_OPTIONS=(
        -p "${port}"
        -o "UserKnownHostsFile=${KNOWN_HOSTS_FILE}"
        -o StrictHostKeyChecking=yes
        -o ServerAliveInterval=30
    )
    if [[ -n "${SSH_KEY:-}" ]]; then
        SSH_OPTIONS+=(-i "${SSH_KEY}")
    fi
    RSYNC_SHELL="ssh $(printf '%q ' "${SSH_OPTIONS[@]}")"
}

remote() {
    local target="$1" command="$2"
    ssh "${SSH_OPTIONS[@]}" "${target}" "${command}"
}

warn_old_rsync() {
    local installed
    installed="$(rsync --version | sed -n '1s/^rsync *version \([0-9][0-9.]*\).*/\1/p')"
    if [[ "$(printf '%s\n%s\n' "${MINIMUM_RSYNC}" "${installed}" | sort -V | head -n 1)" != "${MINIMUM_RSYNC}" ]]; then
        printf 'warning: rsync %s is older than %s; distributions backport the fixes of CVE-2024-12087 and CVE-2024-12088 without a new version number, so this is not an error, but check your package changelog\n' \
            "${installed}" "${MINIMUM_RSYNC}" >&2
    fi
}
