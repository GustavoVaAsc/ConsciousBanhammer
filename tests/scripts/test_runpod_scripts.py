import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "runpod"
SCRIPT_NAMES = ["common.sh", "push_to_pod.sh", "pull_from_pod.sh", "run_on_pod.sh"]
FINGERPRINT = "SHA256:" + "A" * 43
OTHER_FINGERPRINT = "SHA256:" + "B" * 43
RSYNC_FLAGS = ("--no-links", "--no-devices", "--no-specials")


def run(
    script: str,
    *arguments: str,
    environment: dict[str, str] | None = None,
    root: Path = SCRIPTS,
    path: str = "/usr/bin:/bin",
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        ["bash", str(root / script), *arguments],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": path, "HOME": "/nonexistent", **(environment or {})},
        timeout=30,
    )


def fake_tools(directory: Path, fingerprint: str = FINGERPRINT) -> Path:
    tools = directory / "fakebin"
    tools.mkdir()
    record = directory / "calls.txt"
    scripts = {
        "ssh-keyscan": 'echo "pod ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFAKEKEYFAKEKEYFAKEKEY"',
        "ssh-keygen": f'cat > /dev/null; echo "256 {fingerprint} pod (ED25519)"',
        "ssh": f'echo "ssh $*" >> {record}; cat > /dev/null',
        "rsync": (
            'if [ "$1" = "--version" ]; then echo "rsync  version 3.2.7  protocol version 31"; '
            f'else echo "rsync $*" >> {record}; fi'
        ),
    }
    for name, body in scripts.items():
        path = tools / name
        path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return tools


def with_fakes(directory: Path, **extra: str) -> dict[str, object]:
    tools = fake_tools(directory)
    return {
        "path": f"{tools}:/usr/bin:/bin",
        "environment": {
            "EXPECTED_FINGERPRINT": FINGERPRINT,
            "KNOWN_HOSTS_DIR": str(directory / "known"),
            **extra,
        },
    }


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_every_script_is_valid_bash(name: str) -> None:
    result = subprocess.run(  # noqa: S603
        ["bash", "-n", str(SCRIPTS / name)],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name", SCRIPT_NAMES[1:])
def test_the_scripts_are_executable_and_set_a_private_umask(name: str) -> None:
    path = SCRIPTS / name
    assert path.stat().st_mode & 0o100
    assert "umask 077" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "arguments",
    [
        (),
        ("unknown",),
        ("check", "1"),
        ("wipe", "1"),
        ("benchmark",),
        ("benchmark", "x"),
        ("smoke",),
        ("run",),
        ("run", "--price-per-hour", "0.89"),
    ],
)
def test_the_run_script_validates_its_arguments_before_touching_anything(
    arguments: tuple[str, ...],
) -> None:
    result = run("run_on_pod.sh", *arguments)
    assert result.returncode == 2
    assert "usage" in result.stderr


@pytest.mark.parametrize("script", ["push_to_pod.sh", "pull_from_pod.sh"])
def test_the_copy_scripts_need_a_host_and_a_port(script: str) -> None:
    result = run(script, "only-a-host")
    assert result.returncode == 2
    assert "usage" in result.stderr


@pytest.mark.parametrize(
    ("host", "port"),
    [
        ("a;b", "22"),
        ("host name", "22"),
        ("$(id)", "22"),
        ("host", "x"),
        ("host", "70000"),
        ("host", ""),
    ],
)
def test_a_host_or_port_that_is_not_one_is_refused_before_any_connection(
    host: str, port: str, tmp_path: Path
) -> None:
    fakes = with_fakes(tmp_path)
    result = run("push_to_pod.sh", host, port, "--code-only", **fakes)  # type: ignore[arg-type]
    assert result.returncode == 2
    assert not (tmp_path / "calls.txt").exists()


@pytest.mark.parametrize(
    "environment",
    [
        {"DATA_DIR": "../data"},
        {"DATA_DIR": "/etc"},
        {"DATA_DIR": "data/it's"},
        {"DATA_DIR": "data/a b"},
        {"REMOTE_ROOT": "relative/path"},
        {"REMOTE_ROOT": "/root/../etc"},
        {"REMOTE_ROOT": "/root/o'brien"},
        {"REMOTE_ROOT": "/"},
    ],
)
def test_a_path_that_could_escape_or_break_a_command_is_refused(
    environment: dict[str, str], tmp_path: Path
) -> None:
    fakes = with_fakes(tmp_path, **environment)
    result = run("push_to_pod.sh", "pod.example", "22", "--code-only", **fakes)  # type: ignore[arg-type]
    assert result.returncode == 2
    assert not (tmp_path / "calls.txt").exists()


def test_without_the_expected_fingerprint_nothing_is_sent(tmp_path: Path) -> None:
    fakes = with_fakes(tmp_path)
    fakes["environment"] = {"KNOWN_HOSTS_DIR": str(tmp_path / "known")}  # type: ignore[index]
    result = run("push_to_pod.sh", "pod.example", "22", "--code-only", **fakes)  # type: ignore[arg-type]
    assert result.returncode == 5
    assert "EXPECTED_FINGERPRINT" in result.stderr
    assert not (tmp_path / "calls.txt").exists()


def test_a_host_key_that_is_not_the_expected_one_stops_the_transfer(tmp_path: Path) -> None:
    tools = fake_tools(tmp_path, OTHER_FINGERPRINT)
    result = run(
        "push_to_pod.sh",
        "pod.example",
        "22",
        "--code-only",
        path=f"{tools}:/usr/bin:/bin",
        environment={
            "EXPECTED_FINGERPRINT": FINGERPRINT,
            "KNOWN_HOSTS_DIR": str(tmp_path / "known"),
        },
    )
    assert result.returncode == 5
    assert "not the expected one" in result.stderr
    assert not (tmp_path / "calls.txt").exists()


def test_a_push_pins_the_key_in_a_private_file_and_never_sends_data_with_code_only(
    tmp_path: Path,
) -> None:
    fakes = with_fakes(tmp_path)
    result = run("push_to_pod.sh", "pod.example", "2222", "--code-only", **fakes)  # type: ignore[arg-type]
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls.txt").read_text(encoding="utf-8")
    assert "StrictHostKeyChecking=yes" in calls
    assert f"UserKnownHostsFile={tmp_path / 'known' / 'pod.example_2222'}" in calls
    assert "-p 2222" in calls
    assert "training_data" not in calls.split("rsync", 1)[-1]
    known = tmp_path / "known" / "pod.example_2222"
    assert stat.S_IMODE(known.stat().st_mode) == 0o600
    assert stat.S_IMODE(known.parent.stat().st_mode) == 0o700
    assert "/root/banhammer" in calls
    assert "--chmod=D700,F600" in calls


def test_every_pull_refuses_links_devices_and_special_files(tmp_path: Path) -> None:
    fakes = with_fakes(tmp_path, LOCAL_OUTPUT=str(tmp_path / "out"))
    result = run("pull_from_pod.sh", "pod.example", "22", "1", "all", "benchmark", **fakes)  # type: ignore[arg-type]
    assert result.returncode == 0, result.stderr
    rsyncs = [
        line
        for line in (tmp_path / "calls.txt").read_text(encoding="utf-8").splitlines()
        if line.startswith("rsync")
    ]
    assert len(rsyncs) == 4
    assert all(all(flag in line for flag in RSYNC_FLAGS) for line in rsyncs)
    assert "run_on_pod.sh wipe" in result.stdout
    assert result.stdout.index("wipe") < result.stdout.index("terminate")
    assert "warning: rsync 3.2.7 is older than 3.4.0" in result.stderr
    assert stat.S_IMODE((tmp_path / "out").stat().st_mode) == 0o700


def test_the_pull_script_refuses_an_item_that_is_not_a_fold_all_or_benchmark(
    tmp_path: Path,
) -> None:
    fakes = with_fakes(tmp_path)
    result = run("pull_from_pod.sh", "pod.example", "22", "../etc", **fakes)  # type: ignore[arg-type]
    assert result.returncode == 2
    assert "not a fold number" in result.stderr
    assert not (tmp_path / "calls.txt").exists()


def test_the_wipe_mode_deletes_the_data_and_the_logs_and_nothing_else(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    shutil.copytree(SCRIPTS, checkout / "scripts" / "runpod")
    (checkout / "data" / "models").mkdir(parents=True)
    (checkout / "data" / "models" / "examples.jsonl").write_text("private", encoding="utf-8")
    (checkout / "src").mkdir()
    (checkout / "src" / "keep.py").write_text("code", encoding="utf-8")
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "run.log").write_text("log", encoding="utf-8")
    result = run(
        "run_on_pod.sh",
        "wipe",
        root=checkout / "scripts" / "runpod",
        environment={"GUARD_LOGS": str(logs)},
    )
    assert result.returncode == 0, result.stderr
    assert not (checkout / "data").exists()
    assert not logs.exists()
    assert (checkout / "src" / "keep.py").read_text(encoding="utf-8") == "code"


def test_the_run_script_goes_offline_without_the_token_after_the_download() -> None:
    text = (SCRIPTS / "run_on_pod.sh").read_text(encoding="utf-8")
    after_download = text.split('if [[ "${mode}" == "download" ]]', 1)[1]
    offline = after_download.index("export HF_HUB_OFFLINE=1")
    assert "unset HF_TOKEN" in after_download[offline:]
    assert "require_token" not in after_download[offline:]
    assert "rm -rf" not in text


def test_the_pod_keeps_the_private_data_and_logs_on_the_container_disk() -> None:
    common = (SCRIPTS / "common.sh").read_text(encoding="utf-8")
    run_script = (SCRIPTS / "run_on_pod.sh").read_text(encoding="utf-8")
    assert "REMOTE_ROOT:-/root/banhammer" in common
    assert "GUARD_LOGS:-/root/logs" in run_script
    assert "HF_HOME:-/workspace/hf-cache" in run_script


def test_the_run_script_samples_the_gpu_every_ten_seconds_into_each_run_directory() -> None:
    text = (SCRIPTS / "run_on_pod.sh").read_text(encoding="utf-8")
    assert "TELEMETRY_SECONDS=10" in text
    assert "--format=csv -l" in text
    assert "gpu_telemetry.csv" in text
    assert "trap stop_telemetry EXIT" in text


def test_uv_is_installed_from_the_pinned_hashes_unless_that_exact_version_is_there() -> None:
    requirements = (SCRIPTS / "uv-requirements.txt").read_text(encoding="utf-8")
    text = (SCRIPTS / "run_on_pod.sh").read_text(encoding="utf-8")
    assert requirements.startswith("uv==")
    assert requirements.count("--hash=sha256:") >= 2
    assert "FILL_IN" not in requirements
    assert "--require-hashes" in text
    assert "--only-binary :all:" in text
    assert '"${installed}" == "${pinned}"' in text
    assert "command -v uv" not in text


def test_the_printed_wipe_command_pins_the_host_key_and_names_the_port(tmp_path: Path) -> None:
    fakes = with_fakes(tmp_path, LOCAL_OUTPUT=str(tmp_path / "out"))
    result = run("pull_from_pod.sh", "pod.example", "2222", "all", **fakes)  # type: ignore[arg-type]
    assert result.returncode == 0, result.stderr
    wipe = next(line for line in result.stdout.splitlines() if "run_on_pod.sh wipe" in line)
    assert "StrictHostKeyChecking=yes" in wipe
    assert f"UserKnownHostsFile={tmp_path / 'known' / 'pod.example_2222'}" in wipe
    assert "-p 2222" in wipe
    assert "root@pod.example" in wipe


def test_the_token_is_never_written_in_a_script() -> None:
    for name in SCRIPT_NAMES:
        text = (SCRIPTS / name).read_text(encoding="utf-8")
        assert "hf_" not in text
        assert 'echo "${HF_TOKEN' not in text
        assert "printf '%s' \"${HF_TOKEN" not in text
    assert os.access(SCRIPTS / "run_on_pod.sh", os.X_OK)
