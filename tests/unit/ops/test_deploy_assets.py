"""VPS deploy asset invariants: wrapper profiles, safe units, timer placement."""

from __future__ import annotations

import ast
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SYSTEMD = REPO / "deploy" / "systemd"
WRAPPER = REPO / "deploy" / "kse-run"
INSTALLER = REPO / "deploy" / "install_systemd.sh"
HEAVY_IO_SCRIPT = REPO / "deploy" / "kse-heavy-io"
HEAVY_IO = "%h/.local/lib/kse/kse-heavy-io "
BACKUP_DRIVE_FLOCK = "/usr/bin/flock -E 75 -w 7200 %t/quant-gdrive.lock "
FIXTURE = Path(__file__).parent / "fixtures" / "legacy_docker_argv.json"
PINNED_LIB_SHA256 = "d3a0228685c6110b04cb6bb7f0dd20aafff24c2e1cf1adf2de7c7fb84660b191"
IMAGE = "ghcr.io/kthyeong/k-stock-engine:latest"
DRIVE_SLOTS = {(9, 15), (21, 0), (21, 30), (22, 15), (23, 30)}
STORE_UNITS = {"kse-morning.service", "kse-morning-late.service"}
SIBLING_WINDOWS = [((8, 50), (9, 40)), ((15, 10), (15, 43))]
UNIT_JOBS = {
    "kse-alert@.service": "alert",
    "kse-alert-drain.service": "alert-drain",
    "kse-auction-open.service": "auction-open",
    "kse-backup.service": "backup",
    "kse-backup-gc.service": "backup-gc",
    "kse-collect-close.service": "collect-close",
    "kse-collect-dbsec.service": "collect-dbsec",
    "kse-collect-eve.service": "collect-eve",
    "kse-daily-audit.service": "daily-audit",
    "kse-morning.service": "morning",
    "kse-morning-late.service": "morning-late",
    "kse-prebuild.service": "prebuild",
    "kse-preseal.service": "preseal",
    "kse-weekly-report.service": "weekly-report",
}


def _services() -> list[Path]:
    return sorted(path for path in SYSTEMD.glob("kse-*.service") if "@" not in path.name)


def _exec_start(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith("ExecStart=")]
    assert len(lines) == 1
    return lines[0]


def _print_argv(job: str, extra: tuple[str, ...] = (), home: str = "/tmp/fakehome") -> list[str]:  # noqa: S108
    env = {"PATH": "/usr/bin:/bin", "HOME": home}
    result = subprocess.run(  # noqa: S603,S607
        ["bash", str(WRAPPER), "--print", job, *extra],  # noqa: S603,S607
        capture_output=True, text=False, env=env, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.endswith(b"\0")
    return result.stdout.decode().split("\0")[:-1]


def _unit_effective(unit: str, home: str = "/tmp/fakehome") -> list[str]:  # noqa: S108
    start = _exec_start((SYSTEMD / unit).read_text(encoding="utf-8")).removeprefix("ExecStart=")
    if unit == "kse-alert@.service":
        shell = shlex.split(start)
        assert shell[:2] == ["/bin/sh", "-c"]
        start = shell[2].split(" | ", 1)[1]
    elif unit == "kse-backup.service":
        prefix = HEAVY_IO + BACKUP_DRIVE_FLOCK
        assert start.startswith(prefix)
        start = start.removeprefix(prefix)
    elif unit == "kse-backup-gc.service":
        assert start.startswith(HEAVY_IO)
        start = start.removeprefix(HEAVY_IO)
    tokens = shlex.split(start)
    assert tokens[0] == "%h/.local/lib/kse/kse-run"
    assert tokens[1] == UNIT_JOBS[unit]
    return _print_argv(tokens[1], tuple(tokens[2:]), home=home)


def _take_value(flag: str, tokens: list[str], pos: int) -> tuple[str, int]:
    if "=" in flag:
        return flag.split("=", 1)[1], 1
    return tokens[pos + 1], 2


def _normalize(tokens: list[str]) -> dict:
    toks = list(tokens)
    for pos, token in enumerate(toks):
        if token == "docker" or token.endswith("/docker"):
            toks = toks[pos + 1 :]
            break
    if toks and toks[0] == "run":
        toks = toks[1:]
    scalars: dict[str, str] = {}
    rm = False
    stdin = False
    log_opts: list[str] = []
    env_files: list[str] = []
    envs: list[str] = []
    vols: list[str] = []
    image = ""
    tail: list[str] = []
    pos = 0
    while pos < len(toks):
        token = toks[pos]
        if token == "--rm":
            rm = True
            pos += 1
        elif token == "-i":
            stdin = True
            pos += 1
        elif token in ("--name", "--user"):
            value, step = _take_value(token, toks, pos)
            scalars[token[2:]] = value
            pos += step
        elif token.startswith("--memory-swap") or token.startswith("--memory") or token.startswith("--cpus"):
            name = token[2:].split("=", 1)[0]
            value, step = _take_value(token, toks, pos)
            scalars[name] = value
            pos += step
        elif token == "--log-opt":
            log_opts.append(toks[pos + 1])
            pos += 2
        elif token == "--env-file":
            env_files.append(toks[pos + 1])
            pos += 2
        elif token == "-e":
            envs.append(toks[pos + 1])
            pos += 2
        elif token in ("-v", "--volume"):
            vols.append(toks[pos + 1])
            pos += 2
        elif token.startswith("-"):
            raise AssertionError(f"unknown flag {token}")
        else:
            image = token
            tail = toks[pos + 1 :]
            break
    return {
        "scalars": scalars, "rm": rm, "stdin": stdin,
        "log_opts": sorted(log_opts), "env_files": env_files,
        "envs": sorted(envs), "vols": sorted(vols),
        "image": image, "tail": tail,
    }


def _legacy_normalized(unit: str, home: str, uidgid: str) -> dict:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))[unit]
    rendered = raw
    start = rendered.find("/usr/bin/docker")
    assert start >= 0, unit
    fragment = rendered[start:].strip()
    if fragment.endswith("%i"):
        fragment = fragment[: -len("%i")].strip()
    if fragment.endswith("'"):
        fragment = fragment[:-1]
    tokens = [token.replace("%h", home).replace("%U:%G", uidgid) for token in shlex.split(fragment)]
    return _normalize(tokens)


def _truncate_at_alert(tail: list[str]) -> list[str]:
    assert "alert" in tail
    return tail[: tail.index("alert") + 1]


def test_effective_command_equivalent_to_legacy() -> None:
    with tempfile.TemporaryDirectory(prefix="kse home ") as home:
        uidgid = subprocess.run(["id", "-u"], capture_output=True, text=True, check=True).stdout.strip()  # noqa: S603,S607
        uidgid += ":" + subprocess.run(["id", "-g"], capture_output=True, text=True, check=True).stdout.strip()  # noqa: S603,S607
        assert len(json.loads(FIXTURE.read_text(encoding="utf-8"))) == 8
        assert set(UNIT_JOBS) - set(json.loads(FIXTURE.read_text(encoding="utf-8"))) == {
        "kse-morning-late.service", "kse-alert-drain.service", "kse-preseal.service", "kse-backup-gc.service",
        "kse-prebuild.service", "kse-collect-close.service",
    }
        for unit in UNIT_JOBS:
            if unit not in json.loads(FIXTURE.read_text(encoding="utf-8")):
                continue
            effective = _normalize(_unit_effective(unit, home=home))
            effective["vols"] = [v for v in effective["vols"] if "/quant-strategy-store:" not in v]
            effective["envs"] = [e for e in effective["envs"] if not e.startswith("KSE_STRATEGY_STORE=")]
            effective["vols"] = [v for v in effective["vols"] if "/credential-registry.toml:" not in v]
            effective["envs"] = [e for e in effective["envs"] if not e.startswith("KSE_CREDENTIAL_REGISTRY=")]
            legacy = _legacy_normalized(unit, home, uidgid)
            assert effective["scalars"] == legacy["scalars"], unit
            assert effective["rm"] == legacy["rm"], unit
            assert effective["stdin"] == legacy["stdin"], unit
            assert effective["log_opts"] == legacy["log_opts"], unit
            assert effective["env_files"] == legacy["env_files"], unit
            assert effective["envs"] == legacy["envs"], unit
            assert effective["vols"] == legacy["vols"], unit
            assert effective["image"] == legacy["image"] == IMAGE, unit
            tail_eff, tail_leg = effective["tail"], legacy["tail"]
            if UNIT_JOBS[unit] == "alert":
                tail_eff, tail_leg = _truncate_at_alert(tail_eff), _truncate_at_alert(tail_leg)
            assert tail_eff == tail_leg, unit


def test_alert_passthrough_args_appended() -> None:
    tokens = _print_argv("alert", ("--unit", "u.service", "--result", "exit-code", "--exit-status", "1"))
    norm = _normalize(tokens)
    assert norm["stdin"] is True
    tail = norm["tail"]
    assert tail[-6:] == ["--unit", "u.service", "--result", "exit-code", "--exit-status", "1"]
    assert tail[tail.index("alert") + 1:] == ["--unit", "u.service", "--result", "exit-code", "--exit-status", "1"]


def test_alert_preserves_empty_and_shell_metacharacter_args() -> None:
    extra = ("--unit", "unit with spaces.service", "", "$(false)", "*", "line1\nline2")
    tokens = _print_argv("alert", extra)
    assert tokens[tokens.index("alert") + 1:] == list(extra)


def test_wrapper_exec_preserves_argv_stdin_pid_and_exit_status(tmp_path: Path) -> None:
    docker = tmp_path / "docker"
    docker.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "print(json.dumps({'pid': os.getpid(), 'argv': sys.argv[1:], 'stdin': sys.stdin.read()}))\n"
        "sys.exit(23)\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    home = str(tmp_path / "home with spaces")
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "HOME": home}
    for job in UNIT_JOBS.values():
        extra = ("--unit", "u service", "", "$(false)") if job == "alert" else ()
        payload = "journal line\n" if job == "alert" else ""
        process = subprocess.Popen(  # noqa: S603
            [str(WRAPPER), job, *extra], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, env=env,
        )
        stdout, stderr = process.communicate(payload, timeout=10)
        assert process.returncode == 23, stderr
        actual = json.loads(stdout)
        assert actual["pid"] == process.pid
        assert actual["argv"] == _print_argv(job, extra, home)[1:]
        assert actual["stdin"] == payload


def test_non_alert_jobs_reject_extra_args() -> None:
    env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp/fakehome"}  # noqa: S108
    for job in ("morning", "morning-late"):
        result = subprocess.run(["bash", str(WRAPPER), "--print", job, "extra"],  # noqa: S603,S607
                                capture_output=True, env=env, check=False)
        assert result.returncode == 64
        assert result.stdout == b""
        assert b"status=USAGE" in result.stderr


def test_usage_errors_fail_before_external_commands(tmp_path: Path) -> None:
    env = {"PATH": str(tmp_path), "HOME": str(tmp_path)}
    invalid = [(), ("--print",), ("nope",), ("--print", "nope"), ("bad\njob",)]
    invalid.extend((job, "extra") for job in UNIT_JOBS.values() if job != "alert")
    for args in invalid:
        result = subprocess.run(  # noqa: S603
            ["/bin/bash", str(WRAPPER), *args], capture_output=True, text=True, env=env, check=False,
        )
        assert result.returncode == 64
        assert result.stdout == ""
        lines = result.stderr.splitlines()
        assert len(lines) == 1
        assert lines[0].startswith("[SYS] kse-run status=USAGE job=")


def test_unknown_job_rejected() -> None:
    env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp/fakehome"}  # noqa: S108
    for argv in (["bash", str(WRAPPER), "--print", "nope"], ["bash", str(WRAPPER)]):  # noqa: S603,S607
        result = subprocess.run(argv, capture_output=True, env=env, check=False)  # noqa: S603,S607
        assert result.returncode == 64, argv
        assert b"status=USAGE" in result.stderr


def test_swap_equals_memory_for_every_job() -> None:
    for unit in UNIT_JOBS:
        norm = _normalize(_unit_effective(unit))
        assert norm["scalars"]["memory"]
        assert norm["scalars"]["memory"] == norm["scalars"]["memory-swap"], unit


def test_units_carry_no_docker_flags() -> None:
    units = sorted(SYSTEMD.glob("kse-*.service"))
    assert len(units) == 14
    for path in units:
        text = path.read_text(encoding="utf-8")
        assert "docker run" not in text, path.name
        assert "--memory" not in text, path.name
        assert "--env-file" not in text, path.name
        assert "ghcr.io/" not in text, path.name
        assert " -v " not in text, path.name
        assert "%h/.local/lib/kse/kse-run" in _exec_start(text), path.name


def test_stop_post_matches_profile_name() -> None:
    for unit in UNIT_JOBS:
        text = (SYSTEMD / unit).read_text(encoding="utf-8")
        stop = [
            line.strip() for line in text.splitlines()
            if line.strip().startswith("ExecStopPost=") and "docker rm -f" in line
        ]
        assert len(stop) == 1, unit
        name = stop[0].split("docker rm -f", 1)[1].strip()
        assert name == _normalize(_unit_effective(unit))["scalars"]["name"], unit


def test_mount_allowlist_on_effective_argv() -> None:
    with tempfile.TemporaryDirectory() as home:
        for unit in UNIT_JOBS:
            norm = _normalize(_unit_effective(unit, home=home))
            for mount in norm["vols"]:
                if "/quant-strategy-store:" in mount:
                    assert unit in STORE_UNITS, unit
                    assert mount == home + "/quant-strategy-store:/run/strategy-store:ro", unit
                    continue
                if "/credential-registry.toml:" in mount:
                    assert unit == "kse-daily-audit.service", unit
                    assert mount == home + "/quant-secrets/credential-registry.toml:/run/credential-registry.toml:ro", unit
                    continue
                if mount.endswith(":/run/quant-gdrive.lock"):
                    assert unit == "kse-backup-gc.service", unit
                    assert mount.startswith("/run/user/"), unit
                    assert mount.count(":") == 1, unit
                    continue
                assert mount.startswith(home + "/k-stock-engine/data:") or mount.startswith(home + "/k-stock-engine/logs:") \
                    or mount.startswith(home + "/.cache/kis:") or mount.startswith(home + "/.cache/dbsec:") \
                    or mount.startswith(home + "/.config/rclone:"), f"{unit}: {mount}"
                if "/.cache/dbsec:" in mount:
                    assert unit == "kse-collect-dbsec.service", unit
                    assert mount.endswith(":ro"), unit
                if "/.config/rclone:" in mount:
                    assert unit in ("kse-backup.service", "kse-backup-gc.service"), unit
                    assert mount.endswith(":ro"), unit


def test_audit_unit_mounts_registry_readonly_only_when_present() -> None:
    registry = "/quant-secrets/credential-registry.toml:/run/credential-registry.toml:ro"
    with tempfile.TemporaryDirectory() as home:
        absent = _normalize(_unit_effective("kse-daily-audit.service", home=home))
        assert "KSE_CREDENTIAL_REGISTRY=/run/credential-registry.toml" in absent["envs"]
        assert not any("/credential-registry.toml" in mount for mount in absent["vols"])

        (Path(home) / "quant-secrets").mkdir()
        (Path(home) / "quant-secrets" / "credential-registry.toml").write_text('schema = "x"\n', encoding="utf-8")
        for unit in UNIT_JOBS:
            norm = _normalize(_unit_effective(unit, home=home))
            mounts = [mount for mount in norm["vols"] if "/credential-registry.toml" in mount]
            if unit == "kse-daily-audit.service":
                assert "KSE_CREDENTIAL_REGISTRY=/run/credential-registry.toml" in norm["envs"], unit
                assert mounts == [home + registry], unit
            else:
                assert mounts == [], unit


def test_alert_credentials_reach_only_audit_and_alert_units() -> None:
    holders = sorted(unit for unit in UNIT_JOBS
                     if any("quant-secrets/kse-alert.env" in env for env in _normalize(_unit_effective(unit))["env_files"]))
    assert holders == ["kse-alert-drain.service", "kse-alert@.service", "kse-daily-audit.service"]
    installer = INSTALLER.read_text(encoding="utf-8")
    assert 'touch "${HOME}/quant-secrets/kse-alert.env"' in installer
    assert 'chmod 600 "${HOME}/quant-secrets/kse-alert.env"' in installer


def test_resource_overrides_preserved() -> None:
    eve = _normalize(_unit_effective("kse-collect-eve.service"))
    assert eve["scalars"]["memory"] == "3g"
    assert "KSE_KIND_TRANSPORT=relay" in eve["envs"]
    dbsec = _normalize(_unit_effective("kse-collect-dbsec.service"))
    assert dbsec["scalars"]["memory"] == "1g"
    assert dbsec["scalars"]["cpus"] == "0.5"
    morning = _normalize(_unit_effective("kse-morning.service"))
    assert morning["scalars"]["memory"] == "4g"
    assert not any(env.startswith("KSE_KIND_TRANSPORT=") for env in morning["envs"])


def test_backup_keeps_drive_flock() -> None:
    start = _exec_start((SYSTEMD / "kse-backup.service").read_text(encoding="utf-8"))
    # Heavy-I/O lock strictly before the Drive lock (contract C2a), both deferring with 75 on timeout.
    assert start.startswith("ExecStart=" + HEAVY_IO + BACKUP_DRIVE_FLOCK)
    assert _normalize(_unit_effective("kse-backup.service"))["tail"][-2:] == ["backup", "--no-lock"]


def test_wrapper_is_valid_bash() -> None:
    result = subprocess.run(["bash", "-n", str(WRAPPER)], capture_output=True, check=False)  # noqa: S603,S607
    assert result.returncode == 0, result.stderr
    assert os.stat(WRAPPER).st_mode & stat.S_IXUSR
    git_result = subprocess.run(["git", "ls-files", "-s", "--", "deploy/kse-run"],  # noqa: S603,S607
                                capture_output=True, text=True, cwd=str(REPO), check=False)
    if git_result.stdout.strip():
        assert "100755" in git_result.stdout


def test_installer_enables_timers_by_glob() -> None:
    text = INSTALLER.read_text(encoding="utf-8")
    literals = [name for name in re.findall(r"kse-[a-z-]+\.timer", text) if not name.startswith("kse-*")]
    assert literals == []
    assert "kse-*.timer" in text
    assert '"${SRC_DIR}"/kse-*.timer' in text
    assert "mv -f" in text
    assert "kse-run" in text
    assert text.index("mv -f") < text.index("kse-*.service")


def test_installer_atomically_installs_wrapper_and_discovers_timers(tmp_path: Path) -> None:
    source = tmp_path / "staging"
    shutil.copytree(SYSTEMD.parent, source)
    (source / "systemd" / "kse-future.timer").write_text("[Timer]\n", encoding="utf-8")
    home = tmp_path / "home with spaces"
    (home / "quant-secrets").mkdir(parents=True)
    target_dir = home / ".local" / "lib" / "kse"
    target_dir.mkdir(parents=True)
    target = target_dir / "kse-run"
    target.write_text("old wrapper", encoding="utf-8")
    stale_awaiter = target_dir / "kse-await-decision"
    stale_awaiter.write_text("stale host gate", encoding="utf-8")
    dropins = home / ".config/systemd/user/kse-backup.service.d"
    dropins.mkdir(parents=True)
    (dropins / "90-lake-backup-memory.conf").write_text("[Service]\nExecStart=\n", encoding="utf-8")
    other_dropins = home / ".config/systemd/user/kse-morning.service.d"
    other_dropins.mkdir(parents=True)
    (other_dropins / "10-operator.conf").write_text("[Service]\n", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    events = tmp_path / "events.jsonl"
    for name in ("systemctl", "loginctl"):
        command = bin_dir / name
        command.write_text(
            f"#!{sys.executable}\n"
            "import json, os, pathlib, sys\n"
            "home = pathlib.Path(os.environ['HOME'])\n"
            "assert (home / '.local/lib/kse/kse-run').stat().st_mode & 0o111\n"
            "assert len(list((home / '.config/systemd/user').glob('kse-*.service'))) == 14\n"
            "with open(os.environ['EVENT_LOG'], 'a') as log:\n"
            "    log.write(json.dumps([pathlib.Path(sys.argv[0]).name, *sys.argv[1:]]) + '\\n')\n",
            encoding="utf-8",
        )
        command.chmod(0o755)
    env = {"HOME": str(home), "USER": "tester", "PATH": f"{bin_dir}:/usr/bin:/bin", "EVENT_LOG": str(events)}
    with target.open(encoding="utf-8") as old:
        result = subprocess.run(  # noqa: S603
            ["/bin/bash", str(source / "install_systemd.sh")], capture_output=True, text=True, env=env, check=False,
        )
        assert result.returncode == 0, result.stderr
        assert old.read() == "old wrapper"
        assert os.fstat(old.fileno()).st_ino != target.stat().st_ino
    assert target.read_bytes() == WRAPPER.read_bytes()
    assert stat.S_IMODE(target.stat().st_mode) == 0o755
    for helper in (HEAVY_IO_SCRIPT,):
        installed = target_dir / helper.name
        assert installed.read_bytes() == helper.read_bytes()
        assert stat.S_IMODE(installed.stat().st_mode) == 0o755
    assert not stale_awaiter.exists()
    assert stat.S_IMODE(target_dir.stat().st_mode) == 0o700
    assert (home / ".cache/kis/.host-admission").is_file()
    assert stat.S_IMODE((home / "quant-secrets/kse-alert.env").stat().st_mode) == 0o600
    assert not dropins.exists()
    assert (other_dropins / "10-operator.conf").is_file()
    expected_timers = sorted(path.name for path in (source / "systemd").glob("kse-*.timer"))
    assert [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()] == [
        ["systemctl", "--user", "daemon-reload"],
        ["systemctl", "--user", "enable", "--now", *expected_timers],
        ["loginctl", "enable-linger", "tester"],
    ]


def test_morning_timeout_is_within_late_seal_window() -> None:
    text = (SYSTEMD / "kse-morning.service").read_text(encoding="utf-8")
    assert "TimeoutStartSec=30min" in text
    norm = _normalize(_unit_effective("kse-morning.service"))
    assert norm["scalars"]["memory"] == "4g"
    assert norm["scalars"]["memory-swap"] == "4g"


def test_morning_late_profile_mirrors_morning_without_scheduling() -> None:
    morning = _normalize(_unit_effective("kse-morning.service"))
    late = _normalize(_unit_effective("kse-morning-late.service"))
    assert late["scalars"]["name"] == "kse-morning-late"
    assert late["tail"][-1] == "morning-late"
    late["scalars"]["name"] = morning["scalars"]["name"]
    late["tail"][-1] = morning["tail"][-1]
    assert late == morning
    text = (SYSTEMD / "kse-morning-late.service").read_text()
    assert "[Install]" not in text
    assert "ExecStartPre=" not in text
    assert "TimeoutStartSec=30min" in text
    assert not (SYSTEMD / "kse-morning-late.timer").exists()


def test_morning_failure_starts_late_seal_automatically() -> None:
    text = (SYSTEMD / "kse-morning.service").read_text(encoding="utf-8")
    on_failure = [line.split("=", 1)[1].split() for line in text.splitlines() if line.startswith("OnFailure=")]
    assert on_failure == [["kse-alert@%n.service", "kse-morning-late.service"]]
    late = (SYSTEMD / "kse-morning-late.service").read_text(encoding="utf-8")
    assert [line for line in late.splitlines() if line.startswith("OnFailure=")] == ["OnFailure=kse-alert@%n.service"]


def test_every_service_treats_deferred_exit_as_success() -> None:
    for path in sorted(SYSTEMD.glob("kse-*.service")):
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines.count("SuccessExitStatus=75") == 1, path.name


def test_morning_deferral_pages_once_without_late_seal() -> None:
    text = (SYSTEMD / "kse-morning.service").read_text(encoding="utf-8")
    hooks = [line for line in text.splitlines() if line.startswith("ExecStopPost=") and "docker" not in line]
    assert hooks == [
        "ExecStopPost=-/bin/sh -c '[ \"$$EXIT_STATUS\" = 75 ] || exit 0; "
        "exec systemctl --user start --no-block kse-alert@%n.service'"
    ]
    late = (SYSTEMD / "kse-morning-late.service").read_text(encoding="utf-8")
    assert "ExecStopPost=-/bin/sh" not in late


def test_auction_open_has_no_exec_condition() -> None:
    text = (SYSTEMD / "kse-auction-open.service").read_text(encoding="utf-8")
    assert not [line for line in text.splitlines() if line.startswith("ExecCondition=")]
    assert [line for line in text.splitlines() if line.startswith("ExecStart=")] == [
        "ExecStart=%h/.local/lib/kse/kse-run auction-open"
    ]
    tail = _normalize(_unit_effective("kse-auction-open.service"))["tail"]
    assert "/app/data/state/kr_swing_2019_v1/decisions" in tail


def test_heavy_io_wraps_only_backup_units_with_room_for_the_wait() -> None:
    wrapped = sorted(path.name for path in _services() if HEAVY_IO.strip() in _exec_start(path.read_text("utf-8")))
    assert wrapped == ["kse-backup-gc.service", "kse-backup.service"]
    assert "TimeoutStartSec=4h" in (SYSTEMD / "kse-backup.service").read_text(encoding="utf-8").splitlines()
    assert "TimeoutStartSec=3h30min" in (SYSTEMD / "kse-backup-gc.service").read_text(encoding="utf-8").splitlines()
    text = HEAVY_IO_SCRIPT.read_text(encoding="utf-8")
    assert 'LOCK="/run/user/$(id -u)/vps-heavy-io.lock"' in text
    assert 'WAIT_S="${VPS_HEAVY_IO_WAIT_S:-3600}"' in text


def _heavy_io(lock: Path, *argv: str, wait_s: str = "0") -> subprocess.CompletedProcess[str]:
    env = {"PATH": "/usr/bin:/bin", "KSE_HEAVY_IO_LOCK": str(lock), "VPS_HEAVY_IO_WAIT_S": wait_s}
    return subprocess.run(  # noqa: S603
        ["/bin/bash", str(HEAVY_IO_SCRIPT), *argv], capture_output=True, text=True, env=env, check=False,
    )


def test_heavy_io_runs_command_holding_the_lock(tmp_path: Path) -> None:
    lock = tmp_path / "heavy.lock"
    probe = "flock -n \"$0\" true && echo free || echo held"
    result = _heavy_io(lock, "/bin/sh", "-c", f"{probe}; exit 7", str(lock))
    assert result.returncode == 7
    assert result.stdout.strip() == "held"
    assert "status=ACQUIRED" in result.stderr


def test_heavy_io_busy_defers_with_75(tmp_path: Path) -> None:
    lock = tmp_path / "heavy.lock"
    with lock.open("a") as handle:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_EX)
        result = _heavy_io(lock, "/bin/true")
    assert result.returncode == 75
    assert "status=heavy_io_busy" in result.stderr
    assert _heavy_io(lock).returncode == 64


def test_deploy_gates_on_shared_windows_and_publishes_own() -> None:
    text = (REPO / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
    own = text.index("python -m src.ops.deploy_window --wait")
    gate = text.index(
        "if [ -x ~/.local/lib/vps-host/vps_window_gate.py ] || [ -f ~/.local/lib/vps-host/vps_window_gate.py ]; "
        "then python3 ~/.local/lib/vps-host/vps_window_gate.py --exclude-project k-stock-engine --wait "
        "--max-wait-s 5400; fi"
    )
    assert own < gate < text.index("vps_stage promote")
    recheck = text.index("python -m src.ops.deploy_window --wait", gate)
    assert gate < recheck < text.index("vps_stage promote")
    install = text.index("staging-$COMMIT_SHA/install_systemd.sh")
    publish = text.index("python -m src.ops.deploy_window --print-windows > ~/.config/vps-windows/.k-stock-engine.json.tmp")
    move = text.index("mv -f ~/.config/vps-windows/.k-stock-engine.json.tmp ~/.config/vps-windows/k-stock-engine.json")
    assert install < publish < move


def test_alert_drain_runs_only_with_queued_mail() -> None:
    text = (SYSTEMD / "kse-alert-drain.service").read_text(encoding="utf-8")
    conditions = [line for line in text.splitlines() if line.startswith("ExecCondition=")]
    assert conditions == [
        "ExecCondition=/bin/sh -c 'for f in %h/k-stock-engine/data/ops/alerts/outbox/*.json; "
        "do [ -e \"$$f\" ] && exit 0; done; exit 1'"
    ]
    norm = _normalize(_unit_effective("kse-alert-drain.service"))
    assert norm["scalars"]["name"] == "kse-alert-drain"
    assert norm["scalars"]["memory"] == "256m"
    assert norm["stdin"] is False
    assert not any("kis-data.env" in env for env in norm["env_files"])
    assert norm["tail"][4:] == ["src.ops.jobs", "alert-drain"]
    timer = (SYSTEMD / "kse-alert-drain.timer").read_text(encoding="utf-8")
    assert "OnCalendar=*-*-* *:00/15:00 Asia/Seoul" in timer
    assert "Unit=kse-alert-drain.service" in timer


def test_units_are_safe_by_construction() -> None:
    services = _services()
    assert len(services) == 13
    with tempfile.TemporaryDirectory() as home:
        prefixes = (home + "/k-stock-engine/data:", home + "/k-stock-engine/logs:",
                    home + "/.cache/kis:", home + "/.cache/dbsec:", home + "/.config/rclone:")
        for path in services:
            text = path.read_text(encoding="utf-8")
            assert "TimeoutStartSec=" in text
            assert "OnFailure=kse-alert@%n.service" in text
            assert "Type=oneshot" in text
            assert "--privileged" not in text
            assert "Environment=TZ=Asia/Seoul" in text
            norm = _normalize(_unit_effective(path.name, home=home))
            assert norm["image"] == IMAGE
            assert norm["tail"][:4] == ["uv", "run", "python", "-m"]
            assert norm["scalars"]["memory"] == norm["scalars"]["memory-swap"]
            assert "HOME=/tmp" in norm["envs"]
            assert "UV_CACHE_DIR=/tmp/uv-cache" in norm["envs"]
            assert norm["vols"]
            for mount in norm["vols"]:
                if "/quant-strategy-store:" in mount:
                    assert path.name in STORE_UNITS, f"{path.name}: {mount}"
                    assert mount.endswith(":ro"), f"{path.name}: {mount}"
                    continue
                if mount.endswith(":/run/quant-gdrive.lock"):
                    assert path.name == "kse-backup-gc.service", f"{path.name}: {mount}"
                    continue
                assert mount.startswith(prefixes), f"{path.name}: {mount}"
                if mount.startswith(home + "/.config/rclone:"):
                    assert path.name in ("kse-backup.service", "kse-backup-gc.service")
                    assert ":ro" in mount
            if path.name == "kse-backup.service":
                assert _exec_start(text).startswith("ExecStart=" + HEAVY_IO + BACKUP_DRIVE_FLOCK)
                assert norm["tail"][-2:] == ["backup", "--no-lock"]
            assert f"ExecStopPost=-/usr/bin/docker rm -f {norm['scalars']['name']}" in text


def test_alert_template_falls_back_to_shared() -> None:
    path = SYSTEMD / "kse-alert@.service"
    text = path.read_text(encoding="utf-8")
    assert "OnFailure=kca-alert@%n.service" in text
    assert "%i" in text
    assert "Type=oneshot" in text
    assert "TimeoutStartSec=5min" in text
    assert "Environment=TZ=Asia/Seoul" in text
    assert "WorkingDirectory=%h/k-stock-engine" in text
    start = _exec_start(text)
    assert start.startswith("ExecStart=/bin/sh -c ")
    assert 'journalctl --user -u "$$0" -n 40 -o cat --no-pager' in start
    assert "%h/.local/lib/kse/kse-run alert" in start
    assert '--unit "$$0"' in start
    assert '--result "$$(systemctl --user show -p Result --value "$$0")"' in start
    assert '--exit-status "$$(systemctl --user show -p ExecMainStatus --value "$$0")"' in start
    assert start.rstrip().endswith("%i")
    norm = _normalize(_unit_effective("kse-alert@.service"))
    assert norm["stdin"] is True
    assert norm["scalars"]["name"] == "kse-alert-notify"
    assert norm["scalars"]["memory"] == "256m"
    assert norm["scalars"]["memory"] == norm["scalars"]["memory-swap"]
    assert any("k-stock-engine.env" in env for env in norm["env_files"])
    assert any("kse-alert.env" in env for env in norm["env_files"])
    assert not any("kis-data.env" in env for env in norm["env_files"])
    assert norm["tail"][4:6] == ["src.ops.jobs", "alert"]
    assert "k-closing-alpha" not in text
    assert "kca-" not in start.replace("kca-alert@%n.service", "")
    assert "ExecStopPost=-/usr/bin/docker rm -f kse-alert-notify" in text


def _calendars(path: Path) -> list[tuple[int, int]]:
    marks: list[tuple[int, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("OnCalendar="):
            continue
        spec = line[len("OnCalendar="):]
        clock = spec.split()[-2]
        hour, minute, *_ = clock.split(":")
        if not hour.isdigit():
            continue
        marks.append((int(hour), int(minute)))
    return marks


def _in_window(mark: tuple[int, int], window: tuple[tuple[int, int], tuple[int, int]]) -> bool:
    return window[0] <= mark < window[1]


def test_timers_avoid_sibling_windows() -> None:
    timers = sorted(SYSTEMD.glob("kse-*.timer"))
    assert len(timers) == 12
    for path in timers:
        if path.name == "kse-alert-drain.timer":
            # Wildcard-hour drain is exempt: its ExecCondition starts no container while the outbox is empty.
            assert _calendars(path) == []
            continue
        for mark in _calendars(path):
            assert mark not in DRIVE_SLOTS, f"{path.name}: {mark}"
            if path.name == "kse-auction-open.timer":
                continue
            for window in SIBLING_WINDOWS:
                assert not _in_window(mark, window), f"{path.name}: {mark}"
    assert (SYSTEMD / "kse-backup.timer").read_text(encoding="utf-8").count("Persistent=true") == 1


def test_backup_gc_unit_has_no_flock_and_mounts_host_lock() -> None:
    text = (SYSTEMD / "kse-backup-gc.service").read_text(encoding="utf-8")
    assert "flock" not in _exec_start(text)
    mounts = _normalize(_unit_effective("kse-backup-gc.service"))["vols"]
    lock_mounts = [mount for mount in mounts if mount.split(":")[-1] == "/run/quant-gdrive.lock"]
    assert len(lock_mounts) == 1
    # A missing host lock file would be created as a directory by the bind mount, so it is touched first.
    assert "ExecStartPre=/usr/bin/touch %t/quant-gdrive.lock" in text.splitlines()


def test_prebuild_timer_finishes_before_preseal() -> None:
    marks = _calendars(SYSTEMD / "kse-prebuild.timer")
    assert marks == [(5, 40)]
    timeout = re.search(r"^TimeoutStartSec=(\d+)min$",
                        (SYSTEMD / "kse-prebuild.service").read_text(encoding="utf-8"), re.MULTILINE)
    assert timeout is not None
    start = marks[0][0] * 60 + marks[0][1]
    end = start + int(timeout.group(1))
    assert end <= 7 * 60 + 30
    for hour, minute in DRIVE_SLOTS:
        assert not start <= hour * 60 + minute < end
    for (lo_h, lo_m), (hi_h, hi_m) in SIBLING_WINDOWS:
        assert end <= lo_h * 60 + lo_m or start >= hi_h * 60 + hi_m


def test_backup_gc_timer_sunday_1300() -> None:
    text = (SYSTEMD / "kse-backup-gc.timer").read_text(encoding="utf-8")
    assert [line for line in text.splitlines() if line.startswith("OnCalendar=")] == [
        "OnCalendar=Sun *-*-* 13:00:00 Asia/Seoul",
    ]
    assert "Persistent=true" in text
    mark = (13, 0)
    assert _calendars(SYSTEMD / "kse-backup-gc.timer") == [mark]
    assert mark not in DRIVE_SLOTS
    assert not any(_in_window(mark, window) for window in SIBLING_WINDOWS)


def test_vendored_deploy_library_is_pinned() -> None:
    target = REPO / "deploy" / "vps-deploy-lib.sh"
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    assert digest == PINNED_LIB_SHA256
    assert "VPS_DEPLOY_CONTRACT_VERSION=1" in target.read_text(encoding="utf-8")


def test_no_order_path_in_ops_jobs() -> None:
    for path in (REPO / "src" / "ops").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "kis_broker" not in text, str(path)
        assert "place_order" not in text, str(path)
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all("kis_broker" not in alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "kis_broker" not in node.module


def test_timer_calendars_parse_with_systemd() -> None:
    specs = [line.split("=", 1)[1]
             for path in SYSTEMD.glob("kse-*.timer")
             for line in path.read_text().splitlines() if line.startswith("OnCalendar=")]
    result = subprocess.run(["systemd-analyze", "calendar", *specs], capture_output=True, text=True, check=False)  # noqa: S603,S607,S607
    assert result.returncode == 0, result.stderr


def test_collect_eve_unit_selects_relay_transport() -> None:
    norm = _normalize(_unit_effective("kse-collect-eve.service"))
    assert "KSE_KIND_TRANSPORT=relay" in norm["envs"]
    assert norm["scalars"]["memory"] == "3g"


def test_morning_unit_has_no_kind_transport() -> None:
    norm = _normalize(_unit_effective("kse-morning.service"))
    assert not any(env.startswith("KSE_KIND_TRANSPORT=") for env in norm["envs"])


def _relay_workflow() -> Path:
    return REPO / ".github" / "workflows" / "kind-relay.yml"


def _relay_text() -> str:
    return _relay_workflow().read_text(encoding="utf-8")


def test_kind_relay_workflow_schedule_and_permissions() -> None:
    text = _relay_text()
    assert "10 8 * * *" in text
    assert "5 9 * * *" in text
    assert "workflow_dispatch" in text
    assert "src.ops.kind_relay" in text
    match = re.search(r"^permissions:\n((?:[ \t]+.*\n)+)", text, re.MULTILINE)
    assert match is not None
    entries = re.findall(r"^\s+([A-Za-z0-9_-]+):\s*(\S+)", match.group(1), re.MULTILINE)
    assert dict(entries) == {"contents": "read"}
    assert "group: kind-relay" in text


def test_kind_relay_workflow_never_uploads_artifacts() -> None:
    text = _relay_text()
    assert "upload-artifact" not in text
    assert "actions/cache" not in text


def test_kind_relay_workflow_uses_only_existing_secret_names() -> None:
    text = _relay_text()
    names = set(re.findall(r"secrets\.([A-Za-z0-9_]+)", text))
    assert names
    assert names <= {"TS_OAUTH_CLIENT_ID", "TS_OAUTH_SECRET", "SSH_OPS_KEY", "HOST", "USERNAME"}
    assert "SSH_PRIVATE_KEY" not in names


def test_kind_relay_delivers_through_the_ops_gate_with_pinned_host_key() -> None:
    text = _relay_text()
    assert 'ssh $SSH_OPTS "$REMOTE_USER@$HOST" kse-kind-relay-put < "$RUNNER_TEMP/kind-bundle.json"' in text
    assert "scp " not in text
    assert "StrictHostKeyChecking=yes" in text
    assert "StrictHostKeyChecking=no" not in text


def test_kind_relay_delivery_path_matches_importer_inbox() -> None:
    from src.config.runtime import load_runtime_config
    from src.data.kind_relay_import import relay_inbox_path
    from src.data.research_scope import load_research_scope
    from src.data.workspace import build_workspace

    config = load_runtime_config(create_directories=False)
    scope = load_research_scope(config.default_scope)
    root = Path("/data")
    inbox = relay_inbox_path(build_workspace(data_root=root, scope=scope).state_root).parent
    # The VPS side writes this inbox through krx-alpha deploy/host/ci-ops-gate.sh (KIND_INBOX), atomically.
    assert inbox.relative_to(root).as_posix() == "state/kr_swing_2019_v1/kind_relay/inbox"


def test_dbsec_collection_waits_for_collect_eve_and_is_enabled() -> None:
    service = (SYSTEMD / "kse-collect-dbsec.service").read_text(encoding="utf-8")
    pres = [line.strip() for line in service.splitlines() if line.strip().startswith("ExecStartPre=")]
    assert len(pres) == 2
    assert "kse-collect-eve.service" in pres[1]
    installer = INSTALLER.read_text(encoding="utf-8")
    assert "kse-*.timer" in installer
    assert '.cache/dbsec"' in installer


def test_dbsec_unit_mounts_host_broker_dir() -> None:
    norm = _normalize(_unit_effective("kse-collect-dbsec.service"))
    assert any(mount.endswith(".cache/kis:/app/.cache/kis") for mount in norm["vols"])
    assert "KIS_TOKEN_CACHE_DIR=/app/.cache/kis" in norm["envs"]


def test_dbsec_legacy_mount_is_read_only() -> None:
    with tempfile.TemporaryDirectory() as home:
        holders: dict[str, list[str]] = {}
        for unit in ("kse-collect-dbsec.service", "kse-collect-eve.service", "kse-morning.service",
                     "kse-morning-late.service",
                     "kse-auction-open.service", "kse-backup.service", "kse-daily-audit.service",
                     "kse-weekly-report.service"):
            norm = _normalize(_unit_effective(unit, home=home))
            legacy = [mount for mount in norm["vols"] if "/.cache/dbsec:" in mount]
            if legacy:
                holders[unit] = [mount.replace(home, "%h") for mount in legacy]
        assert holders == {"kse-collect-dbsec.service": ["%h/.cache/dbsec:/app/.cache/dbsec:ro"]}
    assert "DBSEC_TOKEN_CACHE_DIR=/app/.cache/dbsec" in _normalize(_unit_effective("kse-collect-dbsec.service"))["envs"]


def test_dbsec_unit_checks_marker_first() -> None:
    text = (SYSTEMD / "kse-collect-dbsec.service").read_text(encoding="utf-8")
    pres = [line.strip() for line in text.splitlines() if line.strip().startswith("ExecStartPre=")]
    assert pres[0] == "ExecStartPre=/usr/bin/test -f %h/.cache/kis/.host-admission"
    assert "kse-collect-eve.service" in pres[1]


def test_dbsec_unit_resources_unchanged() -> None:
    norm = _normalize(_unit_effective("kse-collect-dbsec.service"))
    assert norm["scalars"]["memory"] == "1g"
    assert norm["scalars"]["memory-swap"] == "1g"
    assert norm["scalars"]["cpus"] == "0.5"
    assert [Path(env).name for env in norm["env_files"]] == ["k-stock-engine.env"]
    assert not any("kis-data.env" in env for env in norm["env_files"])
    assert not any(env.startswith("BROKER_ADMISSION_CLASS=") for env in norm["envs"])


def test_broker_dir_units_share_one_container_path() -> None:
    found = False
    for unit in ("kse-auction-open.service", "kse-backup.service", "kse-collect-dbsec.service",
                 "kse-collect-eve.service", "kse-daily-audit.service", "kse-morning.service",
                 "kse-morning-late.service", "kse-weekly-report.service"):
        norm = _normalize(_unit_effective(unit))
        kis_mounts = [mount for mount in norm["vols"] if "/.cache/kis:" in mount]
        if not kis_mounts:
            continue
        found = True
        assert len(kis_mounts) == 1
        assert kis_mounts[0].endswith(".cache/kis:/app/.cache/kis")
        assert "KIS_TOKEN_CACHE_DIR=/app/.cache/kis" in norm["envs"]
    assert found


def test_vps_never_writes_to_the_registry() -> None:
    import yaml

    workflow = yaml.safe_load((REPO / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8"))
    deploy = workflow["jobs"]["deploy"]
    steps = {step["name"]: step for step in deploy["steps"]}
    vps_script = steps["Pull latest image and converge host units on VPS over Tailscale"]["run"]
    promote = steps["Promote registry latest to the deployed revision"]["run"]

    assert "docker push" not in vps_script
    assert deploy["permissions"] == {"contents": "read", "packages": "write"}
    assert "imagetools create -t ghcr.io/kthyeong/k-stock-engine:latest" in promote
    assert 'if [ "$LATEST_MAIN_SHA" != "$COMMIT_SHA" ]' in promote


def test_deploy_removes_staging_trees_after_converge() -> None:
    text = (REPO / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
    install = text.index("staging-$COMMIT_SHA/install_systemd.sh")
    assert text.index("rm -rf ~/k-stock-engine/.deploy/staging-$COMMIT_SHA", install) > install
    assert "-name 'staging-*' -mmin +60 -exec rm -rf {} +" in text
    skip = text.index('echo "SKIP: superseded by')
    assert text.index("rm -rf ~/k-stock-engine/.deploy/staging-$COMMIT_SHA", skip) < text.index("exit 0", skip)


def test_installer_is_valid_bash() -> None:
    result = subprocess.run(["bash", "-n", str(INSTALLER)], capture_output=True, check=False)  # noqa: S603,S607
    assert result.returncode == 0, result.stderr


def test_installer_never_touches_docker_or_prunes() -> None:
    text = INSTALLER.read_text(encoding="utf-8")
    assert "docker" not in text
    assert "prune_images" not in text
    assert not (REPO / "deploy" / "prune_images.sh").exists()


def test_no_prune_artifacts_remain() -> None:
    marker = "prune_" + "images"
    this_file = Path(__file__).resolve()
    tracked = subprocess.run(  # noqa: S603
        ["git", "-C", str(REPO), "ls-files", "deploy", "tests"], capture_output=True, text=True, check=True,  # noqa: S607
    )
    for name in tracked.stdout.splitlines():
        path = REPO / name
        if path.resolve() == this_file or not path.is_file():
            continue
        assert marker not in path.read_text(encoding="utf-8", errors="ignore"), name


def _fake_docker_env(tmp_path: Path, *, inspect_exit: int, label: str) -> tuple[dict[str, str], Path]:
    docker = tmp_path / "docker"
    log = tmp_path / "docker-calls.jsonl"
    docker.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "argv = sys.argv[1:]\n"
        "if argv[:2] == ['image', 'inspect']:\n"
        f"    print({label!r})\n"
        f"    sys.exit({inspect_exit})\n"
        "with open(%r, 'a', encoding='utf-8') as fh:\n" % str(log)
        + "    fh.write(json.dumps(argv) + '\\n')\n"
        "print('RUN', file=sys.stderr)\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    return {"PATH": f"{tmp_path}:/usr/bin:/bin", "HOME": str(tmp_path / "home")}, log


def test_print_mode_output_unchanged_and_banner_absent() -> None:
    env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp/fakehome"}  # noqa: S108
    result = subprocess.run(["bash", str(WRAPPER), "--print", "backup"],  # noqa: S603,S607
                            capture_output=True, text=False, env=env, check=False)
    assert result.returncode == 0
    assert b"status=START" not in result.stderr
    assert result.stdout.decode().split("\0")[:-1] == _print_argv("backup")


def test_banner_line_precedes_exec(tmp_path: Path) -> None:
    env, log = _fake_docker_env(tmp_path, inspect_exit=0, label="0123456789abcdef0123")
    result = subprocess.run(["bash", str(WRAPPER), "morning"],  # noqa: S603,S607
                            capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, check=False)
    assert result.returncode == 0, result.stderr
    assert "[SYS] kse-run status=START job=morning image=0123456789ab\n" in result.stderr
    assert result.stderr.index("status=START") < result.stderr.index("RUN")
    runs = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(runs) == 1
    assert runs[0][0] == "run"


def test_banner_survives_inspect_failure(tmp_path: Path) -> None:
    env, log = _fake_docker_env(tmp_path, inspect_exit=1, label="")
    result = subprocess.run(["bash", str(WRAPPER), "morning"],  # noqa: S603,S607
                            capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, check=False)
    assert result.returncode == 0, result.stderr
    assert "[SYS] kse-run status=START job=morning image=\n" in result.stderr
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1


OPS = REPO / "deploy" / "ops"
PROBE = OPS / "kse_probe.py"
PROBE_HOST = OPS / "kse_probe_host.py"
PROBE_WRAPPER = OPS / "kse-probe.sh"


def test_kse_probe_shipped_by_deploy_workflow() -> None:
    text = (REPO / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
    install = text.index("staging-$COMMIT_SHA/install_systemd.sh")
    step = "install -m 0755 ~/k-stock-engine/.deploy/staging-$COMMIT_SHA/ops/* ~/k-stock-engine/deploy/ops/"
    assert install < text.index(step) < text.index("rm -rf ~/k-stock-engine/.deploy/staging-$COMMIT_SHA", install)
    assert {"kse-probe.sh", "kse_probe.py", "kse_probe_host.py"} <= {path.name for path in OPS.iterdir()}


def test_kse_probe_wrapper_usage_exit_2(tmp_path: Path) -> None:
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    for args in ([], ["BOGUS"], ["OPEN", "2026-1-1"], ["OPEN", "2026-11-24", "extra"]):
        result = subprocess.run(["bash", str(PROBE_WRAPPER), *args],  # noqa: S603,S607
                                capture_output=True, text=True, env=env, check=False)
        assert result.returncode == 2, args
        assert result.stdout == "", args
        assert result.stderr.startswith("usage: kse-probe.sh"), args


def test_kse_probe_container_is_offline_and_read_only() -> None:
    text = PROBE_WRAPPER.read_text(encoding="utf-8")
    assert "docker run --rm --network none --memory 1g --cpus 1" in text
    assert '"$OPS:/ops:ro"' in text
    assert '"$TMP:/host:ro"' in text
    assert "--privileged" not in text


def test_probe_has_no_ssh_hop() -> None:
    assert re.search(r"\bssh\b", PROBE.read_text(encoding="utf-8")) is None


def test_probe_sources_parse_and_host_part_is_stdlib_only() -> None:
    for path in (PROBE, PROBE_HOST):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    host_text = PROBE_HOST.read_text(encoding="utf-8")
    assert "polars" not in host_text
    assert "pyarrow" not in host_text


def _a1_verdict():
    # kse_probe.py reads its facts tarball at import, so the pure verdict is extracted from the AST.
    tree = ast.parse(PROBE.read_text(encoding="utf-8"), filename=str(PROBE))
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "a1_verdict")
    namespace: dict[str, object] = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(PROBE), "exec"), namespace)  # noqa: S102
    return namespace["a1_verdict"]


def test_a1_open_issue_is_warn() -> None:
    verdict = _a1_verdict()
    assert verdict(True, ["morning", "decision"], {"bronze_loose"}, 0, 0, 0) == "WARN"


def test_a1_stale_is_fail() -> None:
    verdict = _a1_verdict()
    assert verdict(False, [], {"bronze_loose"}, 0, 0, 0) == "FAIL"
    assert verdict(False, ["bronze_loose"], {"bronze_loose"}, 0, 0, 0) == "FAIL"


def test_a1_critical_or_undelivered_is_fail() -> None:
    verdict = _a1_verdict()
    assert verdict(True, [], {"bronze_loose"}, 1, 0, 0) == "FAIL"
    assert verdict(True, [], {"bronze_loose"}, 0, 1, 0) == "FAIL"
    assert verdict(True, ["morning"], {"bronze_loose"}, 0, 0, 2) == "FAIL"


def test_a1_known_only_is_pass() -> None:
    verdict = _a1_verdict()
    assert verdict(True, ["bronze_loose"], {"bronze_loose"}, 0, 0, 0) == "PASS"
    assert verdict(True, [], {"bronze_loose"}, 0, 0, 0) == "PASS"


def test_a1_audit_running_is_detected_from_unit_state() -> None:
    tree = ast.parse(PROBE.read_text(encoding="utf-8"), filename=str(PROBE))
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "audit_running")
    namespace: dict[str, object] = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(PROBE), "exec"), namespace)  # noqa: S102
    running = namespace["audit_running"]
    assert running(["", "activating", ""]) is True
    assert running(["success", "inactive", ""]) is False
    assert running([]) is False
    assert 'reason="audit_running"' in PROBE.read_text(encoding="utf-8")


def test_a1_wiring_uses_verdict_in_both_branches() -> None:
    text = PROBE.read_text(encoding="utf-8")
    assert text.count('"A1",\n            a1_verdict(') == 1
    assert text.count('"A1",\n        a1_verdict(') == 1
    assert "critical=criticals" in text


def test_kse_probe_dbsec_steps_match_collect_steps() -> None:
    from src.ops.jobs import DBSEC_COLLECT_STEPS

    tree = ast.parse(PROBE.read_text(encoding="utf-8"), filename=str(PROBE))
    node = next(
        n for n in tree.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DBSEC_STEPS" for t in n.targets)
    )
    assert isinstance(node.value, ast.Call)
    assert set(ast.literal_eval(node.value.args[0])) == set(DBSEC_COLLECT_STEPS)


def test_collect_close_timer_runs_weekday_1545_without_catch_up() -> None:
    timer = (SYSTEMD / "kse-collect-close.timer").read_text(encoding="utf-8")
    service = (SYSTEMD / "kse-collect-close.service").read_text(encoding="utf-8")

    assert "OnCalendar=Mon..Fri 15:45:00 Asia/Seoul" in timer
    assert "Persistent=true" not in timer
    assert "Unit=kse-collect-close.service" in timer
    assert "OnFailure=kse-alert@%n.service" in service
    assert _exec_start(service).endswith("kse-run collect-close")


def test_morning_policy_timeout_matches_unit() -> None:
    from datetime import timedelta

    from src.ops.alert_policy import AlertPolicy

    unit = (REPO / "deploy" / "systemd" / "kse-morning.service").read_text(encoding="utf-8")
    match = re.search(r"^TimeoutStartSec=(\d+)min$", unit, re.MULTILINE)
    assert match is not None
    assert timedelta(minutes=int(match.group(1))) == AlertPolicy().morning_timeout


def test_probe_r1_warns_on_slow_morning() -> None:
    import datetime as dt

    from src.ops.alert_policy import AlertPolicy

    tree = ast.parse(PROBE.read_text(encoding="utf-8"), filename=str(PROBE))
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "budget_breach")
    namespace: dict[str, object] = {"dt": dt, "Any": object, "AlertPolicy": AlertPolicy}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(PROBE), "exec"), namespace)  # noqa: S102
    budget_breach = namespace["budget_breach"]
    day = dt.date(2026, 12, 14)
    assert budget_breach(0.85 * 1800, "2026-12-14T08:45:00+09:00", day, AlertPolicy()) == (True, 15.0)
    assert budget_breach(600, "2026-12-14T08:55:00+09:00", day, AlertPolicy()) == (True, 5.0)
    assert budget_breach(900, "2026-12-14T08:45:00+09:00", day, AlertPolicy()) == (False, 15.0)


def _b3_fresh():
    from typing import Any

    tree = ast.parse(PROBE.read_text(encoding="utf-8"), filename=str(PROBE))
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "b3_fresh")
    namespace: dict[str, object] = {"dt": dt, "Any": Any}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(PROBE), "exec"), namespace)  # noqa: S102
    return namespace["b3_fresh"]


_B3_WANT = dt.datetime(2026, 12, 14, 2, 30, tzinfo=dt.timezone(dt.timedelta(hours=9)))
_B3_OK_STATUS = {"rc": 0, "finished_at": "2026-12-13T17:47:00Z", "last_ok_at": "2026-12-13T17:47:00Z"}
_B3_FIN = dt.datetime(2026, 12, 13, 17, 47, tzinfo=dt.UTC)


def test_b3_manifest_fresh() -> None:
    b3_fresh = _b3_fresh()
    updated = _B3_WANT + dt.timedelta(minutes=5)
    assert b3_fresh(updated, _B3_WANT, _B3_FIN, _B3_OK_STATUS, {"scanned": 15, "stored": 3}) == "manifest"


def test_b3_unchanged_source_scanned_after_want() -> None:
    b3_fresh = _b3_fresh()
    stale = dt.datetime(2026, 12, 10, 2, 47, tzinfo=dt.timezone(dt.timedelta(hours=9)))
    entry = {"scanned": 15, "stored": 0}
    assert b3_fresh(stale, _B3_WANT, _B3_FIN, _B3_OK_STATUS, entry) == "scan"


def test_b3_scan_before_want_fails() -> None:
    b3_fresh = _b3_fresh()
    stale = dt.datetime(2026, 12, 10, 2, 47, tzinfo=dt.timezone(dt.timedelta(hours=9)))
    early_fin = dt.datetime(2026, 12, 13, 16, 0, tzinfo=dt.UTC)
    status = {**_B3_OK_STATUS, "finished_at": "2026-12-13T16:00:00Z", "last_ok_at": "2026-12-13T16:00:00Z"}
    assert b3_fresh(stale, _B3_WANT, early_fin, status, {"scanned": 15, "stored": 0}) is None


def test_b3_scan_with_error_fails() -> None:
    b3_fresh = _b3_fresh()
    stale = dt.datetime(2026, 12, 10, 2, 47, tzinfo=dt.timezone(dt.timedelta(hours=9)))
    entry = {"scanned": 15, "stored": 0, "error": "quota"}
    assert b3_fresh(stale, _B3_WANT, _B3_FIN, _B3_OK_STATUS, entry) is None


def test_b3_rc_nonzero_fails() -> None:
    b3_fresh = _b3_fresh()
    stale = dt.datetime(2026, 12, 10, 2, 47, tzinfo=dt.timezone(dt.timedelta(hours=9)))
    status = {**_B3_OK_STATUS, "rc": 1}
    assert b3_fresh(stale, _B3_WANT, _B3_FIN, status, {"scanned": 15, "stored": 0}) is None


def test_b3_missing_source_fails() -> None:
    b3_fresh = _b3_fresh()
    stale = dt.datetime(2026, 12, 10, 2, 47, tzinfo=dt.timezone(dt.timedelta(hours=9)))
    assert b3_fresh(stale, _B3_WANT, _B3_FIN, _B3_OK_STATUS, None) is None
    assert b3_fresh(stale, _B3_WANT, _B3_FIN, _B3_OK_STATUS, {"scanned": 0, "stored": 0}) is None


def test_b3_want_none_fails() -> None:
    b3_fresh = _b3_fresh()
    fresh = dt.datetime(2026, 12, 14, 3, 0, tzinfo=dt.timezone(dt.timedelta(hours=9)))
    assert b3_fresh(fresh, None, _B3_FIN, _B3_OK_STATUS, {"scanned": 15, "stored": 0}) is None


def _probe_fn(name: str):
    from typing import Any

    tree = ast.parse(PROBE.read_text(encoding="utf-8"), filename=str(PROBE))
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace: dict[str, object] = {"Any": Any}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(PROBE), "exec"), namespace)  # noqa: S102
    return namespace[name]


_NO_DECISION = frozenset({"morning", "auction_open", "decision"})


def test_a1_no_decision_critical_is_warn() -> None:
    verdict = _probe_fn("a1_verdict")
    assert verdict(True, ["morning", "auction_open", "decision"], {"bronze_loose"}, 1, 0, 0, _NO_DECISION, 1) == "WARN"


def test_a1_unexplained_critical_still_fails() -> None:
    verdict = _probe_fn("a1_verdict")
    assert verdict(True, [], {"bronze_loose"}, 2, 0, 0, _NO_DECISION, 1) == "FAIL"


def test_a1_undelivered_beats_explanation() -> None:
    verdict = _probe_fn("a1_verdict")
    assert verdict(True, [], {"bronze_loose"}, 1, 1, 0, _NO_DECISION, 1) == "FAIL"


def test_r2_collect_only_ok_passes() -> None:
    r2_status = _probe_fn("r2_status")
    event = {
        "outcome": "OK",
        "reason": "collect_only:no_decision",
        "metrics": {"mode": "collect_only", "slots_captured": 5, "slots_expected": 5, "failed": {},
                    "persist_error": None, "unresolved": []},
    }
    assert r2_status(event) == "PASS"


def test_r2_collect_only_incomplete_fails() -> None:
    r2_status = _probe_fn("r2_status")
    event = {
        "outcome": "DEGRADED",
        "reason": "collect_only:no_decision,slots_incomplete",
        "metrics": {"mode": "collect_only", "slots_captured": 4, "slots_expected": 5, "failed": {},
                    "persist_error": None, "unresolved": []},
    }
    assert r2_status(event) == "FAIL"


def test_r2_missing_event_fails() -> None:
    assert _probe_fn("r2_status")(None) == "FAIL"


def test_r2_empty_universe_passes() -> None:
    assert _probe_fn("r2_status")({"outcome": "SKIPPED", "reason": "empty_universe", "metrics": {}}) == "PASS"


def test_h1_exec_condition_is_not_bad() -> None:
    unit_result_bad = _probe_fn("unit_result_bad")
    assert unit_result_bad("exec-condition") is False
    assert unit_result_bad("success") is False
    assert unit_result_bad("exit-code") is True


def test_h1_split_stale() -> None:
    split_stale = _probe_fn("split_stale")
    changed = {"a": 100, "b": 300, "c": None}
    current, stale = split_stale(["a", "b", "c"], changed, 200.0)
    assert current == ["b", "c"]
    assert stale == ["a"]


def test_a2_lists_collect_only() -> None:
    text = PROBE.read_text(encoding="utf-8")
    assert '"reconcile:", "collect_only:"' in text


def test_r1_requires_broker_seal_before_cutoff() -> None:
    sealed = _probe_fn("r1_sealed")
    event = {"outcome": "DEGRADED", "reason": "sealed_from_broker", "metrics": {
        "sealed": ["2026-12-18"], "sealed_at": "2026-12-21T08:54:59+09:00",
        "decision_deadline": "2026-12-21T08:55:00+09:00",
    }}
    assert sealed(event, "2026-12-18")
    assert not sealed(event, "2026-12-17")
    event["metrics"]["sealed_at"] = "2026-12-21T08:55:00+09:00"
    assert not sealed(event, "2026-12-18")
    del event["metrics"]["decision_deadline"]
    assert sealed(event, "2026-12-18")


def test_flag_cache_probe_uses_missing_sessions_not_count_delta() -> None:
    coverage_ok = _probe_fn("flag_cache_coverage_ok")
    assert coverage_ok([])
    assert not coverage_ok(["2026-12-17"])
    assert not coverage_ok(None)


def test_r3_treats_collection_backlog_as_warn() -> None:
    r3_status = _probe_fn("r3_status")
    assert r3_status("DEGRADED", "incomplete:dart_disclosures", True, True) == "WARN"
    assert r3_status("OK", "-", True, True) == "PASS"
    assert r3_status("OK", "-", True, False) == "WARN"
    assert r3_status("DEGRADED", "blocked_on_dart_facts", True, True) == "FAIL"
