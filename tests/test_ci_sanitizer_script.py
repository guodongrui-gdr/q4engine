"""Exercise the CI wrappers in temporary workspaces with fake native tools."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def run_ci(tmp_path):
    root = tmp_path / "repo"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    (root / "CMakeLists.txt").touch()
    (root / "native").mkdir()
    (root / "native" / "header.hpp").write_text("initial")
    (root / "tests" / "native").mkdir(parents=True)
    (root / "tests" / "native" / "test.cpp").touch()
    # Run the real scripts directly, isolating lock paths via Q4_BUILD_LOCK/Q4_LOCK_DIR.
    shutil.copy(SCRIPTS / "run_ci_sanitizers.sh", scripts)
    shutil.copy(SCRIPTS / "q4_locks.sh", scripts)
    script = scripts / "run_ci_sanitizers.sh"
    lock = tmp_path / "q4_build.lock"
    for tool in ("cmake", "ctest"):
        stub = scripts / tool
        stub.write_text(
            '#!/bin/bash\n'
            'if flock -n "$LOCK" true; then echo "missing lock" >&2; exit 91; fi\n'
            '[[ "$CUDA_VISIBLE_DEVICES" == "" ]] || exit 92\n'
            'if [[ "$1" == -S && "$2" != "$PWD" ]]; then\n'
            '  echo changed > native/header.hpp\n'
            '  [[ "$(<"$2/native/header.hpp")" == initial && -f "$2/tests/native/test.cpp" && '
            '-f "$2/CMakeLists.txt" ]] || exit 93\n'
            'fi\n'
            'echo "${0##*/} $*" >> "$TRACE"\n'
            'echo "TSAN=${TSAN_OPTIONS:-} ASAN=${ASAN_OPTIONS:-}" >> "$ENV_TRACE"\n'
            'exit "$STATUS"\n'
        )
        stub.chmod(0o755)

    def run(*args, nested=False, status=0, use_lock_dir=False, extra_path=None):
        prefix = ["flock", str(lock)] if nested else []
        lock_env = {"Q4_LOCK_DIR": str(tmp_path)} if use_lock_dir else {"Q4_BUILD_LOCK": str(lock)}
        base_path = f"{scripts}:{os.environ['PATH']}" if extra_path is None else f"{scripts}:{extra_path}"
        return subprocess.run(
            [*prefix, "bash", str(script), "--skip-py-compile", "--skip-bash-check",
             "--skip-lint", "--skip-pytest", *args],
            cwd=root, capture_output=True, text=True, timeout=10,
            env={
                "PATH": base_path,
                "LOCK": str(lock),
                "TRACE": str(tmp_path / "trace"),
                "ENV_TRACE": str(tmp_path / "env_trace"),
                "STATUS": str(status),
                "CUDA_VISIBLE_DEVICES": "mock",
                "TMPDIR": str(tmp_path),
                **lock_env,
            },
        )
    return run


def test_fresh_disposable_build_uses_private_native_sources(tmp_path, run_ci):
    build = tmp_path / "asan"
    result = run_ci("--build-dir", build, "--remove-build")
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "repo/native/header.hpp").read_text().strip() == "changed"
    assert not build.exists()
    assert not list(tmp_path.glob("q4-ci-cache.*"))


@pytest.mark.parametrize("flag", ["--clean", "--remove-build"])
def test_refuse_cleanup_of_unowned_directory(tmp_path, run_ci, flag):
    existing = tmp_path / "previous"
    existing.mkdir()
    sentinel = existing / "keep"
    sentinel.write_text("keep")
    link = tmp_path / "alias"
    link.symlink_to(existing)
    for target in (existing, link):
        result = run_ci("--build-dir", target, flag)
        assert result.returncode == 2, result.stderr
        assert sentinel.read_text() == "keep"
        assert link.is_symlink()
    assert not (tmp_path / "trace").exists()


def test_owned_build_clean_remove_and_nested_lock(tmp_path, run_ci):
    build = tmp_path / "output dir"
    result = run_ci("--build-dir", build, nested=True)
    assert result.returncode == 0, result.stderr
    log = (tmp_path / "trace").read_text()
    assert "-DQ4_CUDA=OFF" in log
    assert "-j 4 --target engine_all" in log
    assert "--no-tests=error" in log
    assert "-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=-O1 -g -UNDEBUG" in log
    previous = build / "old"
    previous.touch()
    result = run_ci("--build-dir", build, "--clean")
    assert result.returncode == 0, result.stderr
    assert build.is_dir() and not previous.exists()
    result = run_ci("--build-dir", build, "--remove-build", status=1)
    assert result.returncode == 1
    assert not build.exists()


def test_lock_dir_env_redirects_ci_build_lock(tmp_path, run_ci):
    build = tmp_path / "lockdir-asan"
    result = run_ci("--build-dir", build, use_lock_dir=True)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "q4_build.lock").exists()


def test_tsan_mode_flags_and_json_report(tmp_path, run_ci):
    build = tmp_path / "tsan"
    json_out = tmp_path / "tsan.json"
    result = run_ci("--sanitizer", "tsan", "--build-dir", build, "--json-out", json_out)
    assert result.returncode == 0, result.stderr
    log = (tmp_path / "trace").read_text()
    assert "-fsanitize=thread" in log
    assert "-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=-O1 -g -UNDEBUG" in log
    env_log = (tmp_path / "env_trace").read_text()
    assert "TSAN=halt_on_error=1:second_deadlock_stack=1" in env_log
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["config"]["sanitizer"] == "tsan"
    assert payload["status"] == "PASS"


def test_invalid_sanitizer_rejected(tmp_path, run_ci):
    result = run_ci("--sanitizer", "msan")
    assert result.returncode == 2
    assert "Invalid --sanitizer" in result.stderr
    assert not (tmp_path / "trace").exists()


def test_existing_cmake_cache_generator_is_preserved(tmp_path, run_ci):
    build = tmp_path / "cached"
    build.mkdir()
    (build / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Unix Makefiles\n")
    result = run_ci("--build-dir", build)
    assert result.returncode == 0, result.stderr
    log = (tmp_path / "trace").read_text()
    assert "-G Unix\\ Makefiles" in log or "-G Unix Makefiles" in log
    assert "Preserving existing CMake generator from cache: Unix Makefiles" in result.stdout


def test_ccache_flag_uses_launcher_when_available_and_warns_when_missing(tmp_path, run_ci):
    fake_bin = tmp_path / "with_ccache"
    fake_bin.mkdir()
    ccache = fake_bin / "ccache"
    ccache.write_text("#!/bin/bash\nexit 0\n")
    ccache.chmod(0o755)
    build1 = tmp_path / "cc1"
    json1 = tmp_path / "cc1.json"
    res1 = run_ci(
        "--build-dir", build1, "--ccache", "--json-out", json1,
        extra_path=f"{fake_bin}:{os.environ['PATH']}",
    )
    assert res1.returncode == 0, res1.stderr
    assert "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache" in (tmp_path / "trace").read_text()
    assert json.loads(json1.read_text(encoding="utf-8"))["config"]["use_ccache"] is True

    # Build a minimal PATH directory that contains required tools except ccache.
    no_ccache = tmp_path / "no_ccache"
    no_ccache.mkdir()
    for name in ("bash", "awk", "flock", "mktemp", "rm", "realpath", "dirname", "mkdir", "date", "python3", "cp", "cat"):
        found = shutil.which(name)
        if found:
            (no_ccache / name).symlink_to(found)
    (tmp_path / "trace").unlink()
    build2 = tmp_path / "cc2"
    res2 = run_ci("--build-dir", build2, "--ccache", extra_path=str(no_ccache))
    assert res2.returncode == 0, res2.stderr
    assert "ccache was not found in PATH" in res2.stdout
    assert "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache" not in (tmp_path / "trace").read_text()


def test_skip_native_and_dry_run_never_delete(tmp_path, run_ci):
    build = tmp_path / "owned"
    assert run_ci("--build-dir", build).returncode == 0
    sentinel = build / "keep"
    sentinel.touch()
    for flag in ("--skip-native", "--dry-run"):
        assert run_ci("--build-dir", build, "--clean", "--remove-build", flag).returncode == 0
        assert sentinel.is_file()


@pytest.mark.parametrize("jobs", ["0", "5", "99999999999999999999999999"])
def test_job_limit(tmp_path, run_ci, jobs):
    assert run_ci("--jobs", jobs).returncode == 2
    assert not (tmp_path / "trace").exists()


def test_cuda_launcher_limits_concurrency_and_propagates_failure(tmp_path):
    launcher = SCRIPTS / "limit_cuda_compile.sh"
    lock_dir = tmp_path / "nvcc_locks"
    log = tmp_path / "calls"
    event_lock = tmp_path / "calls.lock"
    mock = (
        'flock "$3" sh -c \'printf -- "+ %s\\n" "$1" >> "$2"\' _ "$1" "$2"; '
        'sleep 0.4; '
        'flock "$3" sh -c \'printf -- "- %s\\n" "$1" >> "$2"\' _ "$1" "$2"; '
        'exit "$1"'
    )
    env = {**os.environ, "Q4_NVCC_LOCK_DIR": str(lock_dir)}
    jobs = [
        subprocess.Popen(["bash", str(launcher), "bash", "-c", mock, "mock", str(i), str(log), str(event_lock)], env=env)
        for i in range(4)
    ]
    assert [job.wait(timeout=10) for job in jobs] == list(range(4))
    assert lock_dir.is_dir()
    active = peak = 0
    for line in log.read_text().splitlines():
        active += 1 if line.startswith("+") else -1
        peak = max(peak, active)
    assert active == 0
    assert peak == 2
