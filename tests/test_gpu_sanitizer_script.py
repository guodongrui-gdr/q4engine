"""Exercise GPU safety gates without loading CUDA or querying live services."""

import fcntl
import json
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def run_guard(tmp_path):
    # Only allow the listed CPU tools. Every device, service and build tool is
    # a local stub and the test uses private locks via Q4_BUILD_LOCK/Q4_GPU_LOCK
    # even on a busy host.
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in (
        "bash",
        "dirname",
        "sort",
        "find",
        "awk",
        "flock",
        "true",
        "python3",
        "timeout",
        "sleep",
        "xargs",
        "mktemp",
        "rm",
    ):
        (tools / name).symlink_to(shutil.which(name))

    def stub(name, body):
        path = tools / name
        path.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
        path.chmod(0o755)

    stub("nvidia-smi", """
        echo smi >> "$LOG"
        echo "${APPS:-}"
        exit "${SMI_RC:-0}"
    """)
    stub("compute-sanitizer", r"""
        echo sanitizer >> "$LOG"
        if flock -n "$GPU_LOCK" true; then exit 42; fi
        if [[ -n "${STALLED:-}" ]]; then sleep 10; fi
        printf '<%s>\n' "$@"
        echo "${TEST_OUTPUT:-}"
        exit "${TEST_RC:-0}"
    """)
    stub("cmake", """
        if flock -n "$BUILD_LOCK" true; then exit 42; fi
        expected="-j${EXPECT_JOBS:-4} --target engine_all"
        [[ -z "$CUDA_VISIBLE_DEVICES" && "$*" == *"$expected"* ]]
        echo "build:$*" >> "$LOG"
    """)
    stub("ctest", 'echo "$MANIFEST"')
    stub("readelf", r"""
        echo "Type: REL (Relocatable file)"
        echo "Machine: Advanced Micro Devices X86-64"
        echo "[ 1] .text PROGBITS"
        echo "${EXTRA_SECTION:-}"
        exit "${ELF_RC:-0}"
    """)
    stub("cuobjdump", r"""
        [[ -z "$CUDA_VISIBLE_DEVICES" ]]
        if [[ "$2" == */host.cu.o && -n "${HOST_CXX:-}" ]]; then
            echo "cuobjdump info    : File '$2' does not contain device code" >&2
            exit "${HOST_CXX}"
        fi
        if [[ "$1" == "${EMPTY_DUMP:-}" ]]; then exit 0; fi
        obj_stack="${STACK:-0}"
        obj_local="${LOCAL:-0}"
        obj_op="${OP:-EXIT}"
        if [[ "$2" == *orphan* ]]; then
            obj_stack=64
            obj_op="STL.64"
        fi
        if [[ "$1" == "--dump-resource-usage" ]]; then
            printf 'Resource usage:\n Common:\n  GLOBAL:0\n'
            if [[ "$2" != */host.cu.o ]]; then
                printf ' Function kernel:\n REG:32 STACK:%s LOCAL:%s\n' "$obj_stack" "$obj_local"
            fi
        else
            echo ".target sm_120a"
            if [[ "$2" != */host.cu.o ]]; then
                echo " Function : kernel"
                echo " /*0000*/ @!P1 ${obj_op} ;"
            fi
        fi
        if [[ "$1" == "${FAIL_DUMP:-}" ]]; then exit 9; fi
    """)

    script = SCRIPTS / "run_gpu_sanitizers.sh"
    build = tmp_path / "build"
    build.mkdir()
    (build / "gpu.cu.o").touch()
    (build / "host.cu.o").touch()
    binary = build / "fake_gpu_test"
    binary.touch(mode=0o755)
    log = tmp_path / "calls"
    log.touch()
    gpu_lock = tmp_path / "q4_gpu.lock"
    build_lock = tmp_path / "q4_build.lock"

    def run(*args, inherit=False, manifest=None, use_lock_dir=False, **env):
        cmd = ["bash", str(script), "--build-dir", str(build), "--tools", "memcheck", *args]
        if inherit:
            cmd = ["flock", str(gpu_lock), *cmd]
        if manifest is not None:
            (build / "CTestTestfile.cmake").touch()
            entries = [{"name": binary.name, "command": [str(binary), "model dir"]}, *manifest]
            env["MANIFEST"] = json.dumps({"tests": entries})
        lock_env = (
            {"Q4_LOCK_DIR": str(tmp_path)}
            if use_lock_dir
            else {"Q4_BUILD_LOCK": str(build_lock), "Q4_GPU_LOCK": str(gpu_lock)}
        )
        result = subprocess.run(
            cmd,
            timeout=10,
            text=True,
            capture_output=True,
            env=dict(
                PATH=str(tools),
                LOG=str(log),
                GPU_LOCK=str(gpu_lock),
                BUILD_LOCK=str(build_lock),
                TMPDIR=str(tmp_path),
                **lock_env,
                **env,
            ),
        )
        return result, log.read_text().splitlines()

    return run


@pytest.mark.parametrize("env", [
    {"APPS": "1234"}, {"APPS": "unexpected"}, {"SMI_RC": "1"},
])
def test_refuse_busy_or_unverifiable_gpu(run_guard, env):
    result, calls = run_guard("--sanitizer-only", **env)
    assert result.returncode != 0
    assert "sanitizer" not in calls


def test_gpu_lock_contention(run_guard, tmp_path):
    with (tmp_path / "q4_gpu.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result, calls = run_guard("--sanitizer-only")
    assert result.returncode != 0 and not calls


def test_lock_dir_env_redirects_build_and_gpu_locks(run_guard, tmp_path):
    with (tmp_path / "q4_gpu.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result, calls = run_guard("--sanitizer-only", use_lock_dir=True)
    assert result.returncode != 0 and not calls

    with (tmp_path / "q4_build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        proc = subprocess.Popen(
            ["bash", str(SCRIPTS / "run_gpu_sanitizers.sh"), "--sass-only", "--build",
             "--build-dir", str(tmp_path / "build")],
            env={"PATH": str(tmp_path / "bin"), "Q4_LOCK_DIR": str(tmp_path),
                 "LOG": str(tmp_path / "calls"), "BUILD_LOCK": str(tmp_path / "q4_build.lock"),
                 "GPU_LOCK": str(tmp_path / "q4_gpu.lock"), "TMPDIR": str(tmp_path)},
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        with pytest.raises(subprocess.TimeoutExpired):
            proc.communicate(timeout=0.3)
        fcntl.flock(lock, fcntl.LOCK_UN)
        out, err = proc.communicate(timeout=5)
    assert proc.returncode == 0, err
    assert "1/1 passed" in out


def test_missing_timeout_prevents_gpu_run(run_guard, tmp_path):
    (tmp_path / "bin" / "timeout").unlink()
    result, calls = run_guard("--sanitizer-only")
    assert result.returncode != 0 and "timeout" in result.stderr and not calls


def test_stalled_sanitizer_cannot_pass(run_guard):
    result, calls = run_guard("--sanitizer-only", "--timeout", "1", STALLED="1")
    assert result.returncode != 0 and calls == ["smi", "sanitizer"]
    assert "PASS:" not in result.stdout


@pytest.mark.parametrize("inherit", [False, True])
def test_gpu_lock_and_ctest_arguments(run_guard, inherit):
    result, calls = run_guard("--sanitizer-only", inherit=inherit, manifest=[])
    assert result.returncode == 0, result.stderr
    assert calls == ["smi", "sanitizer"]
    assert "<model dir>" in result.stdout


def test_dry_run_never_probes_devices_or_builds(run_guard):
    result, calls = run_guard("--dry-run", "--build")
    assert result.returncode == 0 and not calls
    assert "-j4 --target engine_all" in result.stdout
    assert "CHECKS PASSED" not in result.stdout


def test_cannot_bypass_gpu_guard(run_guard):
    result, calls = run_guard("--sanitizer-only", "--allow-shared-gpu")
    assert result.returncode != 0 and not calls


def test_missing_registered_binary_prevents_partial_sweep(run_guard):
    result, calls = run_guard("--sanitizer-only", manifest=[{"name": "missing_gpu_test"}])
    assert result.returncode != 0 and not calls


@pytest.mark.parametrize("env", [
    {"TEST_RC": "77"}, {"TEST_RC": "1"},
    {"TEST_OUTPUT": "[SKIP] DFlash2 GPU test (checkpoints absent)"},
])
def test_failed_or_skipped_test_cannot_pass(run_guard, env):
    result, calls = run_guard("--sanitizer-only", **env)
    assert result.returncode != 0 and "sanitizer" in calls
    assert "PASS:" not in result.stdout


def test_offline_audit_checks_build_lock_and_separates_host_objects(run_guard):
    result, calls = run_guard("--sass-only", "--build")
    assert result.returncode == 0, result.stderr
    assert len(calls) == 1 and calls[0].startswith("build:")
    assert "-j4 --target engine_all" in calls[0]
    assert "Host-only objects: 1" in result.stdout
    assert "1/1 passed" in result.stdout


@pytest.mark.parametrize("jobs", ["1", "2", "3", "4"])
def test_jobs_override_passed_to_cmake(run_guard, jobs):
    result, calls = run_guard("--sass-only", "--build", "--jobs", jobs, EXPECT_JOBS=jobs)
    assert result.returncode == 0, result.stderr
    assert len(calls) == 1 and f"-j{jobs} --target engine_all" in calls[0]


@pytest.mark.parametrize("jobs", ["0", "5", "abc"])
def test_invalid_jobs_rejected(run_guard, jobs):
    result, calls = run_guard("--sass-only", "--build", "--jobs", jobs)
    assert result.returncode == 2
    assert "Invalid --jobs" in result.stderr
    assert not calls


def test_parallel_sass_audit_preserves_deterministic_order(run_guard, tmp_path):
    build = tmp_path / "build"
    for name in (
        "native/a_kernel.cu.o",
        "native/b_kernel.cu.o",
        "native/c_kernel.cu.o",
        "tests/d_kernel.cu.o",
    ):
        obj = build / name
        obj.parent.mkdir(parents=True, exist_ok=True)
        obj.touch()
    result, calls = run_guard("--sass-only", Q4_SASS_JOBS="2")
    assert result.returncode == 0, result.stderr
    assert not calls
    assert "Host-only objects: 1" in result.stdout
    assert "5/5 passed" in result.stdout
    assert "production (native/**/*.cu.o): 3/3 passed (0 failed)" in result.stdout
    assert "test       (tests/**/*.cu.o):  1/1 passed (0 failed)" in result.stdout
    positions = [
        result.stdout.index("native/a_kernel.cu.o"),
        result.stdout.index("native/b_kernel.cu.o"),
        result.stdout.index("native/c_kernel.cu.o"),
        result.stdout.index("tests/d_kernel.cu.o"),
    ]
    assert positions == sorted(positions)


def test_target_directories_filters_orphan_cu_objects(run_guard, tmp_path):
    build = tmp_path / "build"
    active_dir = build / "CMakeFiles" / "active.dir" / "native"
    orphan_dir = build / "CMakeFiles" / "stale.dir" / "native"
    active_dir.mkdir(parents=True)
    orphan_dir.mkdir(parents=True)
    (active_dir / "good.cu.o").touch()
    # Stub returns STACK=64 and STL.64 for any path containing "orphan".
    (orphan_dir / "orphan.cu.o").touch()
    td_file = build / "CMakeFiles" / "TargetDirectories.txt"
    td_file.write_text(f"{build / 'CMakeFiles' / 'active.dir'}\n")

    result, calls = run_guard("--sass-only")
    assert result.returncode == 0, result.stderr
    assert not calls
    assert "Skipped 1 orphan *.cu.o file(s)" in result.stdout
    assert "active.dir/native/good.cu.o" in result.stdout
    assert "orphan.cu.o" not in result.stdout
    assert "2/2 passed" in result.stdout


def test_cxx_compiled_cu_is_host_only_with_matching_elf(run_guard):
    result, calls = run_guard("--sass-only", HOST_CXX="255")
    assert result.returncode == 0, result.stderr
    assert not calls and "Host-only objects: 1" in result.stdout
    assert "1/1 passed" in result.stdout


@pytest.mark.parametrize("env", [
    {"HOST_CXX": "255", "EXTRA_SECTION": "[ 2] .nv_fatbin PROGBITS"},
    {"HOST_CXX": "255", "ELF_RC": "1"}, {"HOST_CXX": "1"},
    {"FAIL_DUMP": "--dump-resource-usage"}, {"FAIL_DUMP": "--dump-sass"},
    {"EMPTY_DUMP": "--dump-resource-usage"}, {"EMPTY_DUMP": "--dump-sass"},
    {"STACK": "8"}, {"LOCAL": "16"}, {"LOCAL": "invalid"},
    {"OP": "STL.64"}, {"OP": "LDL"}, {"OP": "STG.E.EF.64"}, {"OP": "HMMA.1688.F32.TF32"},
])
def test_failed_audit_never_starts_gpu_sweep(run_guard, env):
    result, calls = run_guard(**env)
    assert result.returncode != 0 and not calls
    assert "CHECKS PASSED" not in result.stdout
