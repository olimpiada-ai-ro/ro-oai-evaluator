import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from app.core.native_threads import (
    MODEL_RUNTIME_ENVIRONMENT,
    NATIVE_THREAD_COUNT,
    NATIVE_THREAD_ENVIRONMENT,
    TORCH_INTEROP_THREAD_COUNT,
    configure_torch_threads,
)
from app.evaluator.engines import custom_evaluator_worker
from app.evaluator.engines.custom_evaluator import CustomEvaluator
from app.evaluator.engines.sandbox_policy import SandboxPolicy

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEPLOYMENT_MANIFESTS = (
    REPOSITORY_ROOT / "kubernetes" / "deployment.yaml",
    REPOSITORY_ROOT / "kubernetes" / "problem-proposal-deployment.yaml",
)


def _container_environment(manifest_path: Path) -> dict[str, str]:
    deployment = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    return {
        item["name"]: item["value"]
        for item in container.get("env", [])
        if "value" in item
    }


def test_disposable_worker_replaces_parent_native_thread_overrides(
    monkeypatch, tmp_path
):
    for name in NATIVE_THREAD_ENVIRONMENT:
        monkeypatch.setenv(name, "99")

    environment = CustomEvaluator._build_sanitized_environment(tmp_path)

    assert {
        name: environment[name] for name in NATIVE_THREAD_ENVIRONMENT
    } == NATIVE_THREAD_ENVIRONMENT


def test_nested_worker_uses_the_same_native_thread_limits(tmp_path):
    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir()
    policy = SandboxPolicy(
        scratch_root=scratch_root,
        data_roots=[],
        runtime_roots=[],
        forbidden_paths=[],
        project_root=tmp_path / "project",
        allow_python_subprocess=True,
    )

    environment = policy._nested_environment()

    assert {
        name: environment[name] for name in NATIVE_THREAD_ENVIRONMENT
    } == NATIVE_THREAD_ENVIRONMENT


def test_workers_force_offline_bounded_model_runtime(monkeypatch, tmp_path):
    for name in MODEL_RUNTIME_ENVIRONMENT:
        monkeypatch.setenv(name, "unsafe-parent-value")

    disposable_environment = CustomEvaluator._build_sanitized_environment(tmp_path)
    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir()
    policy = SandboxPolicy(
        scratch_root=scratch_root,
        data_roots=[],
        runtime_roots=[],
        forbidden_paths=[],
        project_root=tmp_path / "project",
        allow_python_subprocess=True,
    )
    nested_environment = policy._nested_environment()

    for environment, expected_cache_root in (
        (disposable_environment, tmp_path),
        (nested_environment, scratch_root),
    ):
        assert {
            name: environment[name] for name in MODEL_RUNTIME_ENVIRONMENT
        } == MODEL_RUNTIME_ENVIRONMENT
        assert environment["HF_HOME"] == str(expected_cache_root / ".model-cache")


def test_linux_process_limit_retains_native_and_nested_worker_headroom(monkeypatch):
    applied_limits = {}
    monkeypatch.setattr(custom_evaluator_worker.sys, "platform", "linux")
    monkeypatch.setattr(
        custom_evaluator_worker,
        "_set_limit",
        lambda _resource, name, soft, hard: applied_limits.__setitem__(
            name, (soft, hard)
        ),
    )

    custom_evaluator_worker._apply_resource_limits(
        timeout_seconds=30,
        memory_limit_mb=3072,
    )

    assert applied_limits["RLIMIT_NPROC"] == (128, 128)


def test_fresh_numpy_and_pandas_import_with_worker_environment(tmp_path):
    environment = CustomEvaluator._build_sanitized_environment(tmp_path)
    command = """
import os
import numpy as np
import pandas as pd

expected = {
    "OMP_NUM_THREADS": "4",
    "OMP_THREAD_LIMIT": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "NUMEXPR_NUM_THREADS": "4",
    "NUMEXPR_MAX_THREADS": "4",
    "VECLIB_MAXIMUM_THREADS": "4",
    "BLIS_NUM_THREADS": "4",
}
assert all(os.environ.get(name) == value for name, value in expected.items())
assert np.asarray([1, 2, 3]).sum() == 6
assert pd.DataFrame({"value": [1, 2, 3]})["value"].sum() == 6
"""

    completed = subprocess.run(
        [sys.executable, "-I", "-c", command],
        env=environment,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "pthread_create failed" not in completed.stderr


def test_record_only_worker_imports_numpy_and_pandas_without_thread_pools(tmp_path):
    environment = CustomEvaluator._build_sanitized_environment(tmp_path)
    command = """
import os
import sys
sys.path.insert(0, sys.argv[1])
from app.evaluator.engines.custom_evaluator_worker import _configure_worker_threads

request = {"mode": "paths", "predictions": [{"id": 1}], "ground_truth": [{"id": 1}]}
_configure_worker_threads({"pandas", "math"})
os.environ["RO_OAI_CUSTOM_EVALUATOR_IMPORTS"] = "pandas,math"
from app.evaluator.engines.custom_evaluator import NATIVE_THREAD_ENVIRONMENT
import numpy as np
import pandas as pd

assert set(NATIVE_THREAD_ENVIRONMENT.values()) == {"1"}
assert all(os.environ[k] == "1" for k in NATIVE_THREAD_ENVIRONMENT)
assert np.dot([1, 2], [2, 1]) == 4
assert pd.DataFrame(request["predictions"])["id"].sum() == 1
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", command, str(REPOSITORY_ROOT)],
        env=environment,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "pthread_create failed" not in result.stderr
    assert NATIVE_THREAD_ENVIRONMENT["OPENBLAS_NUM_THREADS"] == "4"


def test_zip_worker_scores_without_extra_native_threads(tmp_path):
    predictions = tmp_path / "predictions"
    truth = tmp_path / "truth"
    predictions.mkdir()
    truth.mkdir()
    (predictions / "predictions.json").write_text("[0, 1]", encoding="utf-8")

    evaluator = CustomEvaluator()
    evaluator.load_script("""
import json
import os

def compute_scores(extraction_path, ground_truth_path):
    with open(os.path.join(extraction_path, "predictions.json")) as f:
        assert json.load(f) == [0, 1]
    assert os.getenv("OPENBLAS_NUM_THREADS") == "1"
    assert os.getenv("NUMEXPR_NUM_THREADS") == "1"
    return 100.0, 1.0, 100.0, 1.0
""")
    scores = evaluator.execute_with_paths(
        extraction_path=str(predictions), ground_truth_path=str(truth)
    )

    assert scores["main"].complete_score == 100
    assert NATIVE_THREAD_ENVIRONMENT["OPENBLAS_NUM_THREADS"] == "4"


@pytest.mark.parametrize("module", ["torch", "safetensors", "transformers"])
def test_model_workers_keep_native_policy(module, monkeypatch):
    from app.core import native_threads

    original = native_threads.NATIVE_THREAD_ENVIRONMENT
    monkeypatch.setattr(native_threads, "NATIVE_THREAD_ENVIRONMENT", original)
    custom_evaluator_worker._configure_worker_threads({module})
    assert native_threads.NATIVE_THREAD_ENVIRONMENT is original


def test_torch_receives_explicit_intra_and_interop_limits():
    class FakeTorch:
        intra_threads = None
        interop_threads = None

        def set_num_threads(self, value):
            self.intra_threads = value

        def set_num_interop_threads(self, value):
            self.interop_threads = value

    torch = FakeTorch()

    configure_torch_threads(torch)

    assert torch.intra_threads == NATIVE_THREAD_COUNT
    assert torch.interop_threads == TORCH_INTEROP_THREAD_COUNT


@pytest.mark.skipif(
    not (REPOSITORY_ROOT / "Dockerfile").exists(),
    reason="Operational container definitions are not part of the public source tree",
)
def test_container_and_kubernetes_set_limits_before_application_imports():
    dockerfile = (REPOSITORY_ROOT / "Dockerfile").read_text(encoding="utf-8")
    for name, value in NATIVE_THREAD_ENVIRONMENT.items():
        assert f"{name}={value}" in dockerfile
    for name, value in MODEL_RUNTIME_ENVIRONMENT.items():
        assert f"{name}={value}" in dockerfile

    for manifest_path in DEPLOYMENT_MANIFESTS:
        environment = _container_environment(manifest_path)
        assert {
            name: environment[name] for name in NATIVE_THREAD_ENVIRONMENT
        } == NATIVE_THREAD_ENVIRONMENT


@pytest.mark.skipif(
    not all(path.exists() for path in DEPLOYMENT_MANIFESTS),
    reason="Operational deployment definitions are not part of the public source tree",
)
def test_live_evaluator_has_a_dedicated_real_uid():
    live = yaml.safe_load(DEPLOYMENT_MANIFESTS[0].read_text(encoding="utf-8"))
    proposal = yaml.safe_load(DEPLOYMENT_MANIFESTS[1].read_text(encoding="utf-8"))
    live_security = live["spec"]["template"]["spec"]["securityContext"]
    proposal_security = proposal["spec"]["template"]["spec"]["securityContext"]

    # Backend JVM threads count against the task limit of UID 10001.
    assert live_security["runAsUser"] == 10003
    assert live_security["runAsGroup"] == 10003
    assert live_security["fsGroup"] == 10003
    assert proposal_security["runAsUser"] == 10002
    assert proposal_security["runAsGroup"] == 10002
    assert proposal_security["fsGroup"] == 10002
    assert proposal_security["runAsUser"] != live_security["runAsUser"]
