"""One job of a problem package: a solution is run, then scored like a submission."""

import asyncio
import errno
import hashlib
import io
import tempfile
import textwrap
import time
import zipfile
from uuid import uuid4

import numpy as np
import pytest

from app.core.config import settings
from app.core.output_logger import OutputLogger
from app.evaluator.providers.remote_url import RemoteURLProvider
from app.evaluator.schemas.cache import FileMetadata
from app.evaluator.solutions import runner, service
from app.evaluator.solutions.landlock import abi_version
from app.evaluator.solutions.runner import SolutionFailure
from app.evaluator.solutions.service import handle_package_solution

CONTRACT_HASH = "c" * 64
BASE = "https://storage.example/package/"

needs_sandbox = pytest.mark.skipif(
    abi_version() < 1, reason="the kernel does not offer Landlock"
)

EVALUATOR = """
def compute_scores(predictions_df, ground_truth_df):
    merged = ground_truth_df.merge(predictions_df, on="id")
    accuracy = float((merged["answer"] == merged["prediction"]).mean())
    half = merged.iloc[: len(merged) // 2]
    partial = float((half["answer"] == half["prediction"]).mean())
    print("scoring", len(merged), "rows")
    return partial * 100, partial, accuracy * 100, accuracy
"""

SOLUTION = """
import sys
import pandas as pd
test = pd.read_csv(sys.argv[1] + "/test.csv")
test["prediction"] = (test["value"] > 0).astype(int)
test[["id", "prediction"]].to_csv(sys.argv[2], index=False)
print("predicted", len(test))
"""


def archive(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as writer:
        for name, content in files.items():
            writer.writestr(name, content)
    return buffer.getvalue()


class Package:
    """A small package and the storage it is downloaded from."""

    def __init__(self, monkeypatch):
        self.files = {
            "dataset.zip": archive({"test.csv": "id,value\n1,5\n2,-1\n3,2\n4,-3\n"}),
            "ground_truth.csv": b"id,answer\n1,1\n2,0\n3,1\n4,1\n",
            "evaluator.py": EVALUATOR.encode(),
            "model.py": SOLUTION.encode(),
        }
        self.downloaded = []
        self.published = []

        async def fetch(_, url):
            name = url.removeprefix(BASE)
            self.downloaded.append(name)
            return self.files[name]

        async def metadata(_, url):
            content = self.files[url.removeprefix(BASE)]
            return FileMetadata(
                etag=None,
                last_modified=None,
                size=len(content),
                content_hash=hashlib.sha256(content).hexdigest(),
            )

        monkeypatch.setattr(RemoteURLProvider, "fetch_dataset", fetch)
        monkeypatch.setattr(RemoteURLProvider, "get_file_metadata", metadata)

    def message(self, **changes):
        def file(name):
            return {
                "url": BASE + name,
                "sha256": hashlib.sha256(self.files[name]).hexdigest(),
            }

        message = {
            "protocol_version": 1,
            "request_id": str(uuid4()),
            "contract_version": "1",
            "contract_hash": CONTRACT_HASH,
            "submission_format": "csv",
            "ground_truth": file("ground_truth.csv"),
            "ground_truth_format": "csv",
            "evaluator": file("evaluator.py"),
            "dataset": file("dataset.zip"),
            "routing": "automatic",
            "subtasks": [],
            "split_seed": 0,
            "solution": {
                "id": "threshold",
                "kind": "python",
                "entry": "threshold/model.py",
                "files": [{**file("model.py"), "path": "threshold/model.py"}],
                "runtime_profile": "python-ml-v1",
                "invocation": "arguments",
                "output": "predictions/threshold.csv",
            },
        }
        solution = changes.pop("solution", {})
        message["solution"].update(solution)
        message.update(changes)
        return message

    async def publish(self, response):
        self.published.append(response)

    async def run(self, *, redelivered=False, **changes):
        await handle_package_solution(
            self.message(**changes), redelivered=redelivered, publish=self.publish
        )
        return self.published[-1]


@pytest.fixture
def package(monkeypatch, tmp_path):
    # pytest replaces stdout and stderr between tests. A preceding evaluation
    # can leave the class flag set even though its stream wrappers are gone.
    monkeypatch.setattr(OutputLogger, "_streams_installed", False)
    monkeypatch.setattr(settings, "PROBLEM_PROPOSAL_CONTRACT_HASH", CONTRACT_HASH)
    monkeypatch.setattr(settings, "RABBITMQ_QUEUE_MODE", "problem_proposals")
    monkeypatch.setattr(settings, "SOLUTION_TIMEOUT_SECONDS", 60)
    monkeypatch.setattr(settings, "SOLUTION_MAX_PROCESSES", 2048)
    monkeypatch.setattr(settings, "CACHE_DIR", str(tmp_path))
    return Package(monkeypatch)


@pytest.fixture
def fake_run(monkeypatch):
    """Stands in for the sandbox where a test is about what happens around it."""

    def install(output=b"", failure=None):
        def run_solution(**arguments):
            arguments["run"].stdout = "from the solution"
            if failure:
                raise failure
            return output

        monkeypatch.setattr(service, "run_solution", run_solution)

    return install


@needs_sandbox
@pytest.mark.asyncio
async def test_a_solution_is_run_and_scored_like_a_submission(package):
    response = await package.run()

    assert response["status"] == "completed", response
    assert response["evaluation"]["complete_score"] == 75.0
    assert response["evaluation"]["complete_metric"] == 0.75
    assert response["evaluation"]["partial_score"] == 100.0
    assert "scoring 4 rows" in response["evaluation"]["stdout"]
    assert response["solution"]["stdout"] == "predicted 4\n"
    assert response["solution"]["exit_code"] == 0
    expected = b"id,prediction\n1,1\n2,0\n3,1\n4,0\n"
    assert response["solution"]["output_sha256"] == hashlib.sha256(expected).hexdigest()
    assert response["runtime"]["profile"] == "python-ml-v1"
    assert "pandas" in response["runtime"]["packages"]


@needs_sandbox
@pytest.mark.asyncio
async def test_a_bash_solution_with_several_files(package):
    package.files["run.sh"] = b'exec python "${0%/*}/model.py" "$1" "$2"\n'
    message = package.message()
    files = message["solution"]["files"] + [
        {"url": BASE + "run.sh", "path": "threshold/run.sh"}
    ]
    response = await package.run(
        solution={
            "kind": "bash",
            "entry": "threshold/run.sh",
            "files": files,
            "runtime_profile": "python-ml-bash-v1",
        }
    )

    assert response["status"] == "completed", response
    assert response["evaluation"]["complete_score"] == 75.0


@pytest.mark.asyncio
async def test_the_ground_truth_is_downloaded_only_after_the_solution_ended(
    package, monkeypatch
):
    seen = []

    def run_solution(**_):
        seen.extend(package.downloaded)
        return b"id,prediction\n1,1\n2,0\n3,1\n4,1\n"

    monkeypatch.setattr(service, "run_solution", run_solution)
    response = await package.run()

    assert response["status"] == "completed"
    assert "dataset.zip" in seen
    assert "ground_truth.csv" not in seen
    assert "ground_truth.csv" in package.downloaded


@pytest.mark.asyncio
async def test_zero_points_are_a_result_and_a_wrong_shape_is_not(package, fake_run):
    fake_run(b"id,prediction\n1,0\n2,1\n3,0\n4,0\n")
    zero = await package.run()
    fake_run(b"id,prediction\n1,1\n")
    short = await package.run()

    assert zero["status"] == "completed"
    assert zero["evaluation"]["complete_score"] == 0.0
    assert (short["status"], short["reason"]) == ("invalid_submission", "OUTPUT_SHAPE")
    assert "complete_score" not in short["evaluation"]


@pytest.mark.asyncio
async def test_an_output_that_is_not_the_declared_format(package, fake_run):
    fake_run(b"\xff\xfe\x00not text")
    response = await package.run()

    assert (response["status"], response["reason"]) == (
        "invalid_submission",
        "OUTPUT_FORMAT",
    )


@pytest.mark.parametrize(
    "result",
    [
        "1.0, 1.0, 1.0",
        "float('nan'), 1.0, 1.0, 1.0",
        "1.0, 1.0, float('inf'), 1.0",
        "1.0, 1.0, 100.5, 1.0",
        "-0.5, 1.0, 1.0, 1.0",
        "'ten', 1.0, 1.0, 1.0",
    ],
)
@pytest.mark.asyncio
async def test_results_outside_the_contract_fail_the_evaluator(
    package, fake_run, result
):
    package.files["evaluator.py"] = (
        f"def compute_scores(predictions_df, ground_truth_df):\n    return {result}\n"
    ).encode()
    fake_run(b"id,prediction\n1,0\n2,1\n3,0\n4,0\n")
    response = await package.run()

    assert (response["status"], response["reason"]) == (
        "evaluator_error",
        "EVALUATOR_FAILED",
    )


@pytest.mark.asyncio
async def test_what_rounding_adds_is_not_a_mistake(package, fake_run):
    package.files["evaluator.py"] = textwrap.dedent("""
        def compute_scores(predictions_df, ground_truth_df):
            score = (0.2 + 0.4 + 0.3 + 0.1) * 100
            assert score > 100
            return score, 1.0, score, 1.0
        """).encode()
    fake_run(b"id,prediction\n1,0\n2,1\n3,0\n4,0\n")
    response = await package.run()

    assert response["status"] == "completed"
    assert response["evaluation"]["complete_score"] == 100.0


BY_SUBTASK = textwrap.dedent("""
    def subtask1(predictions_df, ground_truth_df):
        return 40.0, 1.0, 40.0, 1.0

    def subtask2(predictions_df, ground_truth_df):
        return 60.0, 1.0, 60.0, 1.0

    def compute_scores(predictions_df, ground_truth_df):
        return 100.0, 1.0, 100.0, 1.0
    """).encode()


@pytest.mark.asyncio
async def test_lost_rows_of_a_subtask_are_not_a_weak_result(package, fake_run):
    package.files["evaluator.py"] = BY_SUBTASK
    package.files["ground_truth.csv"] = (
        b"subtaskID,id,answer\n1,1,1\n1,2,0\n2,3,1\n2,4,1\n"
    )
    subtasks = [{"function": "subtask1"}, {"function": "subtask2"}]
    fake_run(b"subtaskID,id,answer\n1,1,1\n1,2,0\n2,3,1\n")
    lost = await package.run(subtasks=subtasks)
    # Leaving a whole subtask out is a choice, and costs its points.
    fake_run(b"subtaskID,id,answer\n1,1,1\n1,2,0\n")
    skipped = await package.run(subtasks=subtasks)

    assert (lost["status"], lost["reason"]) == ("invalid_submission", "OUTPUT_SHAPE")
    assert "Subtask 2 has 1 predictions" in lost["message"]
    assert skipped["status"] == "completed"
    assert skipped["evaluation"]["subtasks"]["subtask2"]["complete_score"] == 0.0


@pytest.mark.asyncio
async def test_a_ground_truth_without_subtasks_is_the_packages_mistake(
    package, fake_run
):
    package.files["evaluator.py"] = BY_SUBTASK
    fake_run(b"subtaskID,id,answer\n1,1,1\n1,2,0\n2,3,1\n2,4,1\n")
    response = await package.run(
        subtasks=[{"function": "subtask1"}, {"function": "subtask2"}]
    )

    assert (response["status"], response["reason"]) == (
        "evaluator_error",
        "EVALUATOR_FAILED",
    )
    assert "subtaskID column" in response["message"]


@pytest.mark.asyncio
async def test_a_declared_subtask_that_breaks_fails_the_evaluator(package, fake_run):
    package.files["evaluator.py"] = textwrap.dedent("""
        SUBTASK_ID_ROUTING = False

        def compute_scores(predictions_df, ground_truth_df):
            return 1.0, 1.0, 1.0, 1.0

        def subtask1(predictions_df, ground_truth_df):
            return 40.0, 1.0, 40.0, 1.0

        def subtask2(predictions_df, ground_truth_df):
            raise KeyError("column")
        """).encode()
    fake_run(b"id,prediction\n1,0\n2,1\n3,0\n4,0\n")
    broken = await package.run(
        routing="manual",
        subtasks=[{"function": "subtask1"}, {"function": "subtask2"}],
    )
    package.files["evaluator.py"] = package.files["evaluator.py"].replace(
        b'raise KeyError("column")', b"return 60.0, 1.0, 60.0, 1.0"
    )
    working = await package.run(
        routing="manual",
        subtasks=[{"function": "subtask1"}, {"function": "subtask2"}],
    )

    assert broken["status"] == "evaluator_error"
    assert "subtask2" in broken["message"]
    assert working["status"] == "completed"
    assert working["evaluation"]["subtasks"]["subtask2"]["complete_score"] == 60.0


@pytest.mark.asyncio
async def test_an_evaluator_unlike_its_manifest_stops_the_job_before_it_runs(
    package, fake_run
):
    fake_run(failure=AssertionError("must not run"))
    response = await package.run(
        routing="manual", subtasks=[{"function": "subtask1", "max_score": 40}]
    )

    assert (response["status"], response["reason"]) == (
        "evaluator_error",
        "EVALUATOR_CONTRACT",
    )
    assert {check["code"] for check in response["checks"] if not check["passed"]} == {
        "EVALUATOR_ROUTING",
        "SUBTASK_FUNCTION",
    }
    assert "ground_truth.csv" not in package.downloaded


@pytest.mark.asyncio
async def test_a_failed_solution_is_reported_with_its_logs(package, fake_run):
    fake_run(
        failure=SolutionFailure(
            "timeout", "SOLUTION_TIMEOUT", "too slow", limit_seconds=60
        )
    )
    response = await package.run()

    assert (response["status"], response["reason"]) == ("timeout", "SOLUTION_TIMEOUT")
    assert response["details"] == {"limit_seconds": 60}
    assert response["solution"]["stdout"] == "from the solution"
    assert "ground_truth.csv" not in package.downloaded


@pytest.mark.asyncio
async def test_a_job_announces_that_it_started(package, fake_run):
    fake_run(b"id,prediction\n1,0\n2,1\n3,0\n4,0\n")
    await package.run()

    assert [response["event"] for response in package.published] == [
        "started",
        "finished",
    ]
    assert len({response["request_id"] for response in package.published}) == 1


@needs_sandbox
@pytest.mark.asyncio
async def test_a_job_that_is_cancelled_leaves_nothing_running(
    package, monkeypatch, tmp_path
):
    """Losing the broker cancels the job, but its thread would go on by itself."""

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    package.files["model.py"] = (
        b"import time; print('here', flush=True); time.sleep(60)"
    )
    started = asyncio.Event()
    original = runner._attend

    def attend(process, spec, run):
        loop.call_soon_threadsafe(started.set)
        original(process, spec, run)

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(runner, "_attend", attend)
    job = asyncio.create_task(package.run())
    await asyncio.wait_for(started.wait(), 20)
    await asyncio.sleep(0.5)

    began = time.monotonic()
    job.cancel()
    # Whoever cancels may lose patience.
    await asyncio.sleep(0.01)
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job

    # All of it is over by the time the worker could take another job.
    assert time.monotonic() - began < 15
    assert not list(tmp_path.glob("solution_*"))
    assert [event["event"] for event in package.published] == ["started"]


@pytest.mark.parametrize("extension", ["npy", "npz"])
@pytest.mark.asyncio
async def test_numpy_outputs_have_the_name_participants_files_have(
    package, fake_run, extension
):
    """An evaluator that opens a fixed name would refuse every participant."""

    content = io.BytesIO()
    if extension == "npy":
        np.save(content, np.array([1.0, 2.0]))
    else:
        np.savez(content, answers=np.array([1.0, 2.0]))
    package.files["ground_truth.csv"] = content.getvalue()
    fake_run(output=content.getvalue())
    package.files["evaluator.py"] = textwrap.dedent(f"""
        from pathlib import Path
        def compute_scores(extraction_path, ground_truth_path):
            names = [path.name for path in Path(extraction_path).iterdir()]
            right = float(names == ["artifact-my_out.{extension}"])
            return right, right, right, right
        """).encode()

    result = await package.run(
        submission_format=extension,
        ground_truth_format=extension,
        solution={"output": f"predictions/my out.{extension}"},
    )

    assert result["status"] == "completed", result
    assert result["evaluation"]["complete_score"] == 1


@pytest.mark.asyncio
async def test_a_job_that_took_its_worker_down_is_not_run_again(package, fake_run):
    fake_run(failure=AssertionError("must not run"))
    response = await package.run(redelivered=True)

    assert [item["event"] for item in package.published] == ["finished"]
    assert (response["status"], response["reason"]) == (
        "infrastructure_error",
        "WORKER_RESTARTED",
    )


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"contract_hash": "d" * 64}, "UNSUPPORTED_CONTRACT"),
        ({"protocol_version": 2}, "INVALID_REQUEST"),
        ({"solution": {"runtime_profile": "python-ml-v9"}}, "UNSUPPORTED_PROFILE"),
        ({"solution": {"runtime_profile": "python-ml-bash-v1"}}, "UNSUPPORTED_PROFILE"),
        ({"solution": {"output": "../escape.csv"}}, "INVALID_REQUEST"),
        ({"solution": {"entry": "threshold/other.py"}}, "INVALID_REQUEST"),
    ],
)
@pytest.mark.asyncio
async def test_requests_this_worker_cannot_serve(package, fake_run, changes, reason):
    fake_run(failure=AssertionError("must not run"))
    response = await package.run(**changes)

    assert (response["status"], response["reason"]) == ("infrastructure_error", reason)


@pytest.mark.asyncio
async def test_a_changed_file_is_not_used(package, fake_run):
    fake_run(failure=AssertionError("must not run"))
    message = package.message()
    message["dataset"]["sha256"] = "0" * 64
    response = await package.run(dataset=message["dataset"])

    assert (response["status"], response["reason"]) == (
        "infrastructure_error",
        "DOWNLOAD_FAILED",
    )


@pytest.mark.parametrize("changed", ["ground_truth.csv", "evaluator.py"])
@pytest.mark.asyncio
async def test_a_file_that_changed_before_the_scoring_is_not_used(
    package, monkeypatch, changed
):
    """Both are read again, or only then, after the solution has run."""

    def run_solution(**_):
        package.files[changed] += b"\n"
        return b"id,prediction\n1,0\n2,1\n3,0\n4,0\n"

    async def no_wait(_):
        pass

    message = package.message()
    monkeypatch.setattr(service, "run_solution", run_solution)
    monkeypatch.setattr(asyncio, "sleep", no_wait)
    await handle_package_solution(message, redelivered=False, publish=package.publish)
    response = package.published[-1]

    assert (response["status"], response["reason"]) == (
        "infrastructure_error",
        "DOWNLOAD_FAILED",
    )


@pytest.mark.asyncio
async def test_a_full_disk_is_not_the_datasets_fault(package, fake_run, monkeypatch):
    def write(*_, **__):
        raise OSError(errno.ENOSPC, "No space left on device")

    fake_run(failure=AssertionError("must not run"))
    monkeypatch.setattr(zipfile.ZipFile, "open", write)
    response = await package.run()

    assert (response["status"], response["reason"]) == (
        "infrastructure_error",
        "SANDBOX_FAILED",
    )


@pytest.mark.asyncio
async def test_datasets_may_hold_any_kind_of_file(package, fake_run):
    package.files["dataset.zip"] = archive({"audio/a.wav": "x", "notes.ipynb": "{}"})
    fake_run(b"id,prediction\n1,0\n2,1\n3,0\n4,0\n")

    assert (await package.run())["status"] == "completed"


@pytest.mark.asyncio
async def test_an_unsafe_dataset_is_refused(package, fake_run):
    package.files["dataset.zip"] = archive({"../outside.csv": "x"})
    fake_run(failure=AssertionError("must not run"))
    response = await package.run()

    assert (response["status"], response["reason"]) == (
        "evaluator_error",
        "DATASET_INVALID",
    )
