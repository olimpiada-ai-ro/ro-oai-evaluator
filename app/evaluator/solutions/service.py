"""One validation job of a problem package: run a solution, score it, report.

A job is one solution. Jobs do not know each other, so a solution that fails never keeps
the others from running. The backend compares the scores with the author's expectations;
here a job only says what happened.
"""

from __future__ import annotations

import asyncio
import errno
import json
import re
import time
from pathlib import Path, PurePosixPath
from typing import Any, Awaitable, Callable, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.core.config import settings
from app.core.logging import get_logger
from app.evaluator.parsers.zip_extractor import ZipExtractionError, ZipExtractor
from app.evaluator.providers.remote_url import RemoteURLProvider
from app.evaluator.schemas.evaluation import (
    MAX_SPLIT_SEED,
    EvaluationRequest,
    EvaluationResponse,
    PredictionFormat,
)
from app.evaluator.solutions.contract import DeclaredEvaluation, check_evaluator
from app.evaluator.solutions.profiles import RUNTIME_PROFILES, describe_runtime
from app.evaluator.solutions.runner import (
    SandboxFailure,
    SolutionFailure,
    SolutionRun,
    SolutionWorkspace,
    run_solution,
    safe_output_path,
    safe_relative_path,
    sha256,
)

logger = get_logger("package_solutions")

PROTOCOL_VERSION = 1

T = TypeVar("T")

#: Errors of the scoring pipeline that are about the solution's output.
_OUTPUT_ERRORS = {
    "DECODING_ERROR",
    "PARSING_ERROR",
    "PREDICTION_PARSING_ERROR",
    "PREDICTIONS_TOO_LARGE",
    "CORRUPTED_ZIP",
    "SECURITY_VIOLATION",
    "EMPTY_ZIP",
    "EXTRACTION_TIMEOUT",
}
#: Errors that are about the package's evaluator or ground truth.
_EVALUATOR_ERRORS = {
    "EVALUATION_ERROR",
    "CUSTOM_EVALUATION_ERROR",
    "CUSTOM_SCRIPT_ERROR",
    "CUSTOM_SCRIPT_TOO_LARGE",
    "MISSING_CUSTOM_EVALUATOR",
    "DATASET_PARSING_ERROR",
    "DATASET_TOO_LARGE",
    "CORRUPTED_GROUND_TRUTH_ZIP",
    "GROUND_TRUTH_SECURITY_VIOLATION",
    "EMPTY_GROUND_TRUTH_ZIP",
    "GROUND_TRUTH_EXTRACTION_TIMEOUT",
}
#: The ground truth or the evaluator did not arrive, or is not the one that was announced.
_DOWNLOAD_ERRORS = {
    "AUTHENTICATION_ERROR",
    "DATASET_NOT_FOUND",
    "DATASOURCE_ERROR",
    "PROVIDER_ERROR",
    "REMOTE_URL_REJECTED",
    "SCRIPT_NOT_FOUND",
}
_PLATFORM_ERRORS = {
    errno.ENOSPC,
    errno.EDQUOT,
    errno.EIO,
    errno.EMFILE,
    errno.ENFILE,
    errno.ENOMEM,
    errno.EROFS,
}


class _Message(BaseModel):
    # A newer backend may send more than this version reads.
    model_config = ConfigDict(extra="ignore")


class PackageFile(_Message):
    url: str = Field(min_length=1, max_length=8192)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class SolutionFile(PackageFile):
    path: str = Field(min_length=1, max_length=512)

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        safe_relative_path(value)
        return value


class SolutionSpec(_Message):
    id: str = Field(min_length=1, max_length=200)
    kind: Literal["python", "bash"]
    entry: str
    files: list[SolutionFile] = Field(min_length=1, max_length=200)
    runtime_profile: str
    invocation: Literal["arguments", "working_directory"]
    output: str

    @field_validator("output")
    @classmethod
    def validate_output(cls, value: str) -> str:
        safe_output_path(value)
        return value


class SubtaskSpec(_Message):
    function: str = Field(pattern=r"^subtask[1-9][0-9]*$")


class PackageSolutionJob(_Message):
    protocol_version: Literal[1]
    request_id: str = Field(min_length=1, max_length=100)
    contract_version: str
    contract_hash: str
    submission_format: PredictionFormat
    ground_truth: PackageFile
    ground_truth_format: PredictionFormat
    evaluator: PackageFile
    dataset: PackageFile
    routing: Literal["automatic", "manual"]
    subtasks: list[SubtaskSpec] = Field(default_factory=list, max_length=100)
    split_seed: int = Field(default=0, ge=0, le=MAX_SPLIT_SEED)
    solution: SolutionSpec


class _JobFailure(Exception):
    """Ends a job early with a status and a reason the backend knows."""

    def __init__(self, status: str, reason: str, message: str, **details: Any):
        super().__init__(message)
        self.status = status
        self.reason = reason
        self.details = details


class _DatasetExtractor(ZipExtractor):
    """Public datasets are bigger than submissions and may hold any kind of file."""

    MAX_EXTRACTED_SIZE_MB = settings.SOLUTION_DATASET_MAX_EXTRACTED_MB
    MAX_SINGLE_FILE_MB = settings.SOLUTION_DATASET_MAX_EXTRACTED_MB
    MAX_FILES = settings.SOLUTION_DATASET_MAX_FILES
    EXTRACTION_TIMEOUT_SECONDS = 180
    ANY_EXTENSION = True


Publisher = Callable[[dict[str, Any]], Awaitable[None]]


async def handle_package_solution(
    message: dict[str, Any], *, redelivered: bool, publish: Publisher
) -> None:
    """Process one job and publish its result; also says when the job starts."""

    request_id = message.get("request_id")
    if not isinstance(request_id, str) or not request_id:
        logger.error("Ignoring a package solution without a request_id")
        return

    response: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "event": "finished",
        "request_id": request_id,
        "evaluator_image_version": settings.EVALUATOR_IMAGE_VERSION,
        "checks": [],
    }
    run = SolutionRun()
    started = time.monotonic()
    try:
        if redelivered:
            # This worker, or the one before it, stopped in the middle of the job. If the
            # solution is what took it down, running it again would do the same forever.
            raise _JobFailure(
                "infrastructure_error",
                "WORKER_RESTARTED",
                "The evaluator restarted while this solution was running",
            )
        job = _parse(message)
        await publish({**response, "event": "started"})
        await _process(job, run, response)
    except (_JobFailure, SolutionFailure) as failure:
        response.update(
            status=failure.status,
            reason=failure.reason,
            message=str(failure),
            details=failure.details,
        )
    except SandboxFailure as failure:
        logger.error("A package solution could not be run", exc_info=True)
        response.update(
            status="infrastructure_error",
            reason="SANDBOX_FAILED",
            message=str(failure),
        )
    except Exception:
        logger.error("A package solution failed unexpectedly", exc_info=True)
        response.update(
            status="infrastructure_error",
            reason="INTERNAL_ERROR",
            message="The evaluator could not process this solution",
        )

    response["solution"] = {
        "exit_code": run.exit_code,
        "duration_ms": run.duration_ms,
        "peak_memory_mb": run.peak_memory_mb,
        "stdout": run.stdout,
        "stderr": run.stderr,
        "incidents": run.incidents,
        **response.get("solution", {}),
    }
    response["processing_time_ms"] = int((time.monotonic() - started) * 1000)
    logger.info(
        "Package solution processed",
        extra={
            "request_id": request_id,
            "status": response["status"],
            "reason": response.get("reason"),
            "processing_time_ms": response["processing_time_ms"],
        },
    )
    await publish(response)


def _parse(message: dict[str, Any]) -> PackageSolutionJob:
    try:
        job = PackageSolutionJob.model_validate(message)
    except ValidationError as exc:
        fields = ", ".join(
            ".".join(str(part) for part in error["loc"]) for error in exc.errors()
        )
        raise _JobFailure(
            "infrastructure_error",
            "INVALID_REQUEST",
            f"The evaluator does not understand this request ({fields})",
        ) from exc

    if (
        job.contract_version != settings.PROBLEM_PROPOSAL_CONTRACT_VERSION
        or job.contract_hash != settings.PROBLEM_PROPOSAL_CONTRACT_HASH
    ):
        raise _JobFailure(
            "infrastructure_error",
            "UNSUPPORTED_CONTRACT",
            "The evaluator implements another version of the evaluator contract",
        )
    profile = RUNTIME_PROFILES.get(job.solution.runtime_profile)
    if profile is None or profile.kind != job.solution.kind:
        raise _JobFailure(
            "infrastructure_error",
            "UNSUPPORTED_PROFILE",
            f"The evaluator has no runtime profile {job.solution.runtime_profile} "
            f"for {job.solution.kind} solutions",
        )
    if job.solution.entry not in {file.path for file in job.solution.files}:
        raise _JobFailure(
            "infrastructure_error",
            "INVALID_REQUEST",
            "The solution's script is not among its files",
        )
    return job


async def _process(
    job: PackageSolutionJob, run: SolutionRun, response: dict[str, Any]
) -> None:
    response["runtime"] = describe_runtime(
        RUNTIME_PROFILES[job.solution.runtime_profile]
    )

    async with RemoteURLProvider() as provider:
        evaluator = await _download(provider, job.evaluator, "evaluator")
        report = check_evaluator(
            evaluator,
            DeclaredEvaluation(
                submission_format=job.submission_format.value,
                ground_truth_format=job.ground_truth_format.value,
                routing=job.routing,
                subtask_functions=tuple(subtask.function for subtask in job.subtasks),
            ),
        )
        response["checks"] = report.checks
        if not report.passed:
            raise _JobFailure(
                "evaluator_error",
                "EVALUATOR_CONTRACT",
                "The evaluator does not match the package's manifest",
            )

        await _finish(asyncio.to_thread(SolutionWorkspace.remove_leftovers))
        workspace = SolutionWorkspace()
        try:
            await _prepare(provider, job, workspace)
            output = await _finish(
                asyncio.to_thread(
                    run_solution,
                    workspace=workspace,
                    kind=job.solution.kind,
                    entry=job.solution.entry,
                    invocation=job.solution.invocation,
                    output=job.solution.output,
                    run=run,
                ),
                stop=run.stop,
            )
        finally:
            await _finish(asyncio.to_thread(workspace.remove))

    # The solution's processes and directories are gone; only now is the ground truth
    # fetched, by the pipeline that scores participants.
    response["solution"] = {
        "output_sha256": sha256(output),
        "output_size_bytes": len(output),
    }
    await _score(job, output, response)


async def _finish(work: Awaitable[T], *, stop: Callable[[], None] | None = None) -> T:
    """Wait for something that goes on even when nobody waits for it.

    Losing the connection to the broker cancels a job, but not the threads and processes
    it started. They are told to stop, and waited for, before their directories are
    removed and the worker takes another job.
    """

    task = asyncio.ensure_future(work)
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError as exc:
            if cancelled is None and stop is not None:
                asyncio.get_running_loop().run_in_executor(None, stop)
            cancelled = exc
    if cancelled is not None:
        if not task.cancelled():
            task.exception()  # Looked at, so that it is not reported as forgotten.
        raise cancelled
    return task.result()


async def _prepare(
    provider: RemoteURLProvider, job: PackageSolutionJob, workspace: SolutionWorkspace
) -> None:
    for file in job.solution.files:
        workspace.add_code(
            file.path, await _download(provider, file, f"solution file {file.path}")
        )
    archive = await _download(provider, job.dataset, "dataset")
    try:
        await _finish(asyncio.to_thread(_extract_dataset, archive, workspace))
    except ZipExtractionError as exc:
        if _is_platform_failure(exc):
            raise SandboxFailure(f"The dataset could not be extracted: {exc}") from exc
        raise _JobFailure(
            "evaluator_error",
            "DATASET_INVALID",
            f"The public dataset could not be extracted: {exc}",
        ) from exc


def _extract_dataset(archive: bytes, workspace: SolutionWorkspace) -> None:
    extracted = _DatasetExtractor(temp_dir=str(workspace.root)).extract(archive)
    # Same file system, so this is a rename and costs no second copy.
    workspace.data.rmdir()
    Path(extracted).rename(workspace.data)
    workspace.remember_inputs()


def _is_platform_failure(exc: BaseException) -> bool:
    """Whether the node, and not the archive, kept it from being extracted."""

    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, OSError) and cause.errno in _PLATFORM_ERRORS:
            return True
        cause = cause.__cause__ or cause.__context__
    return False


async def _download(provider: RemoteURLProvider, file: PackageFile, what: str) -> bytes:
    delays = (1, 3, 10)
    for attempt in range(len(delays) + 1):
        try:
            content = await provider.fetch_dataset(file.url)
            break
        except Exception as exc:
            if attempt == len(delays):
                raise _JobFailure(
                    "infrastructure_error",
                    "DOWNLOAD_FAILED",
                    f"The {what} could not be downloaded",
                ) from exc
            await asyncio.sleep(delays[attempt])
    if file.sha256 is not None and sha256(content) != file.sha256:
        raise _JobFailure(
            "infrastructure_error",
            "DOWNLOAD_FAILED",
            f"The {what} does not match its checksum",
        )
    return content


def _uploaded_name(output: str) -> str:
    """The name that the file would have if a participant had uploaded it."""

    return "artifact-" + re.sub(r"[^a-zA-Z0-9._-]", "_", PurePosixPath(output).name)


async def _score(
    job: PackageSolutionJob, output: bytes, response: dict[str, Any]
) -> None:
    from app.evaluator.services.evaluation_service import (
        PackageOutput,
        evaluation_service,
    )

    request = EvaluationRequest(
        request_id=job.request_id,
        datasource_provider="remote_url",
        dataset_path=job.ground_truth.url,
        prediction_format=job.submission_format,
        evaluation_script_path=job.evaluator.url,
        split_seed=job.split_seed,
    )
    started = time.monotonic()
    result = await _finish(
        evaluation_service.evaluate(
            request,
            job.request_id,
            job.request_id,
            time.time(),
            package=PackageOutput(
                content=output,
                name=_uploaded_name(job.solution.output),
                checksums={
                    file.url: file.sha256
                    for file in (job.ground_truth, job.evaluator)
                    if file.sha256 is not None
                },
            ),
        )
    )
    evaluation: dict[str, Any] = {
        "duration_ms": int((time.monotonic() - started) * 1000)
    }
    response["evaluation"] = evaluation

    if not isinstance(result, EvaluationResponse):
        error = json.loads(result.body.decode("utf-8"))
        evaluation.update(
            stdout=error.get("stdout", ""), stderr=error.get("stderr", "")
        )
        raise _scoring_failure(error)

    evaluation.update(stdout=result.stdout, stderr=result.stderr)
    if result._shape_rejected:
        # The pipeline gives a participant zero points here. In a package that zero must
        # not pass for the score of a weak baseline.
        raise _JobFailure(
            "invalid_submission",
            "OUTPUT_SHAPE",
            result.stderr.strip() or "The output does not have the expected rows",
        )
    metrics = result.metrics
    evaluation.update(
        partial_score=metrics.partial_score,
        partial_metric=metrics.partial_metric,
        complete_score=metrics.complete_score,
        complete_metric=metrics.complete_metric,
        subtasks={
            name: {
                "partial_score": subtask.partial_score,
                "partial_metric": subtask.partial_metric,
                "complete_score": subtask.complete_score,
                "complete_metric": subtask.complete_metric,
            }
            for name, subtask in (result.subtasks_metrics or {}).items()
        },
    )
    response["status"] = "completed"


def _scoring_failure(error: dict[str, Any]) -> _JobFailure:
    code = str(error.get("error") or "UNKNOWN_ERROR")
    details = error.get("details") or {}
    reason = next(
        (
            str(details[key])
            for key in ("evaluation_error", "parsing_error", "security_error", "error")
            if details.get(key)
        ),
        str(error.get("message") or code),
    )
    if code in _OUTPUT_ERRORS:
        return _JobFailure("invalid_submission", "OUTPUT_FORMAT", reason, code=code)
    if code in _EVALUATOR_ERRORS:
        return _JobFailure("evaluator_error", "EVALUATOR_FAILED", reason, code=code)
    if code in _DOWNLOAD_ERRORS:
        return _JobFailure("infrastructure_error", "DOWNLOAD_FAILED", reason, code=code)
    return _JobFailure("infrastructure_error", "SCORING_FAILED", reason, code=code)
