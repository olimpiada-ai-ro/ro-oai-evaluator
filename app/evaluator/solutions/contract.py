"""Checks a package's evaluator against what its manifest declares, without running it.

Everything here reads the script's syntax tree. A failed check stops the validation before
any solution runs, with a code the report can explain.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Iterable

from app.evaluator.engines.custom_evaluator import (
    SPLIT_SEED_PARAMETER,
    CustomEvaluationError,
    CustomEvaluator,
)

_NUMPY_FORMATS = {"npy", "npz"}


@dataclass(frozen=True)
class DeclaredEvaluation:
    """The part of the manifest the script has to agree with."""

    submission_format: str
    ground_truth_format: str
    routing: str
    subtask_functions: tuple[str, ...] = ()


@dataclass
class ContractReport:
    checks: list[dict[str, object]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(
            check["level"] == "error" and not check["passed"] for check in self.checks
        )

    def add(
        self,
        code: str,
        passed: bool,
        message: str,
        *,
        level: str = "error",
        subject: str = "",
    ) -> None:
        self.checks.append(
            {
                "code": code,
                "passed": passed,
                "level": level,
                "subject": subject,
                "message": message,
            }
        )


def check_evaluator(source: bytes, declared: DeclaredEvaluation) -> ContractReport:
    report = ContractReport()
    try:
        script = source.decode("utf-8")
    except UnicodeDecodeError as exc:
        report.add("EVALUATOR_ENCODING", False, f"The evaluator is not UTF-8: {exc}")
        return report

    evaluator = CustomEvaluator()
    try:
        evaluator.load_script(script)
    except CustomEvaluationError as exc:
        report.add("EVALUATOR_COMPILES", False, str(exc))
        return report
    report.add("EVALUATOR_COMPILES", True, "The evaluator compiles")

    tree = ast.parse(script)
    _check_function(report, tree, "compute_scores", declared)
    _check_routing(report, evaluator, declared)
    _check_subtasks(report, tree, evaluator, declared)
    return report


def _check_function(
    report: ContractReport, tree: ast.Module, name: str, declared: DeclaredEvaluation
) -> None:
    function = _top_level_function(tree, name)
    if function is None:
        if name in _top_level_names(tree):
            # Built or imported by the script: only running it can tell.
            report.add(
                "EVALUATOR_FUNCTION",
                True,
                f"{name} is defined indirectly and is checked when it runs",
                subject=name,
            )
            return
        report.add(
            "EVALUATOR_FUNCTION",
            False,
            f"The evaluator does not define {name}",
            subject=name,
        )
        return
    if isinstance(function, ast.AsyncFunctionDef):
        report.add(
            "EVALUATOR_FUNCTION",
            False,
            f"{name} must be an ordinary function, not an async one",
            subject=name,
        )
        return
    problem = _signature_problem(function, declared)
    report.add(
        "EVALUATOR_SIGNATURE" if problem else "EVALUATOR_FUNCTION",
        problem is None,
        problem or f"{name} is defined with a supported signature",
        subject=name,
    )


def _signature_problem(
    function: ast.FunctionDef, declared: DeclaredEvaluation
) -> str | None:
    """Why the pipeline could not call the function, or None when it can."""

    arguments = function.args
    positional = [*arguments.posonlyargs, *arguments.args]
    names = [argument.arg for argument in positional]
    if len(names) < 2:
        return f"{function.name} must take the predictions and the ground truth"
    if arguments.posonlyargs:
        return f"{function.name} must accept its parameters by name"

    required = set(names[: len(names) - len(arguments.defaults)]) | {
        argument.arg
        for argument, default in zip(
            arguments.kwonlyargs, arguments.kw_defaults, strict=True
        )
        if default is None
    }
    # The pipeline fills in one submission and one ground truth parameter, by name when
    # it knows the name and by position otherwise.
    submission = next(
        (name for name in ("extraction_path", "predictions_df") if name in names),
        names[0],
    )
    ground_truth = next(
        (name for name in ("ground_truth_path", "ground_truth_df") if name in names),
        names[1],
    )
    extra = required - {submission, ground_truth, SPLIT_SEED_PARAMETER}
    if extra:
        return f"{function.name} has parameters nothing fills in: " + ", ".join(
            sorted(extra)
        )

    submission_is_path, ground_truth_is_path = _handed_over_as_paths(declared)
    if submission == "extraction_path" and not submission_is_path:
        return (
            f"{function.name} expects extraction_path, but the submission format "
            f"is {declared.submission_format}"
        )
    if ground_truth == "ground_truth_path" and not ground_truth_is_path:
        return (
            f"{function.name} expects ground_truth_path, but the ground truth format "
            f"is {declared.ground_truth_format}"
        )
    return None


def _handed_over_as_paths(declared: DeclaredEvaluation) -> tuple[bool, bool]:
    """Whether the pipeline gives a script a directory for each side, not a table."""

    formats = (declared.submission_format, declared.ground_truth_format)
    if "zip" in formats:
        return formats[0] == "zip", formats[1] == "zip"
    # Without an archive, one NumPy file is enough for both sides to become directories.
    numpy = any(name in _NUMPY_FORMATS for name in formats)
    return numpy, numpy


def _check_routing(
    report: ContractReport, evaluator: CustomEvaluator, declared: DeclaredEvaluation
) -> None:
    found = "automatic" if evaluator.is_subtask_id_routing_enabled() else "manual"
    matches = found == declared.routing
    report.add(
        "EVALUATOR_ROUTING",
        matches,
        (
            f"Subtask routing is {found}, as declared"
            if matches
            else f"The manifest declares {declared.routing} subtask routing, but the "
            f"evaluator uses {found} routing (SUBTASK_ID_ROUTING)"
        ),
        subject=found,
    )


def _check_subtasks(
    report: ContractReport,
    tree: ast.Module,
    evaluator: CustomEvaluator,
    declared: DeclaredEvaluation,
) -> None:
    defined = evaluator.get_subtask_function_names()
    for name in declared.subtask_functions:
        if name not in defined:
            report.add(
                "SUBTASK_FUNCTION",
                False,
                f"The manifest declares {name}, but the evaluator does not define it",
                subject=name,
            )
            continue
        _check_function(report, tree, name, declared)
    for name in _without(defined, declared.subtask_functions):
        report.add(
            "SUBTASK_UNDECLARED",
            False,
            f"The evaluator defines {name}, but the manifest does not declare it",
            level="warning",
            subject=name,
        )


def _without(names: Iterable[str], excluded: Iterable[str]) -> list[str]:
    left_out = set(excluded)
    return [name for name in names if name not in left_out]


def _top_level_function(
    tree: ast.Module, name: str
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    found = None
    for node in tree.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ):
            found = node
    return found


def _top_level_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                names.update(
                    child.id
                    for child in ast.walk(target)
                    if isinstance(child, ast.Name)
                )
        elif isinstance(node, (ast.If, ast.Try, ast.With)):
            names.update(_top_level_names(ast.Module(body=node.body, type_ignores=[])))
            names.update(
                inner.name
                for inner in node.body
                if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef))
            )
    return names
