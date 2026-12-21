"""Static checks of a package's evaluator against its manifest."""

import pytest

from app.evaluator.solutions.contract import DeclaredEvaluation, check_evaluator

VALID = b"""
def compute_scores(predictions_df, ground_truth_df):
    return 1.0, 1.0, 1.0, 1.0
"""


def declared(**changes) -> DeclaredEvaluation:
    values = {
        "submission_format": "csv",
        "ground_truth_format": "csv",
        "routing": "automatic",
        "subtask_functions": (),
    }
    return DeclaredEvaluation(**{**values, **changes})


def failed(report) -> list[tuple[str, str]]:
    return [
        (check["code"], check["subject"])
        for check in report.checks
        if not check["passed"]
    ]


def test_a_matching_evaluator_passes():
    report = check_evaluator(VALID, declared())

    assert report.passed
    assert failed(report) == []


@pytest.mark.parametrize(
    "source, code",
    [
        (b"def compute_scores(:\n", "EVALUATOR_COMPILES"),
        (b"\xff\xfe", "EVALUATOR_ENCODING"),
        (b"def score(a, b):\n    return 0, 0, 0, 0\n", "EVALUATOR_FUNCTION"),
        (
            b"async def compute_scores(a, b):\n    return 0, 0, 0, 0\n",
            "EVALUATOR_FUNCTION",
        ),
        (b"def compute_scores(a):\n    return 0, 0, 0, 0\n", "EVALUATOR_SIGNATURE"),
        (
            b"def compute_scores(a, b, c):\n    return 0, 0, 0, 0\n",
            "EVALUATOR_SIGNATURE",
        ),
        (
            b"def compute_scores(a, b, /):\n    return 0, 0, 0, 0\n",
            "EVALUATOR_SIGNATURE",
        ),
    ],
)
def test_an_evaluator_the_pipeline_could_not_call_fails(source, code):
    report = check_evaluator(source, declared())

    assert not report.passed
    assert code in [name for name, _ in failed(report)]


@pytest.mark.parametrize(
    "signature",
    [
        "predictions_df, ground_truth_df, split_seed",
        "predictions_df, ground_truth_df, weight=2",
        "predictions, truth",
        "predictions_df, ground_truth_df, *, split_seed",
    ],
)
def test_supported_signatures_pass(signature):
    source = f"def compute_scores({signature}):\n    return 0, 0, 0, 0\n".encode()

    assert check_evaluator(source, declared()).passed


def test_parameters_must_fit_the_declared_formats():
    paths = (
        b"def compute_scores(extraction_path, ground_truth_path):\n"
        b"    return 0, 0, 0, 0\n"
    )
    both = {"submission_format": "zip", "ground_truth_format": "zip"}

    assert check_evaluator(paths, declared(**both)).passed
    assert not check_evaluator(paths, declared()).passed
    assert not check_evaluator(paths, declared(submission_format="zip")).passed
    assert not check_evaluator(paths, declared(ground_truth_format="zip")).passed
    # A NumPy file makes the pipeline hand over both sides as directories, unless an
    # archive is involved.
    assert check_evaluator(paths, declared(submission_format="npz")).passed
    assert not check_evaluator(
        paths, declared(submission_format="npy", ground_truth_format="zip")
    ).passed


def test_routing_must_match_the_manifest():
    manual = b"SUBTASK_ID_ROUTING = False\n" + VALID

    assert check_evaluator(manual, declared(routing="manual")).passed
    assert failed(check_evaluator(VALID, declared(routing="manual"))) == [
        ("EVALUATOR_ROUTING", "automatic")
    ]
    assert failed(check_evaluator(manual, declared())) == [
        ("EVALUATOR_ROUTING", "manual")
    ]


def test_declared_subtasks_need_their_functions():
    source = VALID + b"""
def subtask1(predictions_df, ground_truth_df):
    return 0, 0, 0, 0

def subtask3(predictions_df, ground_truth_df):
    return 0, 0, 0, 0
"""
    report = check_evaluator(
        source, declared(subtask_functions=("subtask1", "subtask2"))
    )

    assert not report.passed
    assert failed(report) == [
        ("SUBTASK_FUNCTION", "subtask2"),
        ("SUBTASK_UNDECLARED", "subtask3"),
    ]


def test_an_undeclared_subtask_function_is_only_a_warning():
    source = VALID + b"def subtask1(a, b):\n    return 0, 0, 0, 0\n"
    report = check_evaluator(source, declared())

    assert report.passed
    assert failed(report) == [("SUBTASK_UNDECLARED", "subtask1")]


def test_the_evaluator_is_never_executed():
    source = b"raise RuntimeError('executed')\n" + VALID

    assert check_evaluator(source, declared()).passed
