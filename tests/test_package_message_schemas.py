"""The documented messages about package solutions are the ones the code uses."""

import ast
import json
from pathlib import Path

import pytest

from app.evaluator.solutions import contract, runner, service
from app.evaluator.solutions.profiles import RUNTIME_PROFILES
from app.evaluator.solutions.service import PackageSolutionJob

SCHEMAS = Path(__file__).resolve().parents[1] / "message_schemas"

pytestmark = pytest.mark.skipif(
    not SCHEMAS.exists(),
    reason="Message schemas are not part of the public source tree",
)


def _documented(name):
    return json.loads((SCHEMAS / f"problem_package_solution_{name}.json").read_text())


def _fields(schema, definitions):
    """Names and required names of an object and of the objects inside it."""

    if "$ref" in schema:
        schema = definitions[schema["$ref"].rpartition("/")[2]]
    if schema.get("type") == "array":
        return _fields(schema["items"], definitions)
    if "properties" not in schema:
        return None
    return {
        name: (
            name in schema.get("required", []),
            _fields(inner, definitions),
        )
        for name, inner in schema["properties"].items()
    }


def _constants(module, function, position):
    """The texts a module passes to a function at one position."""

    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or len(node.args) <= position:
            continue
        called = node.func
        name = called.attr if isinstance(called, ast.Attribute) else called.id
        if name == function:
            for value in ast.walk(node.args[position]):
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    yield value.value


def test_the_request_has_the_documented_fields():
    documented = _documented("request")
    model = PackageSolutionJob.model_json_schema()

    assert _fields(documented, {}) == _fields(model, model["$defs"])
    solution = documented["properties"]["solution"]["properties"]
    assert set(solution["runtime_profile"]["enum"]) == set(RUNTIME_PROFILES)


def test_the_response_has_the_documented_reasons_and_checks():
    documented = _documented("response")["properties"]
    failures = ((service, "_JobFailure"), (runner, "SolutionFailure"))
    statuses = {
        text for module, name in failures for text in _constants(module, name, 0)
    }
    reasons = {
        text for module, name in failures for text in _constants(module, name, 1)
    }

    assert set(documented["status"]["enum"]) == statuses | {"completed"}
    # These two are set where an unexpected error is caught.
    assert set(documented["reason"]["enum"]) == reasons | {
        "SANDBOX_FAILED",
        "INTERNAL_ERROR",
    }
    codes = documented["checks"]["items"]["properties"]["code"]["enum"]
    assert set(codes) == set(_constants(contract, "add", 0))
