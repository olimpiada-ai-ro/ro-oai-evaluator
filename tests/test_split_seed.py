"""The secret partial-split seed of each problem (S-37).

The score shown during a round is computed on half of the rows. Every problem used to
choose that half with seed 0, which anyone who reads this public repository can
reproduce. The backend now sends each problem's own secret seed as ``split_seed``: the
built-in scoring uses it, and so does a custom script whose functions declare a
``split_seed`` parameter. Scripts written before keep their own split.
"""

import time
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.evaluator.engines.custom_evaluator import CustomEvaluator
from app.evaluator.engines.evaluation_engine import EvaluationEngine
from app.evaluator.schemas.evaluation import (
    DEFAULT_SPLIT_SEED,
    MAX_SPLIT_SEED,
    EvaluationRequest,
    EvaluationResponse,
    resolve_split_seed,
)
from app.evaluator.services.evaluation_service import EvaluationService
from tests.test_evaluation_service_path_routing import _configure_pipeline, _metrics

# Right on the first 20 rows and wrong on the last 20, so which half the partial
# score uses changes the partial metric.
GROUND_TRUTH = [i % 2 for i in range(40)]
PREDICTIONS = [label if i < 20 else 1 - label for i, label in enumerate(GROUND_TRUTH)]

REGRESSION_TRUTH = [float(i) for i in range(40)]
REGRESSION_PREDICTIONS = [
    value if i < 20 else value + 5.0 for i, value in enumerate(REGRESSION_TRUTH)
]

RECORD_PREDICTIONS = [{"id": 1, "label": 0}, {"id": 2, "label": 1}]
RECORD_GROUND_TRUTH = [{"id": 1, "label": 0}, {"id": 2, "label": 1}]

# Returns the seed it received as the partial score, so a test can read it back.
SEEDED_SCRIPT = """
SUBTASK_ID_ROUTING = False

def compute_scores(predictions_df, ground_truth_df, split_seed=0):
    return float(split_seed), 0.5, 1.0, 0.5

def subtask1(predictions_df, ground_truth_df, split_seed=0):
    return float(split_seed) + 1.0, 0.5, 1.0, 0.5
"""

UNSEEDED_SCRIPT = """
def compute_scores(predictions_df, ground_truth_df):
    return 7.0, 0.5, 1.0, 0.5
"""

REQUIRED_SEED_SCRIPT = """
def compute_scores(predictions_df, ground_truth_df, split_seed):
    return float(split_seed), 0.5, 1.0, 0.5
"""

BASE_REQUEST = {
    "datasource_provider": "remote_url",
    "dataset_path": "https://example.test/ground-truth.csv",
    "predictions": "id,prediction\n1,0\n2,1\n",
    "prediction_format": "csv",
}


class TestBuiltInScoring:
    def setup_method(self):
        self.engine = EvaluationEngine()

    def test_without_a_seed_the_partial_rows_are_the_old_ones(self):
        assert DEFAULT_SPLIT_SEED == 0
        unseeded = self.engine.evaluate(PREDICTIONS, GROUND_TRUTH)
        seed_zero = self.engine.evaluate(PREDICTIONS, GROUND_TRUTH, split_seed=0)

        assert unseeded.partial_metric == seed_zero.partial_metric
        assert unseeded.partial_score == seed_zero.partial_score

    def test_the_partial_rows_follow_the_seed(self):
        partial = {
            self.engine.evaluate(PREDICTIONS, GROUND_TRUTH, split_seed=seed).partial_metric
            for seed in range(25)
        }
        complete = {
            self.engine.evaluate(PREDICTIONS, GROUND_TRUTH, split_seed=seed).complete_metric
            for seed in range(25)
        }

        assert len(partial) > 1
        # The complete score uses every row, whatever the seed.
        assert len(complete) == 1

    def test_one_seed_always_picks_the_same_rows(self):
        first = self.engine.evaluate(PREDICTIONS, GROUND_TRUTH, split_seed=1838201563)
        second = self.engine.evaluate(PREDICTIONS, GROUND_TRUTH, split_seed=1838201563)

        assert first.partial_metric == second.partial_metric
        assert first.partial_score == second.partial_score

    def test_the_largest_seed_is_accepted(self):
        metrics = self.engine.evaluate(PREDICTIONS, GROUND_TRUTH, split_seed=MAX_SPLIT_SEED)

        assert 0.0 <= metrics.partial_metric <= 1.0

    def test_detailed_results_follow_the_seed_for_classification(self):
        partial = {
            self.engine.evaluate_detailed(
                PREDICTIONS, GROUND_TRUTH, split_seed=seed
            ).metrics.partial_metric
            for seed in range(25)
        }

        assert len(partial) > 1

    def test_detailed_results_follow_the_seed_for_regression(self):
        partial = {
            self.engine.evaluate_detailed(
                REGRESSION_PREDICTIONS, REGRESSION_TRUTH, split_seed=seed
            ).metrics.partial_metric
            for seed in range(25)
        }

        assert len(partial) > 1


class TestCustomScripts:
    def _evaluator(self, script: str) -> CustomEvaluator:
        evaluator = CustomEvaluator()
        evaluator.load_script(script)
        return evaluator

    def test_a_script_that_declares_the_seed_receives_it(self):
        result = self._evaluator(SEEDED_SCRIPT).execute(
            RECORD_PREDICTIONS, RECORD_GROUND_TRUTH, split_seed=42
        )

        assert result["main"].partial_score == pytest.approx(42.0)
        assert result["subtask1"].partial_score == pytest.approx(43.0)

    def test_paths_mode_passes_the_seed_too(self):
        result = self._evaluator(SEEDED_SCRIPT).execute_with_paths(
            predictions=RECORD_PREDICTIONS,
            ground_truth=RECORD_GROUND_TRUTH,
            split_seed=57,
        )

        assert result["main"].partial_score == pytest.approx(57.0)
        assert result["subtask1"].partial_score == pytest.approx(58.0)

    def test_without_a_seed_a_script_receives_zero(self):
        result = self._evaluator(SEEDED_SCRIPT).execute(
            RECORD_PREDICTIONS, RECORD_GROUND_TRUTH
        )

        assert result["main"].partial_score == pytest.approx(0.0)

    def test_a_script_written_before_is_called_as_before(self):
        result = self._evaluator(UNSEEDED_SCRIPT).execute(
            RECORD_PREDICTIONS, RECORD_GROUND_TRUTH, split_seed=42
        )

        assert result["main"].partial_score == pytest.approx(7.0)

    def test_a_seed_parameter_without_a_default_is_filled_in(self):
        result = self._evaluator(REQUIRED_SEED_SCRIPT).execute_with_paths(
            predictions=RECORD_PREDICTIONS,
            ground_truth=RECORD_GROUND_TRUTH,
            split_seed=9,
        )

        assert result["main"].partial_score == pytest.approx(9.0)


class TestRequest:
    def test_the_seed_is_optional_and_defaults_to_zero(self):
        request = EvaluationRequest(**BASE_REQUEST)

        assert request.split_seed is None
        assert resolve_split_seed(request.split_seed) == 0

    def test_the_seed_is_kept_when_in_range(self):
        assert EvaluationRequest(**BASE_REQUEST, split_seed=0).split_seed == 0
        assert (
            EvaluationRequest(**BASE_REQUEST, split_seed=MAX_SPLIT_SEED).split_seed
            == MAX_SPLIT_SEED
        )
        assert resolve_split_seed(1838201563) == 1838201563

    @pytest.mark.parametrize("seed", [-1, MAX_SPLIT_SEED + 1])
    def test_a_seed_out_of_range_is_refused(self, seed):
        with pytest.raises(ValidationError):
            EvaluationRequest(**BASE_REQUEST, split_seed=seed)

    def test_a_field_this_version_does_not_know_is_ignored(self):
        # Why a backend may send a new field before the evaluator knows it.
        request = EvaluationRequest(**BASE_REQUEST, a_future_field=1)

        assert not hasattr(request, "a_future_field")


class TestService:
    @pytest.mark.asyncio
    async def test_the_seed_reaches_a_custom_script(self):
        service = EvaluationService()
        evaluator = CustomEvaluator()
        evaluator.load_script(UNSEEDED_SCRIPT)
        evaluator.execute_with_paths = Mock(return_value={"main": _metrics(80.0)})
        _configure_pipeline(
            service,
            dataset_content=b"id,label\n1,0\n2,1\n",
            parsed_predictions=[{"id": 1, "label": 0}, {"id": 2, "label": 1}],
            custom_evaluator=evaluator,
        )

        response = await service.evaluate(
            EvaluationRequest(
                **BASE_REQUEST,
                evaluation_script_path="https://example.test/evaluator.py",
                split_seed=1838201563,
            ),
            request_id="seeded-script",
            correlation_id="correlation",
            start_time=time.time(),
        )

        assert isinstance(response, EvaluationResponse)
        assert evaluator.execute_with_paths.call_args.kwargs["split_seed"] == 1838201563

    @pytest.mark.asyncio
    async def test_the_seed_reaches_the_built_in_scoring(self):
        service = EvaluationService()
        _configure_pipeline(
            service,
            dataset_content=b"id,label\n1,0\n2,1\n",
            parsed_predictions=[{"id": 1, "label": 0}, {"id": 2, "label": 1}],
            custom_evaluator=None,
        )
        service.evaluation_engine.evaluate = Mock(return_value=_metrics(80.0))

        response = await service.evaluate(
            EvaluationRequest(**BASE_REQUEST, split_seed=77),
            request_id="seeded-built-in",
            correlation_id="correlation",
            start_time=time.time(),
        )

        assert isinstance(response, EvaluationResponse)
        assert service.evaluation_engine.evaluate.call_args.kwargs["split_seed"] == 77

    @pytest.mark.asyncio
    async def test_without_a_seed_the_built_in_scoring_uses_zero(self):
        service = EvaluationService()
        _configure_pipeline(
            service,
            dataset_content=b"id,label\n1,0\n2,1\n",
            parsed_predictions=[{"id": 1, "label": 0}, {"id": 2, "label": 1}],
            custom_evaluator=None,
        )
        service.evaluation_engine.evaluate = Mock(return_value=_metrics(80.0))

        await service.evaluate(
            EvaluationRequest(**BASE_REQUEST),
            request_id="unseeded-built-in",
            correlation_id="correlation",
            start_time=time.time(),
        )

        assert service.evaluation_engine.evaluate.call_args.kwargs["split_seed"] == 0
