"""Packages share the proposals' worker, one job at a time."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.core.rabbitmq_config import RabbitMQQueuesConfig
from app.messaging import rabbitmq
from app.messaging.rabbitmq import RabbitMQService


class _Message:
    def __init__(self, body, *, redelivered=False):
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.message_id = "message"
        self.correlation_id = "correlation"
        self.redelivered = redelivered
        self.outcome = None

    def process(self, *, requeue=False):
        message = self

        class Context:
            async def __aenter__(self):
                return message

            async def __aexit__(self, exc_type, *_):
                message.outcome = (
                    "acked"
                    if exc_type is None
                    else ("requeued" if requeue else "rejected")
                )

        return Context()

    async def reject(self, *, requeue=False):
        self.outcome = "requeued" if requeue else "rejected"


@pytest.fixture
def worker():
    service = RabbitMQService()
    service.problem_packages_queue = object()
    service._incoming_queue_config = SimpleNamespace(name="proposals")
    return service


def test_the_package_queues_are_separate_and_have_defaults():
    queues = RabbitMQQueuesConfig(
        submissions={"name": "submissions", "routing_key": "submissions"},
        responses={"name": "responses", "routing_key": "responses"},
    )
    names = {
        queue.name
        for queue in (
            queues.submissions,
            queues.responses,
            queues.problem_proposals,
            queues.problem_proposal_responses,
            queues.problem_packages,
            queues.problem_package_responses,
        )
    }

    assert len(names) == 6


@pytest.mark.asyncio
async def test_a_solution_and_a_proposal_never_run_together(worker):
    running = 0
    most = 0

    async def work(*_, **__):
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.01)
        running -= 1

    worker.set_message_handler(work)
    worker.set_package_handler(work)
    messages = [_Message({"request_id": str(number)}) for number in range(4)]
    await asyncio.gather(
        worker._process_message(messages[0]),
        worker._process_package_message(messages[1]),
        worker._process_message(messages[2]),
        worker._process_package_message(messages[3]),
    )

    assert most == 1
    assert {message.outcome for message in messages} == {"acked"}


@pytest.mark.asyncio
async def test_proposals_do_not_wait_for_more_than_one_solution(worker, monkeypatch):
    """The broker sends the next proposal only after the last one was answered."""

    monkeypatch.setattr(rabbitmq, "NEXT_PROPOSAL_SECONDS", 0.05)
    order = []

    async def work(data, **_):
        order.append(data["request_id"])
        await asyncio.sleep(0.02)

    worker.set_message_handler(work)
    worker.set_package_handler(work)

    async def consume(process, names):
        for name in names:
            await process(_Message({"request_id": name}))
            await asyncio.sleep(0.005)

    solutions = asyncio.create_task(
        consume(worker._process_package_message, ["s1", "s2", "s3"])
    )
    await asyncio.sleep(0.01)
    await consume(worker._process_message, ["p1", "p2", "p3"])
    await solutions

    assert order == ["s1", "p1", "p2", "p3", "s2", "s3"]


@pytest.mark.asyncio
async def test_the_handler_knows_a_second_delivery(worker):
    handler = AsyncMock()
    worker.set_package_handler(handler)

    await worker._process_package_message(_Message({"request_id": "a"}))
    await worker._process_package_message(
        _Message({"request_id": "a"}, redelivered=True)
    )

    assert [call.kwargs["redelivered"] for call in handler.await_args_list] == [
        False,
        True,
    ]


@pytest.mark.asyncio
async def test_a_job_that_only_waited_is_not_taken_for_an_interrupted_one(worker):
    handler = AsyncMock()
    worker.set_package_handler(handler)
    async with worker._work_lock:
        waiting = asyncio.create_task(
            worker._process_package_message(_Message({"request_id": "a"}))
        )
        await asyncio.sleep(0.01)
        # What happens to it when the connection is lost.
        waiting.cancel()
        await asyncio.wait({waiting})

    await worker._process_package_message(
        _Message({"request_id": "a"}, redelivered=True)
    )
    await worker._process_package_message(
        _Message({"request_id": "a"}, redelivered=True)
    )

    assert [call.kwargs["redelivered"] for call in handler.await_args_list] == [
        False,
        True,
    ]


@pytest.mark.asyncio
async def test_an_unpublished_result_is_delivered_again(worker):
    worker.set_package_handler(AsyncMock(side_effect=RuntimeError("broker is gone")))
    message = _Message({"request_id": "a"})

    await worker._process_package_message(message)

    assert message.outcome == "requeued"


@pytest.mark.parametrize("body", [b"{", b"null", b"[1]", b"\xff"])
@pytest.mark.asyncio
async def test_messages_that_are_no_jobs_are_dropped(worker, body):
    handler = AsyncMock()
    worker.set_package_handler(handler)
    message = _Message(body)

    await worker._process_package_message(message)

    assert message.outcome == "rejected"
    handler.assert_not_awaited()


@pytest.mark.asyncio
async def test_results_go_to_the_package_queue(worker):
    worker.config = SimpleNamespace(enabled=True)
    worker._response_queue_config = SimpleNamespace(routing_key="proposal-results")
    worker._package_response_queue_config = SimpleNamespace(
        routing_key="package-results"
    )
    worker.exchange = SimpleNamespace(publish=AsyncMock())

    await worker.publish_package_response({"request_id": "a", "status": "completed"})
    await worker.publish_response({"request_id": "b", "status": "success"})

    assert [
        call.kwargs["routing_key"] for call in worker.exchange.publish.await_args_list
    ] == ["package-results", "proposal-results"]
