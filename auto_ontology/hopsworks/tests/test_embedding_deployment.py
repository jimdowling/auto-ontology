# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embeddings from a Python predictor deployment (``embedding.mode:
deployment``), against a fake of the SDK's ``Deployment``: the payload it is
given, batching and order, and how its failures reach the callers."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import pytest
import requests
from openai import APIConnectionError, APIStatusError, APITimeoutError

from auto_ontology.hopsworks import client as hopsworks_client
from auto_ontology.hopsworks import embedding_deployment
from auto_ontology.utils import embedding, retriever
from auto_ontology.utils.embedding import EmbedParams, _is_fatal, embed_texts
from auto_ontology.vectors.store import DimensionError

NAME = "e5baseembed"
URL = f"https://istio.example/v1/sales/{NAME}/v1/models/{NAME}:predict"


def _vector(text: str, input_type: str) -> list[float]:
    """A distinct vector per text and input type."""
    return [
        float(len(text)),
        1.0 if input_type == "query" else 0.0,
        float(ord(text[0])),
    ]


class _RestAPIError(Exception):
    """The SDK's ``RestAPIError``: the failed response rides on the error."""

    def __init__(self, status: int) -> None:
        super().__init__(
            f"Metadata operation error: (url: {URL}). Server response: {status}"
        )
        self.response = SimpleNamespace(status_code=status)


def _not_running() -> Exception:
    """The SDK's ``ModelServingException`` for a 404, raised from the RestAPIError."""
    error = RuntimeError("Deployment not created or running.")
    error.__cause__ = _RestAPIError(404)
    return error


class _Deployment:
    """``hsml.deployment.Deployment`` as the deployment mode calls it."""

    model_server = "PYTHON"

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[dict[str, Any], bool]] = []

    def get_inference_url(self) -> str:
        return URL

    def predict(self, data: dict[str, Any], validate: bool = True) -> Any:
        self.calls.append((data, validate))
        if self.answers:
            answer = self.answers.pop(0)
            if isinstance(answer, BaseException):
                raise answer
            if answer is not None:
                return answer
        return {
            "predictions": [
                _vector(instance["text"], instance["input_type"])
                for instance in data["instances"]
            ]
        }

    def texts(self) -> list[list[str]]:
        return [[i["text"] for i in data["instances"]] for data, _ in self.calls]


@pytest.fixture
def deployment(monkeypatch: pytest.MonkeyPatch):
    """Serve the project's deployment ``NAME`` from *deployment*."""

    def _install(fake: _Deployment) -> _Deployment:
        serving = SimpleNamespace(
            get_deployment=lambda name: fake if name == NAME else None
        )
        project = SimpleNamespace(get_model_serving=lambda: serving)
        monkeypatch.setattr(hopsworks_client, "login", lambda: project)
        return fake

    monkeypatch.setattr(embedding_deployment, "_deployments", {})
    monkeypatch.setattr(embedding_deployment, "_sleep", lambda seconds: None)
    monkeypatch.delenv("EMBED_DIMENSIONS", raising=False)
    return _install


def _params(**overrides: Any) -> EmbedParams:
    fields: dict[str, Any] = {
        "model_name": "intfloat/multilingual-e5-base",
        "embed_invoke_url": URL,
        "deployment": NAME,
        "inference_batch_size": 256,
        "nim_http_max_concurrent": 4,
    }
    fields.update(overrides)
    return EmbedParams(**fields)


@pytest.mark.parametrize("input_type", ["passage", "query"])
def test_each_text_goes_with_its_input_type_and_no_prefix(
    deployment, input_type: str
) -> None:
    fake = deployment(_Deployment())

    vectors = embed_texts(["  orders  ", ""], _params(), input_type)

    assert vectors == [_vector("orders", input_type), None]
    [(data, validate)] = fake.calls
    assert data == {"instances": [{"text": "orders", "input_type": input_type}]}
    assert validate is False


def test_texts_are_sent_by_length_in_batches_and_come_back_in_order(
    deployment,
) -> None:
    fake = deployment(_Deployment())
    texts = [f"t{'x' * (i % 7)}{i}" for i in range(600)]

    vectors = embed_texts(texts, _params(nim_http_max_concurrent=1), "passage")

    assert vectors == [_vector(text, "passage") for text in texts]
    sent = fake.texts()
    assert [len(batch) for batch in sent] == [256, 256, 88]
    lengths = [len(text) for batch in sent for text in batch]
    assert lengths == sorted(lengths)


def test_a_vector_of_another_length_than_the_store_holds_is_refused(
    deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    deployment(_Deployment())
    monkeypatch.setenv("EMBED_DIMENSIONS", "768")

    with pytest.raises(DimensionError, match="answered 3 dimensions, 768"):
        embed_texts(["orders"], _params(), "passage")


@pytest.mark.parametrize(
    "answer",
    [{"predictions": [[1.0]]}, {"predictions": None}, {"error": "x"}, [[1.0, 2.0]]],
)
def test_an_answer_without_a_vector_per_text_is_an_error(deployment, answer) -> None:
    deployment(_Deployment(answer))

    with pytest.raises(RuntimeError, match="returned .* vector\\(s\\) for 2 input"):
        embed_texts(["a", "b"], _params(), "passage")


@pytest.mark.parametrize(
    "failure",
    [
        _RestAPIError(503),
        _RestAPIError(429),
        requests.exceptions.ConnectionError("reset by peer"),
        requests.exceptions.ReadTimeout("read timed out"),
    ],
)
def test_a_blip_is_retried_as_the_openai_client_retries_it(deployment, failure) -> None:
    fake = deployment(_Deployment(failure))

    assert embed_texts(["a"], _params(), "passage") == [_vector("a", "passage")]
    assert len(fake.calls) == 2


@pytest.mark.parametrize(
    ("failure", "status"),
    [(_RestAPIError(400), 400), (_RestAPIError(401), 401), (_not_running(), 404)],
)
def test_a_wrong_request_fails_at_once_with_its_status(
    deployment, failure, status: int
) -> None:
    fake = deployment(_Deployment(failure))

    with pytest.raises(APIStatusError) as raised:
        embed_texts(["a"], _params(), "passage")

    assert raised.value.status_code == status
    assert NAME in str(raised.value)
    assert raised.value.__cause__ is failure
    assert _is_fatal(raised.value)
    assert len(fake.calls) == 1


def test_retries_zero_leaves_retrying_to_the_caller(deployment) -> None:
    fake = deployment(_Deployment(_RestAPIError(503)))

    with pytest.raises(APIStatusError) as raised:
        embed_texts(["a"], _params(), "query", retries=0)

    assert raised.value.status_code == 503
    assert not _is_fatal(raised.value)
    assert len(fake.calls) == 1


def test_retries_run_out(deployment) -> None:
    fake = deployment(_Deployment(*[requests.exceptions.ConnectionError("x")] * 3))

    with pytest.raises(APIConnectionError):
        embed_texts(["a"], _params(), "passage", retries=2)

    assert len(fake.calls) == 3


def test_an_unanswered_request_times_out(deployment) -> None:
    released = threading.Event()

    class _Stalled(_Deployment):
        def predict(self, data: dict[str, Any], validate: bool = True) -> Any:
            self.calls.append((data, validate))
            released.wait(5)
            return {"predictions": [[0.0]]}

    fake = deployment(_Stalled())
    try:
        with pytest.raises(APITimeoutError):
            embed_texts(["a"], _params(), "query", timeout=0.05, retries=0)
    finally:
        released.set()
    assert len(fake.calls) == 1


def test_a_missing_deployment_is_named(deployment) -> None:
    deployment(_Deployment())

    with pytest.raises(RuntimeError, match="'other' does not exist"):
        embed_texts(["a"], _params(deployment="other"), "passage")


def test_the_deployment_is_looked_up_once_per_process(
    deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    deployment(_Deployment())
    embed_texts(["a"], _params(), "passage")
    monkeypatch.setattr(hopsworks_client, "login", lambda: pytest.fail("looked up"))

    embed_texts(["b"], _params(), "passage")


def test_a_chat_question_is_retried_by_the_query_loop(
    deployment, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A chat worker embeds its question through embed_query, which sends one
    # attempt per call and retries the blips itself.
    fake = deployment(_Deployment(_RestAPIError(503)))
    monkeypatch.setattr(retriever.time, "sleep", lambda seconds: None)

    vector = retriever.embed_query("How many orders?", _params())

    assert vector == _vector("How many orders?", "query")
    assert len(fake.calls) == 2


def test_the_process_embeds_through_the_deployment_ontology_yaml_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(embedding, "_EMBED_DEPLOYMENT", NAME)
    monkeypatch.setattr(embedding, "_EMBED_API_KEY", "")

    params = embedding.get_embed_params()

    assert params.deployment == NAME
    assert (params.inference_batch_size, params.nim_http_max_concurrent) == (256, 4)
    assert embedding.embed_chunk_size(params) == 1024


def test_semantic_foreign_keys_search_with_a_deployment_and_no_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.semantic import semantic_fk

    monkeypatch.setattr(semantic_fk, "get_embed_params", lambda: _params())
    monkeypatch.setattr(semantic_fk.bound_vectors, "bound", lambda: object())
    monkeypatch.setattr(semantic_fk, "get_semantic_vdb", lambda database_name: "vdb")

    found = semantic_fk._build_retriever("sales")

    assert found is not None
    assert found.embed_params.deployment == NAME
