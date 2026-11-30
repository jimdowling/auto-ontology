# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embeddings from a Python predictor deployment of the project
(``embedding.mode: deployment``).

The deployment serves the hops-ontology skill's ``embedding_predictor.py``,
which answers ``{"instances": [{"text": ..., "input_type": ...}, ...]}`` with
``{"predictions": [vector, ...]}`` in request order and writes the model's
``query: ``/``passage: `` prefix itself. It is called through the Hopsworks
SDK's ``Deployment.predict``, as the process's own login.

A failed call is raised as the error the OpenAI client raises for the same
failure (:class:`openai.APIStatusError` with the HTTP status,
:class:`openai.APIConnectionError`, :class:`openai.APITimeoutError`), after the
same per-request retries, so that every caller of
:func:`auto_ontology.utils.embedding.embed_texts` classifies and retries it as
it does an embeddings endpoint's.
"""

from __future__ import annotations

import random
import threading
import time
from typing import Any, Callable, Literal, TypeVar

import httpx
import requests
from openai import APIConnectionError, APIStatusError, APITimeoutError

T = TypeVar("T")

# The OpenAI client's backoff between two attempts of a request
# (openai._constants.INITIAL_RETRY_DELAY and MAX_RETRY_DELAY).
_FIRST_DELAY_S = 0.5
_MAX_DELAY_S = 8.0

_sleep = time.sleep

_deployments: dict[str, tuple[Any, str]] = {}
_deployments_lock = threading.Lock()


def _deployment(name: str) -> tuple[Any, str]:
    """The deployment ``name`` of the project and its inference URL, looked up
    once per process. Raises ``RuntimeError`` when the project has none."""
    with _deployments_lock:
        found = _deployments.get(name)
        if found is None:
            from auto_ontology.hopsworks.client import login

            deployment = login().get_model_serving().get_deployment(name)
            if deployment is None:
                raise RuntimeError(
                    f"embedding deployment {name!r} does not exist in this project"
                )
            found = _deployments[name] = (
                deployment,
                deployment.get_inference_url() or name,
            )
        return found


def _status(exc: BaseException) -> int | None:
    """The HTTP status of a failed call: a ``RestAPIError``'s, or that of the
    ``RestAPIError`` the SDK wrapped in a ``ModelServingException`` (a 404, or
    a deployment that is not running)."""
    for candidate in (exc, exc.__cause__):
        status = getattr(getattr(candidate, "response", None), "status_code", None)
        if isinstance(status, int):
            return status
    return None


def _as_openai_error(exc: Exception, name: str, url: str) -> Exception:
    request = httpx.Request("POST", url)
    status = _status(exc)
    if status is not None:
        mapped: Exception = APIStatusError(
            f"Error code: {status} - embedding deployment {name!r}: {exc}",
            response=httpx.Response(status, request=request),
            body=None,
        )
    elif isinstance(exc, (TimeoutError, requests.exceptions.Timeout)):
        mapped = APITimeoutError(request=request)
    elif isinstance(exc, requests.exceptions.ConnectionError):
        mapped = APIConnectionError(
            message=f"embedding deployment {name!r}: {exc}", request=request
        )
    else:
        return exc
    mapped.__cause__ = exc
    return mapped


def _retryable(exc: Exception) -> bool:
    """What the OpenAI client retries: a dropped connection, a timeout, and
    408, 409, 429 and 5xx answers."""
    if isinstance(exc, APIConnectionError):
        return True
    return isinstance(exc, APIStatusError) and (
        exc.status_code in (408, 409, 429) or exc.status_code >= 500
    )


def _within(seconds: float, call: Callable[[], T]) -> T:
    """``call()``, or :class:`TimeoutError` once ``seconds`` have passed.

    ``Deployment.predict`` takes no timeout, so the call runs on a daemon
    thread that is left behind when the wait ends; its request ends when the
    deployment answers or drops the connection.
    """
    done = threading.Event()
    outcome: list[tuple[bool, Any]] = []

    def _run() -> None:
        try:
            outcome.append((True, call()))
        except BaseException as exc:  # re-raised on the caller's thread
            outcome.append((False, exc))
        finally:
            done.set()

    threading.Thread(target=_run, name="embedding-deployment", daemon=True).start()
    if not done.wait(seconds):
        raise TimeoutError(f"no answer in {seconds:.0f}s")
    succeeded, value = outcome[0]
    if succeeded:
        return value
    raise value


def predict(
    name: str,
    texts: list[str],
    input_type: Literal["passage", "query"],
    *,
    timeout: float,
    retries: int,
) -> list[list[float]]:
    """One vector per text of ``texts``, in order, from the deployment ``name``.

    ``timeout`` is seconds per attempt and ``retries`` the attempts after the
    first, made for the failures the OpenAI client retries. Raises the OpenAI
    client's error for a failed call, and ``RuntimeError`` for an answer
    without one vector per text.
    """
    deployment, url = _deployment(name)
    payload = {
        "instances": [{"text": text, "input_type": input_type} for text in texts]
    }
    for attempt in range(retries + 1):
        try:
            # validate=False: the deployment has no schema to read first.
            answer = _within(
                timeout, lambda: deployment.predict(data=payload, validate=False)
            )
            break
        except Exception as exc:
            error = _as_openai_error(exc, name, url)
        if attempt == retries or not _retryable(error):
            raise error
        delay = min(_FIRST_DELAY_S * 2**attempt, _MAX_DELAY_S)
        _sleep(delay * (1 - 0.25 * random.random()))
    vectors = answer.get("predictions") if isinstance(answer, dict) else None
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        found = len(vectors) if isinstance(vectors, list) else "no"
        raise RuntimeError(
            f"Embedding deployment {name!r} returned {found} vector(s) "
            f"for {len(texts)} input(s)."
        )
    return vectors
