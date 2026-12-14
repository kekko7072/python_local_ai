"""Opt-in adapter for Apple's Foundation Models SDK for Python.

Install ``python_local_ai[apple-sdk]`` on macOS 26+ with Python 3.10+.
The underlying Apple model and session are available as ``native_model`` and
``native_session`` for SDK features outside the common API.
"""

from __future__ import annotations

import asyncio
import importlib
import math
import threading
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Optional, Union, cast

from ._errors import (
    BackendError,
    InvalidConfigError,
    ModelClosedError,
    SessionBusyError,
    SessionClosedError,
    UnavailableError,
    UnsupportedCapabilityError,
)
from ._native import AiResponse, Capabilities

_CAPABILITIES = Capabilities(
    text_generation=True,
    streaming=True,
    structured_output=True,
    tool_calling=True,
    vision=True,
    token_counting=True,
    cancellation=False,
    concurrent_sessions=True,
    system_managed_model=True,
)


def _sdk() -> Any:
    try:
        return importlib.import_module("apple_fm_sdk")
    except ImportError as exc:
        raise ImportError(
            "Apple's Foundation Models SDK is required; install "
            "python_local_ai[apple-sdk] on macOS 26+ with Python 3.10+"
        ) from exc


@dataclass(frozen=True)
class AppleSdkBackendInfo:
    kind: str = "apple_foundation_models"
    name: str = "Apple Foundation Models (Python SDK)"
    system_managed_model: bool = True


@dataclass(frozen=True)
class AppleSdkAvailability:
    available: bool
    reason: Optional[str] = None
    detail: Optional[str] = None

    def __bool__(self) -> bool:
        return self.available


def _availability(native_model: Any) -> AppleSdkAvailability:
    available, reason = native_model.is_available()
    if available:
        return AppleSdkAvailability(True)
    name = getattr(reason, "name", "UNKNOWN")
    mapped, detail = _UNAVAILABLE.get(
        name, ("backend_failure", f"Apple Foundation Models is unavailable: {reason}")
    )
    return AppleSdkAvailability(False, mapped, detail)


_UNAVAILABLE = {
    "APPLE_INTELLIGENCE_NOT_ENABLED": (
        "system_feature_disabled",
        "Apple Intelligence is disabled in System Settings.",
    ),
    "DEVICE_NOT_ELIGIBLE": (
        "unsupported_hardware",
        "This Mac is not eligible for Apple Intelligence.",
    ),
    "MODEL_NOT_READY": (
        "model_not_ready",
        "The system model is downloading or preparing.",
    ),
}


def _sync(awaitable: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)
    if hasattr(awaitable, "close"):
        awaitable.close()
    raise RuntimeError("Use the async method inside a running event loop")


def apple_sdk_model(*, native_model: Any = None) -> AppleSdkModel:
    """Select Apple's official Python SDK as an explicit backend."""
    return AppleSdkModel(native_model if native_model is not None else _sdk().SystemLanguageModel())


class AppleSdkModel:
    def __init__(self, native_model: Any) -> None:
        self.native_model = native_model
        self.backend = AppleSdkBackendInfo()
        self.closed = False

    def availability_sync(self) -> AppleSdkAvailability:
        if self.closed:
            raise ModelClosedError("model is closed")
        return _availability(self.native_model)

    async def availability(self) -> AppleSdkAvailability:
        return self.availability_sync()

    def capabilities_sync(self) -> Capabilities:
        if self.closed:
            raise ModelClosedError("model is closed")
        return _CAPABILITIES

    async def capabilities(self) -> Capabilities:
        return self.capabilities_sync()

    def prepare_sync(self) -> AppleSdkAvailability:
        return self.availability_sync()

    async def prepare(self) -> AppleSdkAvailability:
        return self.prepare_sync()

    def open_session_sync(
        self, instructions: Optional[str] = None, *, tools: Optional[list[Any]] = None
    ) -> AppleSdkSession:
        availability = self.availability_sync()
        if not availability:
            raise UnavailableError(
                availability.detail or "Apple Foundation Models is unavailable",
                reason=availability.reason,
            )
        try:
            native_session = _sdk().LanguageModelSession(
                instructions=instructions, model=self.native_model, tools=tools
            )
        except Exception as exc:
            raise BackendError(str(exc), backend=self.backend.kind) from exc
        return AppleSdkSession(native_session, self.native_model)

    async def open_session(
        self, instructions: Optional[str] = None, *, tools: Optional[list[Any]] = None
    ) -> AppleSdkSession:
        return self.open_session_sync(instructions, tools=tools)

    def close(self) -> None:
        self.closed = True
        self.native_model = None


_ResponseFormat = Union[str, Mapping[str, Any], None]


def _options(
    fm: Any,
    *,
    max_output_tokens: Optional[int],
    temperature: Optional[float],
    top_p: Optional[float],
    seed: Optional[int],
) -> Any:
    if max_output_tokens is not None and max_output_tokens <= 0:
        raise InvalidConfigError("max_output_tokens must be positive")
    if temperature is not None and (not math.isfinite(temperature) or temperature < 0):
        raise InvalidConfigError("temperature must be finite and nonnegative")
    if top_p is not None and (not math.isfinite(top_p) or not 0 < top_p <= 1):
        raise InvalidConfigError("top_p must be between 0 and 1")
    if seed is not None and seed < 0:
        raise InvalidConfigError("seed must be nonnegative")
    sampling = (
        fm.SamplingMode.random(probability_threshold=top_p, seed=seed)
        if top_p is not None or seed is not None
        else None
    )
    return fm.GenerationOptions(
        maximum_response_tokens=max_output_tokens,
        temperature=temperature,
        sampling=sampling,
    )


class AppleSdkSession:
    def __init__(self, native_session: Any, native_model: Any) -> None:
        self.native_session = native_session
        self._native_model = native_model
        self.capabilities = _CAPABILITIES
        self.closed = False
        self._busy = False
        self._chunks: list[str] = []

    def _begin(self) -> None:
        if self.closed:
            raise SessionClosedError("session is closed")
        if self._busy:
            raise SessionBusyError("session is busy")
        self._busy = True

    def _prompt(self, prompt: Any) -> Any:
        chunks = "".join(self._chunks)
        self._chunks.clear()
        if isinstance(prompt, list):
            return [chunks, *prompt] if chunks else prompt
        return chunks + (prompt or "")

    def add_query_chunk_sync(self, chunk: str) -> None:
        if self.closed:
            raise SessionClosedError("session is closed")
        if self._busy:
            raise SessionBusyError("session is busy")
        self._chunks.append(chunk)

    async def add_query_chunk(self, chunk: str) -> None:
        self.add_query_chunk_sync(chunk)

    async def generate(
        self,
        prompt: Any = None,
        *,
        max_output_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        seed: Optional[int] = None,
        response_format: _ResponseFormat = None,
    ) -> AiResponse:
        self._begin()
        try:
            fm = _sdk()
            options = _options(
                fm, max_output_tokens=max_output_tokens, temperature=temperature,
                top_p=top_p, seed=seed,
            )
            if response_format not in (None, "text", "json") and not isinstance(response_format, Mapping):
                raise TypeError("response_format must be 'text', 'json' or a JSON schema dict")
            kwargs: dict[str, Any] = {"options": options}
            if isinstance(response_format, Mapping):
                kwargs["json_schema"] = dict(response_format)
            elif response_format == "json":
                raise UnsupportedCapabilityError(
                    "Apple's SDK requires a JSON schema for structured output",
                    capability="structured_output",
                )
            try:
                result = await self.native_session.respond(self._prompt(prompt), **kwargs)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                raise BackendError(str(exc), backend="apple_foundation_models") from exc
            if isinstance(result, str):
                text = result
            elif hasattr(result, "to_json"):
                text = result.to_json()
            else:
                text = str(result)
            return AiResponse(text)
        finally:
            self._busy = False

    def generate_sync(self, prompt: Any = None, **kwargs: Any) -> AiResponse:
        return cast(AiResponse, _sync(self.generate(prompt, **kwargs)))

    def stream(self, prompt: Any = None, **kwargs: Any) -> AppleSdkResponseStream:
        if kwargs.get("response_format") not in (None, "text"):
            raise UnsupportedCapabilityError(
                "Apple's SDK streams text only", capability="structured_output"
            )
        return AppleSdkResponseStream(self, prompt, kwargs)

    async def count_tokens(self, text: str) -> int:
        if self.closed:
            raise SessionClosedError("session is closed")
        try:
            return cast(int, await self._native_model.token_count(text))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise BackendError(str(exc), backend="apple_foundation_models") from exc

    def count_tokens_sync(self, text: str) -> int:
        return cast(int, _sync(self.count_tokens(text)))

    async def cancel(self) -> None:
        raise UnsupportedCapabilityError(
            "Cancel the awaiting task to stop an Apple SDK request", capability="cancellation"
        )

    def cancel_sync(self) -> None:
        raise UnsupportedCapabilityError(
            "Cancel the awaiting task to stop an Apple SDK request", capability="cancellation"
        )

    async def close(self) -> None:
        self.close_sync()

    def close_sync(self) -> None:
        if self._busy:
            raise SessionBusyError("session is busy")
        self.closed = True
        self.native_session = None
        self._native_model = None

    async def __aenter__(self) -> AppleSdkSession:
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        await self.close()
        return False

    def __enter__(self) -> AppleSdkSession:
        return self

    def __exit__(self, *exc: Any) -> Literal[False]:
        self.close_sync()
        return False


class AppleSdkResponseStream(AsyncIterator[str], Iterator[str]):
    def __init__(self, session: AppleSdkSession, prompt: Any, kwargs: dict[str, Any]) -> None:
        self._session = session
        self._prompt_value = prompt
        self._kwargs = kwargs
        self._iterator: Optional[AsyncIterator[str]] = None
        self._previous = ""
        self._closed = False
        self._sync_loop: Optional[asyncio.AbstractEventLoop] = None
        self._sync_thread: Optional[threading.Thread] = None

    def __aiter__(self) -> AppleSdkResponseStream:
        return self

    async def __anext__(self) -> str:
        if self._closed:
            raise StopAsyncIteration
        if self._iterator is None:
            self._session._begin()
            try:
                fm = _sdk()
                options = _options(
                    fm,
                    max_output_tokens=self._kwargs.get("max_output_tokens"),
                    temperature=self._kwargs.get("temperature"),
                    top_p=self._kwargs.get("top_p"),
                    seed=self._kwargs.get("seed"),
                )
                self._iterator = self._session.native_session.stream_response(
                    self._session._prompt(self._prompt_value), options=options
                ).__aiter__()
            except BaseException:
                self._session._busy = False
                raise
        while True:
            try:
                snapshot = str(await self._iterator.__anext__())
            except StopAsyncIteration:
                await self.aclose()
                raise
            except Exception as exc:
                await self.aclose()
                raise BackendError(str(exc), backend="apple_foundation_models") from exc
            except BaseException:
                await self.aclose()
                raise
            if snapshot.startswith(self._previous):
                delta = snapshot[len(self._previous):]
            else:
                delta = snapshot
            self._previous = snapshot
            # The SDK repeats unchanged snapshots; never yield empty deltas.
            if delta:
                return delta

    def __iter__(self) -> AppleSdkResponseStream:
        return self

    def __next__(self) -> str:
        if self._sync_loop is None:
            self._sync_loop = asyncio.new_event_loop()
            self._sync_thread = threading.Thread(target=self._sync_loop.run_forever, daemon=True)
            self._sync_thread.start()
        try:
            return asyncio.run_coroutine_threadsafe(self.__anext__(), self._sync_loop).result()
        except StopAsyncIteration as exc:
            self._stop_sync_loop()
            raise StopIteration from exc
        except BaseException:
            self._stop_sync_loop()
            raise

    def _stop_sync_loop(self) -> None:
        if self._sync_loop is not None:
            loop = self._sync_loop
            thread = self._sync_thread
            self._sync_loop = None
            self._sync_thread = None
            loop.call_soon_threadsafe(loop.stop)
            if thread is not None:
                thread.join()
            loop.close()

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            if self._iterator is not None and hasattr(self._iterator, "aclose"):
                await self._iterator.aclose()
            self._session._busy = False

    def close(self) -> None:
        if self._sync_loop is not None:
            asyncio.run_coroutine_threadsafe(self.aclose(), self._sync_loop).result()
            self._stop_sync_loop()
        else:
            _sync(self.aclose())
