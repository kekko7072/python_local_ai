import asyncio
import sys
from types import SimpleNamespace

import pytest

import python_local_ai as lai


class Model:
    def __init__(self, available=True):
        self.ready = available

    def is_available(self):
        reason = None if self.ready else SimpleNamespace(name="MODEL_NOT_READY")
        return self.ready, reason

    async def token_count(self, text):
        return len(text.split())


class Session:
    def __init__(self, instructions=None, model=None, tools=None):
        self.instructions = instructions
        self.model = model
        self.tools = tools
        self.calls = []

    async def respond(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        await asyncio.sleep(0)
        if "json_schema" in kwargs:
            return SimpleNamespace(to_json=lambda: '{"answer":"reply"}')
        return "reply"

    async def stream_response(self, prompt, options=None):
        self.calls.append((prompt, options))
        for snapshot in ("a", "a", "ab", "abc", "abc"):
            yield snapshot


@pytest.fixture(autouse=True)
def fake_apple(monkeypatch):
    module = SimpleNamespace(
        SystemLanguageModel=Model,
        LanguageModelSession=Session,
        GenerationOptions=lambda **kwargs: kwargs,
        SamplingMode=SimpleNamespace(random=lambda **kwargs: kwargs),
    )
    monkeypatch.setitem(sys.modules, "apple_fm_sdk", module)


def test_model_availability_and_generate():
    model = lai.apple_sdk_model()
    assert model.backend.kind == "apple_foundation_models"
    assert model.capabilities_sync().vision
    assert model.availability_sync()
    with model.open_session_sync("be brief") as session:
        assert session.count_tokens_sync("one two") == 2
        session.add_query_chunk_sync("hello ")
        response = session.generate_sync("world", temperature=0.3, top_p=0.8)
        assert isinstance(response, lai.AiResponse)
        assert response.text == "reply"
        prompt, kwargs = session.native_session.calls[-1]
        assert prompt == "hello world"
        assert kwargs["options"]["sampling"]["probability_threshold"] == 0.8
    assert session.closed


def test_unavailable_and_closed():
    model = lai.apple_sdk_model(native_model=Model(False))
    availability = model.availability_sync()
    assert availability.reason == "model_not_ready"
    assert availability.detail == "The system model is downloading or preparing."
    with pytest.raises(lai.UnavailableError):
        model.open_session_sync()
    model.close()
    with pytest.raises(lai.ModelClosedError):
        model.availability_sync()


def test_async_stream_is_deltas():
    async def run():
        session = await lai.apple_sdk_model().open_session()
        assert [chunk async for chunk in session.stream("hi")] == ["a", "b", "c"]
        assert (await session.generate("again")).text == "reply"
        await session.close()

    asyncio.run(run())


def test_sync_stream_is_deltas():
    session = lai.apple_sdk_model().open_session_sync()
    assert list(session.stream("hi")) == ["a", "b", "c"]
    assert session.generate_sync("again").text == "reply"


def test_config_validation_preserves_chunks():
    session = lai.apple_sdk_model().open_session_sync()
    session.add_query_chunk_sync("first ")
    with pytest.raises(lai.InvalidConfigError):
        session.generate_sync("bad", top_p=2)
    assert session.generate_sync("second").text == "reply"
    assert session.native_session.calls[-1][0] == "first second"


def test_json_schema_response():
    session = lai.apple_sdk_model().open_session_sync()
    response = session.generate_sync(
        "answer", response_format={"type": "object", "properties": {"answer": {"type": "string"}}}
    )
    assert response.text == '{"answer":"reply"}'
    with pytest.raises(lai.UnsupportedCapabilityError):
        session.generate_sync("answer", response_format="json")
