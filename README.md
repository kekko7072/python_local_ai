# python_local_ai

OS-native, on-device AI for Python. The default backends use a thin
[PyO3](https://pyo3.rs) binding over
[`rust_local_ai`](https://github.com/kekko7072/rust_local_ai), so their
capability checks and safety rules are implemented once in Rust. An optional
adapter also supports Apple's official Python SDK.
Part of [Universal Local AI](https://github.com/kekko7072/universal_local_ai)
([vezz.io](https://vezz.io)).

> Early `0.x`, built on `rust_local_ai` 0.3. The default backends depend on
> that core: see the table below. This package never downloads a model or
> installs a provider.

## Install

```sh
pip install python_local_ai
```

Wheels are published for CPython 3.9+ (one `abi3` wheel per platform):

| Platform | Wheels | Backend |
|---|---|---|
| macOS 12+ (Apple silicon, Intel) | `arm64`, `x86_64` | Apple Foundation Models on macOS 26+ with Apple Intelligence (text, streaming, token counting); otherwise reports why it is unavailable |
| Linux (glibc and musl) | `x86_64`, `aarch64` | An Ubuntu inference snap (for example `gemma4`), else a local Ollama. Ubuntu ships no model yet, so install one once: see [Ubuntu](#ubuntu-inference-snaps-and-ollama) |
| Windows | `x64`, `arm64` | Windows AI language model (beta; Phi Silica, becoming Aion Instruct): text, streaming, JSON-schema output. Needs supported hardware and an app with package identity, so a plain `python.exe` reports `provider_not_installed` |
| Any | — | `ollama()` or `openai_compatible()`: a local Ollama, llama.cpp, LM Studio or Foundry Local server |

"beta" means the Rust core builds and type-checks this backend in CI, but it
hasn't yet been run against a real model.

The macOS wheels are built with the macOS 26 SDK, and the release fails if
the Foundation Models bridge is missing. Other platforms fall back to the
sdist, which needs Rust stable (and Xcode on macOS).

### From source

```sh
pip install maturin
maturin develop            # into the active virtualenv
```

## Quick start (blocking)

```python
import python_local_ai as lai

model = lai.detect()                     # never raises, never downloads
availability = model.availability_sync()
if not availability:
    print("unavailable:", availability.reason, availability.detail)
else:
    with model.open_session_sync("You are a helpful assistant.") as session:
        print(session.generate_sync("Explain reinforcement learning simply.").text)
```

## asyncio

Every I/O method is awaitable. Each one also has a `_sync` twin that releases
the GIL while it waits, so other threads keep running.

```python
import asyncio
import python_local_ai as lai

async def main():
    model = lai.detect()
    if not await model.availability():
        return
    async with await model.open_session("Be brief.") as session:
        reply = await session.generate("Why does on-device AI matter?", temperature=0.3)
        print(reply.text, reply.output_tokens)

        if session.capabilities.streaming:
            async for chunk in session.stream("Now say it as a haiku."):
                print(chunk, end="", flush=True)

asyncio.run(main())
```

`session.stream(...)` supports both `async for` and plain `for`. The
generation starts on the first iteration. Call `stream.close()` to stop early
and free the session for the next turn.

## Choosing a backend

```python
model = lai.detect()                                  # the OS-native backend
model = lai.openai_compatible("http://localhost:11434/v1")      # e.g. Ollama
model = lai.openai_compatible("http://127.0.0.1:8080/v1", "qwen3")  # pick a model
model = lai.ollama()                                  # local Ollama at OLLAMA_HOST (any OS)
model = lai.inference_snap("qwen3")                   # a specific Ubuntu snap (Linux)
model = lai.apple_sdk_model()                          # Apple's official Python SDK (macOS, opt-in)
```

`openai_compatible` only accepts plain `http://` URLs on this machine
(`localhost`, `127.0.0.0/8`, `::1`), so prompts never leave it. Without a
model name it uses the first one the server lists.

`model.prepare()` (or `prepare_sync()`) explicitly asks the backend to get its
model ready. On Windows this may start a download of several GB through
Windows Update, so ask the user first. No other call ever downloads anything.

### Apple's Python SDK on macOS

The default macOS backend uses `rust_local_ai`. To use [Apple's official
Foundation Models SDK for Python](https://github.com/apple/python-apple-fm-sdk)
through the same model/session flow, install the optional extra on macOS 26+
with Python 3.10+:

```sh
pip install 'python_local_ai[apple-sdk]'
```

```python
import python_local_ai as lai

model = lai.apple_sdk_model()
if model.availability_sync():
    with model.open_session_sync("Answer briefly.") as session:
        print(session.generate_sync("Hello").text)
```

`AppleSdkModel` and `AppleSdkSession` have the familiar `availability`,
`capabilities`, `open_session`, `generate`, and `stream` methods and their
`_sync` forms. Their `native_model` and `native_session` attributes expose
Apple SDK features such as `ImageAttachment`, guided generation, tools, and
transcripts. An image prompt can be passed through the adapter:

```python
from pathlib import Path
import apple_fm_sdk as fm

with lai.apple_sdk_model().open_session_sync() as session:
    image = fm.ImageAttachment(Path("photo.jpg"))
    print(session.generate_sync(["Describe this image", image]).text)
```

`stream()` converts the SDK's
progressive full-text snapshots to text deltas. `count_tokens()` delegates to
Apple's model token counter. For structured output, pass a JSON schema dict
as `response_format`; Apple's SDK requires a schema and does not support the
plain `"json"` option here. These adapter classes are separate Python classes
from the Rust-backed `LocalAiModel` and `LocalAiSession`.

### Ubuntu (inference snaps and Ollama)

> **Why an install step?** Ubuntu does not preinstall an AI model yet
> ([AI on Ubuntu](https://wiki.ubuntu.com/AI_on_Ubuntu)), so you install one
> once. That is the only reason: nothing else has to be set up, and this
> package never installs anything itself.

Install either a [Canonical inference snap](https://documentation.ubuntu.com/inference-snaps/)
(a model with an engine optimized for the machine):

```sh
sudo snap install gemma4
gemma4 status
```

or [Ollama](https://docs.ollama.com/):

```sh
sudo snap install ollama
ollama pull qwen3:0.6b
```

```python
import python_local_ai as lai

model = lai.inference_snap("gemma4")
if model.availability_sync():
    with model.open_session_sync() as session:
        print(session.generate_sync("Summarize Ubuntu inference snaps.").text)
```

On Linux, `detect()` picks an installed, running inference snap. It reads the
actual local API URL from the snap's `status --format=json` output, so the
port and model name are not hard-coded. See Canonical's
[API guide](https://documentation.ubuntu.com/inference-snaps/how-to/usage/openai-api/).
When no snap is usable, it falls back to a local Ollama server at
`OLLAMA_HOST` (default `127.0.0.1:11434`; remote hosts are ignored), whose
`backend.kind` is `"linux_provider"`. With nothing installed,
`availability().reason` is `provider_not_installed` and `detail` says what to
install. The package never installs or starts snaps, or pulls models.

### Windows AI and Foundry Local

On Windows, `detect()` uses the system language model through the Windows App
SDK `LanguageModel` API (bindings from Windows App SDK AI 2.7.2):

- **Model:** [Microsoft is replacing Phi Silica with Aion Instruct](https://learn.microsoft.com/en-us/windows/ai/apis/phi-silica)
  behind the same API (Insider devices from December 2026, retail from
  January 2027). No code change is needed; `model.backend.name` shows the
  model Windows uses once a session has run.
- **Features:** text generation, streaming, cancellation, and structured
  output: a JSON-schema `response_format` uses
  `GenerateStructuredJsonResponseAsync` (Windows App SDK 2.3+), and `"json"`
  asks for any JSON object. `max_output_tokens` and `seed` are not applied.
- **Requirements:** a Copilot+ PC (NPU), or an NVIDIA RTX 30 series / AMD RX
  9060 series or newer GPU with 6 GB+ of video memory and the vendor's
  current driver. The process needs package identity and the
  `systemAIModels` capability. Windows App SDK 2.6.4+ no longer needs a
  Limited Access Feature token.
- **Model download:** the model is preinstalled on Copilot+ PCs; on GPUs it
  is downloaded on demand. `availability().reason` is then `model_not_ready`,
  and only `prepare()` starts the download (several GB, through Windows
  Update, removable in Settings > System > AI Components), so ask first.
- Low video memory and Game Mode are reported as `BackendError` with an
  explanation.

[Foundry Local](https://learn.microsoft.com/en-us/windows/ai/foundry-local/get-started)
has a separate Python SDK and an optional local REST server. When its REST
server is running, use the existing `openai_compatible(base_url, model)` entry
point with the localhost URL and model ID reported by Foundry Local:

```python
model = lai.openai_compatible(f"{manager.urls[0]}/v1", foundry_model.id)
```

Here `manager` and `foundry_model` are the initialized objects from
[Microsoft's REST server setup](https://learn.microsoft.com/en-us/azure/foundry-local/how-to/how-to-integrate-with-inference-sdks).
The in-process Foundry Local Python SDK is not currently a backend in this
package; its model download lifecycle differs from the Windows AI APIs.

## API

| Rust (`rust_local_ai`) | Python |
|---|---|
| `detect().await` | `detect()` |
| `model.availability()` / `capabilities()` | `await model.availability()` / `model.availability_sync()`, same for `capabilities` |
| `model.open_session(instructions)` | `await model.open_session(instructions)` / `open_session_sync` |
| `session.add_query_chunk` + `generate(config)` | `await session.generate(prompt, *, max_output_tokens, temperature, top_p, seed, response_format)` |
| `session.generate_stream(config)` | `session.stream(prompt, ...)`, a sync or async iterator of `str` |
| `cancel`, `count_tokens`, `close` | same names, plus `_sync` twins, `async with` / `with` |

- `response_format` takes `"text"` (the default), `"json"`, or a JSON-schema
  `dict`. Anything other than text requires `capabilities.structured_output`.
- `Availability` is truthy only when a session can be opened. Its `reason` is
  one of `unsupported_operating_system`, `unsupported_os_version`,
  `unsupported_hardware`, `system_feature_disabled`, `model_not_ready`,
  `provider_not_installed` or `backend_failure`.
- One generation runs per session at a time. A rejected call never adds its
  prompt to the conversation.
- The package is fully typed (`py.typed`, with stubs checked against the
  compiled module by `stubtest` in CI).

## Errors

Every error subclasses `LocalAiError` and carries a stable `code`:

| Exception | `code` | Extra attribute |
|---|---|---|
| `UnavailableError` | `unavailable` | `reason` |
| `UnsupportedCapabilityError` | `unsupported` | `capability` |
| `SessionBusyError` | `busy` | |
| `SessionClosedError` / `ModelClosedError` | `session_closed` / `model_closed` | |
| `InvalidConfigError` (also a `ValueError`) | `invalid_config` | |
| `BackendError` | `backend` | `backend` (the backend kind) |
| `GenerationCancelledError` | `cancelled` | |

`GenerationCancelledError` means `session.cancel()` stopped the generation.
It is deliberately distinct from `asyncio.CancelledError`.

## Testing without OS AI

`python_local_ai.testing.FakeBackend` is the deterministic backend from Rust's
`testing` module, so your tests exercise the same session rules as production:

```python
from python_local_ai.testing import FakeBackend

fake = FakeBackend()
fake.push_response("hello", output_tokens=1)
fake.set_stream_chunks(["a", "b"])
session = fake.model().open_session_sync()
assert session.generate_sync("hi").text == "hello"
assert list(session.stream("go")) == ["a", "b"]
```

It can also simulate unavailability (`set_availability`), backend errors
(`push_backend_error`), close failures (`fail_next_closes`), and a generation
that blocks (`set_generation_blocked`) so you can test busy and cancel paths.

## Development

```sh
python -m venv .venv && . .venv/bin/activate
pip install maturin pytest mypy typing_extensions
maturin develop
pytest                                    # unit tests and doctests
python -m mypy.stubtest python_local_ai._native
cargo fmt --check && cargo clippy --all-targets -- -D warnings
```

CI runs these steps on Linux, macOS and Windows with Python 3.9 and 3.14, runs
the examples, and builds abi3 wheels and an sdist as artifacts. CI never
publishes.

The Rust core comes from crates.io (`rust_local_ai = "0.2.1"` in
`Cargo.toml`, locked in `Cargo.lock`). The resolved version is exposed as
`python_local_ai._native.RUST_LOCAL_AI_VERSION`. To move to a new core,
release `rust_local_ai` first, then bump it here and run the tests.

## Releasing

`.github/workflows/release.yml` releases from `main`. It builds every wheel
and the sdist, tests the installed wheels on Linux, macOS and Windows,
uploads them to PyPI through Trusted Publishing, and creates the GitHub
release `v<version>` with the `CHANGELOG.md` entry and every distribution
attached.

1. One-time setup: on pypi.org, add a *pending trusted publisher* for the
   project `python_local_ai` (owner `kekko7072`, repository
   `python_local_ai`, workflow `release.yml`, environment `pypi`). Do the
   same on test.pypi.org with the environment `testpypi` for dry runs. Then
   create the `pypi` and `testpypi` environments in the GitHub repository
   settings. Adding required reviewers to `pypi` is recommended: every
   release then waits for your approval.
2. Bump the version in `pyproject.toml`, `Cargo.toml` and
   `python/python_local_ai/__init__.py`, and add a `## <version>` entry to
   `CHANGELOG.md`. The workflow refuses mismatched versions.
3. Optional dry run: Actions → Release → Run workflow → `testpypi`.
4. Merge to `main`. A version that is already on PyPI or already tagged is
   skipped, so ordinary merges never publish anything.

Publishing a GitHub release by hand (tag `v<version>`) also works: the
distributions are published and attached to that release.

## For AI assistants

The [Universal Local AI skill](https://vezz.io/universal-local-ai/skill.md)
teaches coding assistants to use this package, and
[llms.txt](https://vezz.io/universal-local-ai/llms.txt) indexes the ecosystem.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), the
same as `rust_local_ai`.
