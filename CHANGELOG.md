# Changelog

All notable changes to `python_local_ai` are documented here. The project
follows [Semantic Versioning](https://semver.org); while it is `0.x`, minor
versions may contain breaking changes.

## 0.2.1

### Security
- Wheels are built with `serde_json` 1.0.157, fixing RUSTSEC-2026-0649,
  RUSTSEC-2026-0650 and RUSTSEC-2026-0659, and `tokio` 1.53.4, fixing
  RUSTSEC-2026-0386. Yanked `serde` 1.0.229 and `pin-project-lite` 0.2.17
  are replaced by 1.0.230 and 0.2.19.

## 0.2.0

Built on `rust_local_ai` 0.3.0.

### Added
- **Apple:** streaming with `detect()` (`session.stream(...)`), verified
  against the system model.
- Optional adapter for Apple's Foundation Models Python SDK through
  `apple_sdk_model()`, including common model/session methods and access to
  native SDK objects for advanced features. Streams never yield empty deltas.
- **Windows:** streaming and JSON-schema structured output; the backend name
  shows the system model (Phi Silica, or Aion Instruct as Microsoft replaces
  it); clear errors for low video memory and Game Mode.
- **Ubuntu:** `detect()` falls back to a local Ollama when no inference snap
  is usable. Availability details explain that Ubuntu does not preinstall a
  model yet and what to install.
- `ollama(model=None)`: a local Ollama server at `OLLAMA_HOST` on any OS.

### Fixed
- macOS: the first Apple Foundation Models generation aborted the Python
  process when the extension was built for a deployment target below
  macOS 12 (for example `maturin develop` or an sdist install). The
  extension now carries the `/usr/lib/swift` rpath that the weakly linked
  Swift concurrency runtime needs.

## 0.1.1

### Changed
- Update the native core to `rust_local_ai` 0.2.1, including the Windows
  cancellation fix for OpenAI-compatible and inference-snap backends.
- Validate the package on Python 3.14 in CI and release wheel tests.
- Automatically publish new versions merged to `main` and attach all wheels
  and the source distribution to the matching GitHub Release.

## 0.1.0

First release: PyO3 bindings over `rust_local_ai` 0.2.

### Added
- `detect()`, `LocalAiModel`, `LocalAiSession` and `ResponseStream`, with
  awaitable methods and `_sync` twins that release the GIL while they wait.
- Backends from `rust_local_ai` 0.2: Apple Foundation Models on macOS and
  Windows Phi Silica (both beta), Ubuntu inference snaps on Linux, and any
  local OpenAI-compatible server through `openai_compatible()`.
  `inference_snap()` picks a specific snap; `prepare()` is the only call that
  may start a model download.
- Streams that work with both `async for` and `for`; sessions as `async with`
  and `with` context managers.
- `response_format` for JSON and JSON-schema output where the backend
  supports it.
- A typed `LocalAiError` hierarchy with stable `code` values.
- `python_local_ai.testing.FakeBackend`, the deterministic backend from Rust.
- abi3 wheels for CPython 3.9+ on Linux (glibc and musl), macOS and Windows,
  plus an sdist.
