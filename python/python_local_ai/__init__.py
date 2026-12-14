"""OS-native, on-device AI for Python, powered by rust_local_ai.

>>> import python_local_ai as lai
>>> model = lai.detect()
>>> availability = model.availability_sync()
>>> isinstance(availability.available, bool)
True
"""

from ._errors import (
    BackendError,
    GenerationCancelledError,
    InvalidConfigError,
    LocalAiError,
    ModelClosedError,
    SessionBusyError,
    SessionClosedError,
    UnavailableError,
    UnsupportedCapabilityError,
)
from ._native import (
    AiResponse,
    Availability,
    BackendInfo,
    Capabilities,
    LocalAiModel,
    LocalAiSession,
    ResponseStream,
    detect,
    inference_snap,
    ollama,
    openai_compatible,
)
from .apple_sdk import AppleSdkModel, AppleSdkSession, apple_sdk_model

__version__ = "0.2.0"

__all__ = [
    "AiResponse",
    "AppleSdkModel",
    "AppleSdkSession",
    "Availability",
    "BackendError",
    "BackendInfo",
    "Capabilities",
    "GenerationCancelledError",
    "InvalidConfigError",
    "LocalAiError",
    "LocalAiModel",
    "LocalAiSession",
    "ModelClosedError",
    "ResponseStream",
    "SessionBusyError",
    "SessionClosedError",
    "UnavailableError",
    "UnsupportedCapabilityError",
    "apple_sdk_model",
    "detect",
    "inference_snap",
    "ollama",
    "openai_compatible",
]
