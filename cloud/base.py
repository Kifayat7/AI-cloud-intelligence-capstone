"""Shared pieces for the optional Huawei Cloud adapters.

RULES THIS PROJECT FOLLOWS
* Everything here is OFF by default. Nothing is sent to Huawei Cloud unless
  ENABLE_HUAWEI_CLOUD=true AND credentials are set AND the SDK is installed.
* A service is shown as "Connected" ONLY after a real call succeeded in this process.
* Secrets are read from environment variables, never stored in code, never displayed.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
from dataclasses import dataclass, field

# Status texts shown in the UI
DISABLED = "Disabled (default)"
NO_CREDENTIALS = "Credentials missing"
NO_SDK = "SDK not installed"
UNVERIFIED = "Configured, not verified"
VERIFIED = "Connected (verified in this session)"
FAILED = "Connection test failed"
NOT_IMPLEMENTED = "Integration point only (not implemented)"
REGION_UNSUPPORTED = "Region not supported for this service"


class CloudNotAvailable(Exception):
    """Raised when an adapter is used while it is disabled or not configured."""


@dataclass(frozen=True)
class CloudConfig:
    enabled: bool
    access_key: str = field(repr=False)   # repr=False: keys never appear in logs or error messages
    secret_key: str = field(repr=False)
    region: str
    project_id: str

    @property
    def has_credentials(self) -> bool:
        return all((self.access_key, self.secret_key, self.region, self.project_id))


def load_config() -> CloudConfig:
    g = lambda k: os.getenv(k, "").strip()  # noqa: E731
    return CloudConfig(
        enabled=g("ENABLE_HUAWEI_CLOUD").lower() == "true",
        access_key=g("HUAWEI_AK"), secret_key=g("HUAWEI_SK"),
        region=g("HUAWEI_REGION"), project_id=g("HUAWEI_PROJECT_ID"),
    )


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


# Process-wide record of services that passed a real connection test.
_VERIFIED: dict[str, str] = {}
_FAILED: dict[str, str] = {}


def mark_verified(service: str) -> None:
    _VERIFIED[service] = "ok"
    _FAILED.pop(service, None)


def mark_failed(service: str, reason: str) -> None:
    _FAILED[service] = reason
    _VERIFIED.pop(service, None)


class Adapter:
    """Base class: status checks that never touch the network."""

    service = "Service"
    sdk_module = ""          # import name of the SDK, e.g. "obs"
    sdk_install = ""         # pip command shown to the user
    implemented = True       # False for integration points that are documentation only
    billable = True          # whether a real call may be charged

    region_class_path = ""   # "module:ClassName" of the SDK's region table, used to check the region

    def __init__(self, config: CloudConfig | None = None, endpoint: str | None = None):
        self.config = config or load_config()
        self.endpoint = endpoint   # only for tests against a local mock server

    def region_supported(self) -> bool:
        """True if the SDK knows this service in the configured region (or cannot tell)."""
        if not self.region_class_path or self.endpoint:
            return True
        try:
            module_name, class_name = self.region_class_path.split(":")
            region_cls = getattr(importlib.import_module(module_name), class_name)
            region_cls.value_of(self.config.region)
            return True
        except (KeyError, ValueError):
            return False
        except Exception:
            return True

    def status(self) -> str:
        if not self.implemented:
            return NOT_IMPLEMENTED
        if not self.config.enabled:
            return DISABLED
        if not self.config.has_credentials:
            return NO_CREDENTIALS
        if self.sdk_module and not module_available(self.sdk_module):
            return NO_SDK
        if not self.region_supported():
            return REGION_UNSUPPORTED
        if self.service in _VERIFIED:
            return VERIFIED
        if self.service in _FAILED:
            return FAILED
        return UNVERIFIED

    def require_ready(self) -> None:
        """Call at the start of any method that would contact the cloud."""
        st = self.status()
        if st not in (UNVERIFIED, VERIFIED, FAILED):
            raise CloudNotAvailable(f"{self.service}: {st}")

    def can_test(self) -> bool:
        return self.status() in (UNVERIFIED, VERIFIED, FAILED)

    def test_connection(self) -> tuple[bool, str]:
        """Override in adapters where a harmless real call exists."""
        return False, "No safe connection test is available for this service."

    def sdk_hint(self) -> str:
        return self.sdk_install


def build_sdk_client(client_cls, region_cls, config: CloudConfig, endpoint: str | None = None):
    """Create a Huawei SDK client. Uses the SDK's own region table unless a test endpoint is given."""
    from huaweicloudsdkcore.auth.credentials import BasicCredentials

    credentials = BasicCredentials(config.access_key, config.secret_key, config.project_id)
    builder = client_cls.new_builder(client_cls).with_credentials(credentials)
    builder = builder.with_endpoint(endpoint) if endpoint else builder.with_region(region_cls.value_of(config.region))
    return builder.build()


def tiny_test_image() -> bytes:
    """A small PNG with the word TEST, used for connection tests of image services."""
    import io

    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (240, 80), "white")
    ImageDraw.Draw(img).text((20, 20), "TEST 123", fill="black", font=ImageFont.load_default(size=36))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def guarded_call(adapter: "Adapter", func) -> tuple[bool, str]:
    """Run func() (which returns a success message). Records verified/failed; never raises SDK errors."""
    adapter.require_ready()
    try:
        message = func()
    except Exception as exc:
        mark_failed(adapter.service, type(exc).__name__)
        detail = getattr(exc, "error_msg", "") or getattr(exc, "error_code", "") or type(exc).__name__
        return False, f"{adapter.service} call failed ({detail}). Check the region, keys, permissions and that the service is activated."
    mark_verified(adapter.service)
    return True, message
