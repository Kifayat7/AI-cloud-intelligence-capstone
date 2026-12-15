"""Huawei Cloud OBS (Object Storage Service) adapter.

Status: uses the official esdk-obs-python SDK. Checked against a local mock server, NOT against a live
account. Disabled unless enabled and configured (see cloud/base.py).
"""
from __future__ import annotations

from pathlib import Path

from cloud.base import Adapter, guarded_call


class OBSAdapter(Adapter):
    service = "OBS"
    sdk_module = "obs"
    sdk_install = "pip install esdk-obs-python"
    billable = True  # storage and traffic are billed; listing buckets itself is a read-only request

    def _client(self):
        from obs import ObsClient  # imported lazily so the app works without the SDK

        return ObsClient(
            access_key_id=self.config.access_key,
            secret_access_key=self.config.secret_key,
            server=self.endpoint or f"https://obs.{self.config.region}.myhuaweicloud.com",
        )

    def list_buckets(self) -> list[str]:
        self.require_ready()
        client = self._client()
        try:
            resp = client.listBuckets()
            if resp.status >= 300:
                raise RuntimeError(f"HTTP {resp.status}")
            return [b.name for b in (resp.body.buckets or [])]
        finally:
            client.close()

    def test_connection(self) -> tuple[bool, str]:
        """Read-only check: list the account's buckets."""
        def run():
            names = self.list_buckets()
            return f"OBS responded successfully ({len(names)} bucket(s) visible)."
        return guarded_call(self, run)

    def upload_file(self, bucket: str, object_key: str, file_path: str | Path) -> str:
        """Upload one file. Not called anywhere automatically; you must call it yourself."""
        self.require_ready()
        client = self._client()
        try:
            resp = client.putFile(bucket, object_key, str(file_path))
            if resp.status >= 300:
                raise RuntimeError(f"OBS upload failed with HTTP {resp.status}")
            return f"obs://{bucket}/{object_key}"
        finally:
            client.close()

    def upload_bytes(self, bucket: str, object_key: str, data: bytes) -> str:
        """Upload in-memory data (for example the ModelArts package). Only runs when you press the button."""
        self.require_ready()
        client = self._client()
        try:
            resp = client.putContent(bucket, object_key, data)
            if resp.status >= 300:
                raise RuntimeError(f"OBS upload failed with HTTP {resp.status}")
            return f"obs://{bucket}/{object_key}"
        finally:
            client.close()
