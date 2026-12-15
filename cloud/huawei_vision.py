"""Huawei Cloud image recognition adapter (Image Tagging).

Uses the real SDK classes (huaweicloudsdkimage.v2). Checked against the SDK code and a local mock
server. NOT checked against the live service. Billable.
"""
from __future__ import annotations

import base64

from cloud.base import Adapter, build_sdk_client, guarded_call, tiny_test_image


class HuaweiVisionAdapter(Adapter):
    service = "Vision"
    sdk_module = "huaweicloudsdkimage"
    sdk_install = "pip install huaweicloudsdkimage huaweicloudsdkcore"
    region_class_path = "huaweicloudsdkimage.v2.region.image_region:ImageRegion"
    billable = True

    def tag_image(self, image_bytes: bytes, limit: int = 5, threshold: float = 60.0) -> list[dict]:
        """Returns [{'tag', 'confidence'}] (confidence as a percentage number)."""
        self.require_ready()
        from huaweicloudsdkimage.v2 import ImageClient, ImageTaggingReq, RunImageTaggingRequest
        from huaweicloudsdkimage.v2.region.image_region import ImageRegion

        client = build_sdk_client(ImageClient, ImageRegion, self.config, self.endpoint)
        request = RunImageTaggingRequest()
        request.body = ImageTaggingReq(image=base64.b64encode(image_bytes).decode("ascii"), language="en",
                                       limit=limit, threshold=threshold)
        response = client.run_image_tagging(request)
        return [{"tag": t.tag, "confidence": float(t.confidence)} for t in (response.result.tags or [])]

    def test_connection(self) -> tuple[bool, str]:
        def run():
            tags = self.tag_image(tiny_test_image(), threshold=0.0)
            return f"Huawei image tagging answered with {len(tags)} tag(s)."
        return guarded_call(self, run)
