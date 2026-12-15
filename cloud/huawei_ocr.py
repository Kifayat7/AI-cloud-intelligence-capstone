"""Huawei Cloud OCR adapter (General Text recognition).

The request and response classes are the real ones from the official Python SDK (huaweicloudsdkocr).
Checked against the SDK code and a local mock server. NOT checked against the live service.
Every call is billable, so the app only calls it when you press a button and tick the confirmation.
"""
from __future__ import annotations

import base64

from cloud.base import Adapter, build_sdk_client, guarded_call, tiny_test_image


class HuaweiOCRAdapter(Adapter):
    service = "OCR"
    sdk_module = "huaweicloudsdkocr"
    sdk_install = "pip install huaweicloudsdkocr huaweicloudsdkcore"
    region_class_path = "huaweicloudsdkocr.v1.region.ocr_region:OcrRegion"
    billable = True

    def recognize_text(self, image_bytes: bytes) -> dict:
        """Send one image to Huawei OCR. Returns {'text', 'words': [{'words', 'confidence'}]}."""
        self.require_ready()
        from huaweicloudsdkocr.v1 import GeneralTextRequestBody, OcrClient, RecognizeGeneralTextRequest
        from huaweicloudsdkocr.v1.region.ocr_region import OcrRegion

        client = build_sdk_client(OcrClient, OcrRegion, self.config, self.endpoint)
        request = RecognizeGeneralTextRequest()
        request.body = GeneralTextRequestBody(image=base64.b64encode(image_bytes).decode("ascii"))
        response = client.recognize_general_text(request)
        blocks = response.result.words_block_list or []
        return {"text": "\n".join(b.words for b in blocks),
                "words": [{"words": b.words, "confidence": b.confidence} for b in blocks]}

    def test_connection(self) -> tuple[bool, str]:
        def run():
            result = self.recognize_text(tiny_test_image())
            return f"Huawei OCR answered. It read {len(result['words'])} text block(s): {result['text'][:40]!r}"
        return guarded_call(self, run)
