"""Huawei Cloud NLP adapter (basic Sentiment Analysis).

Uses the real SDK classes (huaweicloudsdknlp.v2). Per Huawei's API reference: text is limited to 180
characters, `lang` is 'zh' or 'en', and the result label is 1 = positive, 0 = negative.
Checked against the SDK code and a local mock server. NOT checked against the live service. Billable.
The SDK's region table lists this service only in cn-north-4, and the status column reflects that.
"""
from __future__ import annotations

from cloud.base import Adapter, build_sdk_client, guarded_call


class HuaweiNLPAdapter(Adapter):
    service = "NLP"
    sdk_module = "huaweicloudsdknlp"
    sdk_install = "pip install huaweicloudsdknlp huaweicloudsdkcore"
    region_class_path = "huaweicloudsdknlp.v2.region.nlp_region:NlpRegion"
    billable = True

    def analyze_sentiment(self, text: str, lang: str = "en") -> dict:
        """Returns {'label': 1|0, 'sentiment': 'Positive'|'Negative', 'confidence': float}."""
        self.require_ready()
        from huaweicloudsdknlp.v2 import HWCloudSentimentReq, NlpClient, RunSentimentRequest
        from huaweicloudsdknlp.v2.region.nlp_region import NlpRegion

        client = build_sdk_client(NlpClient, NlpRegion, self.config, self.endpoint)
        request = RunSentimentRequest()
        request.body = HWCloudSentimentReq(content=text[:180], lang=lang)   # the API reads at most 180 characters
        response = client.run_sentiment(request)
        res = response.result
        return {"label": res.label, "sentiment": "Positive" if res.label == 1 else "Negative",
                "confidence": res.confidence}

    def test_connection(self) -> tuple[bool, str]:
        def run():
            r = self.analyze_sentiment("This is a good service.", "en")
            return f"Huawei NLP answered: {r['sentiment']} ({r['confidence']:.2f})"
        return guarded_call(self, run)
