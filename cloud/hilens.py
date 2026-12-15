"""Huawei HiLens: INTEGRATION POINT ONLY.

HiLens deployment needs a registered edge device (for example a HiLens Kit) and is done through
the HiLens console, not from this application. See edge/hilens_demo.py for the local demo.
"""
from cloud.base import Adapter


class HiLensAdapter(Adapter):
    service = "HiLens"
    sdk_module = ""
    implemented = False
    billable = True
