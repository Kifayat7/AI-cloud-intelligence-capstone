"""Test helper: runs app.py with a fake file uploader and optional auto-clicked buttons."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import streamlit as st
class Up:
    def __init__(self, name, data): self.name, self._d = name, data
    def getvalue(self): return self._d
FILE = os.environ["UPFILE"]
st.file_uploader = lambda *a, **k: Up(os.path.basename(FILE), open(FILE, "rb").read())
_b = st.button
st.button = lambda label, *a, **k: True if any(w in label for w in os.environ.get("CLICK","").split("|") if w) else _b(label, *a, **k)
exec(open("app.py").read())
