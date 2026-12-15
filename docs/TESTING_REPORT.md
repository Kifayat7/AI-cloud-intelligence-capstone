# Testing report

Environment A (full): Python 3.11, PyTorch 2.15 (CPU), Ultralytics 8.4.234, EasyOCR 1.7.2, ONNX 1.17, Streamlit 1.40.2,
Huawei SDKs installed. **118 passed, 2 skipped.** Environment B (plain, none of the heavy packages): **83 passed, 8 skipped**
(real-model tests skip themselves and the app shows friendly messages). Run: `python -m pytest -v`

| Area | What was tested | Result |
|---|---|---|
| Model files | checksums of CRAFT (= EasyOCR's official file), english_g2 and both YOLO files | pass |
| YOLO26n-cls / YOLO26n (real) | classify and detect a real photo; threshold behaviour; valid boxes | pass |
| EasyOCR + CRAFT (real) | reads the sample invoice, all 6 fields | pass |
| **Fine-tuning (real)** | progress callbacks, scores, saving/activating, classify a page image, evaluate matches training, concurrent runs refused, limits enforced, AutoML comparison | pass |
| Dataset | no image shared between train/val/test, four classes | pass |
| **ONNX export (real)** | file produced, same result as PyTorch, speed compared | pass |
| **Huawei SDK clients vs mock server** | OCR/NLP/Vision/OBS requests are built and signed, documented paths hit, secret key never sent, responses parsed, 180-char NLP limit, region table respected, unreachable service handled, disabled adapters refuse to call | pass |
| ModelArts package | layout correct and its training script **runs** (accuracy > 0.9) | pass |
| OCR / NLP / classifier / AutoML text | as before (fields, email repair, sentiment engines, metrics, leakage) | pass |
| UI | all 10 pages; Training, Evaluation, AutoML, Edge export and Cloud flows; no keys shown | pass |

## Measured (CPU, one thread)
Memory peak: app 0.23 GB; YOLO model 0.43 GB; RapidOCR 0.45 GB; EasyOCR+CRAFT 1.2 to 2.0 GB; fine-tuning (5 epochs) 0.78 GB.
Fine-tuning 5 epochs: about 26 s training, test accuracy 94 to 95% (synthetic data).

## NOT tested (be honest in your demo)
- **Any call to the real Huawei Cloud services.** The adapters use the real SDK classes and were checked against a mock server that I wrote from Huawei's documentation, so they show the requests are well-formed, not that the live service accepts them.
- **ModelArts jobs and HiLens deployment** (not automated).
- **A Streamlit Community Cloud deployment** and **older PyTorch versions**.
- **The optional Hugging Face sentiment model.**
- **Real-world accuracy**: both document datasets are synthetic.
