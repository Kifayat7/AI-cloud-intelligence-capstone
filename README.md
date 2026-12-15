# AI-Powered Cloud Document & Image Intelligence System

Huawei Cloud **HCCDA-AI Capstone Project**. A zero-cost, local-first AI web app (Streamlit) that combines OCR, NLP,
computer vision, machine learning, AutoML-style experiments and edge-AI concepts, with **optional, disabled-by-default**
adapters for Huawei Cloud services.

## What is really working (and what is not)
| Page | Working | Not done |
|---|---|---|
| Training / Evaluation / AutoML | Real fine-tuning of your pretrained classifier and real metrics, on **synthetic** images | Real documents, ModelArts |
| Edge AI | Real ONNX export + benchmark of your YOLO models | Deployment to a HiLens device |
| Cloud Integration | Real Huawei SDK clients, checked against a local mock server; ModelArts package builder (its script was run locally) | Any call to the real Huawei service (needs your account); automated ModelArts jobs; HiLens |

## Honesty statement
| Label | Meaning in this project |
|---|---|
| ✅ Local AI (working) | Runs inside the app: OCR, sentiment/category/keywords/summary/language, image classification and object detection, classifier training, evaluation, AutoML comparison |
| 🔌 Huawei integration point | Adapters/documentation for OBS, OCR, NLP, Vision, ModelArts, HiLens. **Disabled by default and not verified against a live account.** NLP, Vision, ModelArts and HiLens are documentation only |
| 🧪 Simulated demonstration | Edge demo (local timing with smaller inputs). **No HiLens device or service is used** |
| ☁️ Optional deployment | Streamlit Community Cloud deployment guide (`docs/DEPLOYMENT.md`) |

Nothing in the app is ever shown as "connected" to Huawei Cloud unless a real call succeeded.

## Objectives
Build a working $0 AI platform; show the full ML lifecycle; keep Huawei services swappable behind adapters; be transparent about what is real.

## Problem statement
Organisations receive documents and images in many formats and must extract data, understand text and sort files quickly. Managed cloud AI is powerful but costs money; this project shows the same workflow with open-source tools and a clear path to Huawei Cloud.

## Pages
| Page | What it does | Tech |
|---|---|---|
| Dashboard | Live counters and charts (sample data is labelled) | Plotly |
| Document Analysis | PDF/JPG/PNG upload, preview, OCR, 6 fields, document type, TXT/CSV | EasyOCR + **CRAFT** (RapidOCR optional), PyMuPDF |
| Text Intelligence | Category, sentiment, keywords, summary, language; JSON/CSV | scikit-learn, VADER (optional Hugging Face model), langdetect |
| Image Recognition | **Classify** (top-k labels) or **Detect objects** (boxes, counts); JSON/CSV/annotated PNG | Ultralytics **YOLO26n-cls / YOLO26n** |
| AI Model Training | **Fine-tune your pretrained YOLO26n-cls** on page images (transfer learning), or train a text classifier; try both | Ultralytics, scikit-learn |
| Model Evaluation | Accuracy, precision, recall, F1, confusion matrix, mistakes (with the wrongly classified page images) for both models | scikit-learn, Plotly |
| AutoML Experiments | Compare fine-tuning settings (epochs, image size) and four text algorithms; set the best as active | Ultralytics, scikit-learn |
| Edge AI / HiLens | Concepts, diagrams, cloud vs edge, timing demo, **real ONNX export** with a PyTorch-vs-ONNX benchmark and download | PyTorch, ONNX Runtime, Graphviz |
| Cloud Integration | Honest adapter status, optional real test calls (OBS, OCR, NLP, Vision), ModelArts package download | Huawei SDKs (optional) |
| About Project | Goals, architecture, limits | — |

## The pretrained models (not built from scratch)
| File in `models/pretrained/` | Role | Notes |
|---|---|---|
| `craft_mlt_25k.pth` | OCR **text detection** (CRAFT) | Used by EasyOCR; checksum matches EasyOCR's official file |
| `english_g2.pth` | OCR **text recognition** | CRAFT only finds text; EasyOCR also needs this recogniser (included, 15 MB) |
| `yolo26n-cls.pt` | Image **classification** (ImageNet, 1,000 classes) | Ultralytics YOLO26 |
| `yolo26n.pt` | **Object detection** (COCO, 80 classes) | Ultralytics YOLO26 |

Nothing is trained from scratch for vision: the Training page **fine-tunes** `yolo26n-cls.pt` (transfer learning). The only model trained from scratch is the small scikit-learn text classifier.
Copy your three files into `models/pretrained/` (names must match). If a file is missing, the official one is downloaded.

**Licence note:** Ultralytics YOLO is released under **AGPL-3.0**. Read it before publishing or deploying this project, and
credit the models you use (Ultralytics YOLO26, CRAFT, EasyOCR).

**Fine-tuning on a CPU:** 5 epochs took ~26 s of training (~55 s with dataset generation), peak ~0.78 GB, ~94 to 95% test accuracy on synthetic pages.

**Measured on a CPU:** EasyOCR+CRAFT peak memory ~1.2 GB (Fast) to ~2.0 GB (Detailed) and ~12 to 17 s per invoice page on a
single thread; RapidOCR ~0.45 GB and ~4 s; each YOLO model ~0.43 GB and well under a second to a few seconds.

## Install and run (local)
Python 3.11 recommended. Copy the model files into `models/pretrained/` first.
```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt  # CPU PyTorch, Ultralytics, EasyOCR, RapidOCR
streamlit run app.py
```
Lighter install without PyTorch: `pip install -r requirements-lite.txt` (OCR via RapidOCR; Image Recognition and Edge demo unavailable).
Choose the OCR engine on the Document page, or set `OCR_ENGINE=rapidocr|easyocr`.
Optional Huawei SDKs: `pip install -r requirements-huawei.txt`.

## Deploy for free
See **`docs/DEPLOYMENT.md`** (Streamlit Community Cloud, step by step, with limits and fixes).

## Dataset
Synthetic, 800 train / 200 test documents, 4 classes (`dataset/README.md`). Regenerate with `python -m modules.dataset_builder`.

## Model evaluation (this run)
Logistic Regression on the held-out test set: accuracy about 0.99 (macro precision/recall/F1 about 0.99). The four algorithms
land within roughly 0.98 to 0.99. **These are optimistic because the data is synthetic.** Re-run on the Model Evaluation page.

## Security
- Secrets only via environment variables / Streamlit secrets; `.env` and `secrets.toml` are git-ignored; `CloudConfig` never prints keys.
- Uploads: extension, size (10 MB), real file-signature and decompression-bomb checks; processed in memory, never written to disk.
- Spreadsheet-formula injection is neutralised in CSV exports; user text is HTML-escaped in cards.
- Do not put real Huawei credentials in a public deployment.

## Testing
```bash
pip install -r requirements-dev.txt
python -m pytest -v
```
See `docs/TESTING_REPORT.md`.

## Folder structure
`app.py` router · `ui/` pages · `modules/` AI logic · `cloud/` Huawei adapters · `edge/` edge demo · `config/` settings ·
`utils/` validators, helpers, memory · `dataset/` CSVs · `notebooks/model_training.ipynb` · `docs/` diagrams and guides · `tests/`.

## Limitations
Synthetic dataset; rule-based field extraction; ImageNet's 1,000 / COCO's 80 classes only; extractive (not abstractive) summaries;
free hosting memory limits; Huawei adapters checked only against the real SDK code and a mock server (never a live account); HiLens not deployed; counters shared and reset on restart.

## Future improvements
Real labelled documents, layout-aware extraction, verify and wire Huawei OCR/NLP, train and serve on ModelArts, quantised model on a HiLens device, persistent storage and user accounts.

## Screenshots
Add your own after running the app (Dashboard, Document Analysis, Model Evaluation) to a `docs/screenshots/` folder.
