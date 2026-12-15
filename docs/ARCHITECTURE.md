# System architecture

```mermaid
flowchart TB
  user([User]) --> app["app.py router + ui/ pages (Streamlit)"]
  app --> ocr["modules/ocr.py<br/>RapidOCR or EasyOCR"]
  app --> nlp["modules/nlp.py<br/>HF sentiment, scikit-learn, langdetect"]
  app --> vis["modules/vision.py<br/>PyTorch / torchvision"]
  app --> ml["modules/document_classifier.py<br/>automl.py, model_evaluation.py"]
  app --> edge["edge/hilens_demo.py<br/>local simulation"]
  app -. "disabled by default" .-> cloud["cloud/*.py adapters"]
  cloud -.-> obs[(Huawei OBS)]
  cloud -.-> hocr[Huawei OCR]
  cloud -.-> ma[ModelArts]
  ocr --> util["utils/: validators, helpers, memory"]
  nlp --> util
  vis --> util
  ml --> data[(dataset/ CSV + models/saved_models)]
```

| Layer | Folder | Rule |
|---|---|---|
| Frontend | `app.py`, `ui/` | No AI logic; pages call modules |
| Backend AI | `modules/` | No Streamlit imports |
| Edge demo | `edge/` | Clearly labelled simulation |
| Cloud adapters | `cloud/` | Off by default; status never claims "connected" without a real successful call |
| Config / utils | `config/`, `utils/` | Environment variables only for secrets; validation; logging; memory manager |

The four honesty labels used in the UI: **Local AI (working)**, **Huawei integration point**,
**Simulated demonstration**, **Optional deployment**.
