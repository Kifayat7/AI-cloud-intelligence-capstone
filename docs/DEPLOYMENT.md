# Deploying to Streamlit Community Cloud (free)

> **Honest note:** I could not deploy to Streamlit Cloud myself. The steps follow Streamlit's documented process and the
> app was tested locally with the real models (88 tests). Free-tier limits change, so check Streamlit's current docs.

## Know the memory cost first (measured on a CPU, one page at a time)
| Part | Peak memory |
|---|---|
| App + scikit-learn pages | ~0.23 GB |
| YOLO26n-cls or YOLO26n (Image Recognition, Edge demo) | ~0.43 GB |
| **RapidOCR** (lightweight OCR) | ~0.45 GB |
| **Fine-tuning** the image classifier (5 epochs) | ~0.78 GB (about 1 minute on a modest CPU) |
| **EasyOCR + CRAFT**, Fast 1024 / Balanced 1280 / Detailed 2560 | **~1.2 / 1.6 / 2.0 GB** |

Fine-tuning is the most CPU-hungry action. On a free host, keep the sliders low (few epochs, small images, fewer images per class) or run training locally. ONNX export memory was not measured.

The free tier has limited memory (check the current figure in Streamlit's docs). **EasyOCR + CRAFT may not fit**, so for
the free deployment set the secret `OCR_ENGINE = "rapidocr"` (see step 6). The YOLO pages should fit.

## Step by step
1. **Put the model files in the repo** under `models/pretrained/` (see `models/pretrained/README.md`).
   - `yolo26n.pt` and `yolo26n-cls.pt` are small (about 6 MB each): commit them.
   - `craft_mlt_25k.pth` is 83 MB and `english_g2.pth` is 15 MB. GitHub's **web upload limit is 25 MB per file**, so use
     `git push` from the command line (limit 100 MB per file; GitHub warns above 50 MB).
   - If you skip these files the app downloads the official ones on first use (slower cold starts).
2. **Create a GitHub repository** and push: `git add . && git commit -m "capstone" && git push`. Confirm `.env` is **not** included.
3. Go to **share.streamlit.io**, click **Create app**, choose the repo, branch `main`, main file `app.py`.
4. **Advanced settings:** choose **Python 3.11**.
5. Click **Deploy** (the first build takes several minutes: PyTorch, Ultralytics, EasyOCR).
6. **Advanced settings > Secrets**, add:
   ```toml
   OCR_ENGINE = "rapidocr"
   LOW_MEMORY_MODE = "true"
   ```
7. Test in this order: Dashboard, Text, Training, Evaluation, AutoML, Cloud, About, Document Analysis (upload
   `assets/sample_invoice.png`), Image Recognition, Edge AI.

## If something fails
| Symptom | Fix |
|---|---|
| Build fails or times out installing packages | Replace `requirements.txt` with `requirements-lite.txt` (no PyTorch). OCR still works; Image Recognition and Edge demo are unavailable. |
| App restarts / "resource limits" on the Document page | Choose **RapidOCR** in the page (or set the secret above) and use a smaller image. |
| `ImportError: libGL.so.1` | Keep `packages.txt` (contains `libgl1`) in the repository root, then reboot the app. |
| Image page says weights could not be loaded | Check that `models/pretrained/yolo26n*.pt` are in the repo, or that the host can reach the internet to download them. |
| Slow first request after sleep | Models load again after a cold start. Expected on free hosting. |
| Wrong Python version errors | Delete and redeploy the app, choosing Python 3.11. |

## Things to remember
- **Disk is temporary.** Counters, logs and the trained classifier reset on restart (the classifier retrains in seconds).
- **Counters are shared** by all visitors. Uploads are processed in memory and never saved.
- **Do not add Huawei credentials** to a public deployment.
- **Licence:** Ultralytics YOLO is AGPL-3.0. If you publish or deploy it, read the licence and consider what it means for
  your own code (see README).

## Alternative
A free CPU Space on Hugging Face has more memory and may run EasyOCR + CRAFT. Not tested here.
