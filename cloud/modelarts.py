"""Huawei Cloud ModelArts: documented workflow + a training-script template.

Nothing here contacts ModelArts. The workflow is the cloud equivalent of what the local
Training and AutoML pages do. Always check the current ModelArts documentation, because
console screens and SDK names change over time.
"""
from __future__ import annotations

import io
import zipfile

from cloud.base import Adapter

WORKFLOW = [
    {"step": "1. Prepare and upload the dataset",
     "local": "dataset/train/train.csv and dataset/test/test.csv",
     "cloud": "Create an OBS bucket and upload the CSV files into folders (for example train/ and test/).",
     "note": "OBS storage and traffic can be billed. Use the same region as ModelArts."},
    {"step": "2. Register the data in ModelArts",
     "local": "modules/document_classifier.load_data()",
     "cloud": "Use ModelArts data management (or point a training job straight at the OBS path).",
     "note": "Labelled text data should be checked for correct labels and class balance."},
    {"step": "3. Train",
     "local": "modules/document_classifier.train_model()",
     "cloud": "Create a training job with a custom script (see the template below), or use the "
              "no-code automated learning (ExeML) workflow if it supports your data type.",
     "note": "Training jobs on CPU/GPU resources are billed per usage. Check the price before starting."},
    {"step": "4. Evaluate",
     "local": "modules/model_evaluation.evaluate()",
     "cloud": "Read the metrics your script writes to the output folder in OBS, or view ModelArts evaluation results.",
     "note": "Use a held-out test set that the model never saw during training."},
    {"step": "5. Deploy an inference service",
     "local": "modules/document_classifier.classify_document()",
     "cloud": "Import the saved model and create an online service (an inference endpoint).",
     "note": "A running endpoint keeps billing until you stop or delete it."},
    {"step": "6. Call the endpoint",
     "local": "Document Analysis + Training pages",
     "cloud": "Send an HTTPS request with the document text and read the predicted category.",
     "note": "Protect the endpoint with authentication. Never put keys in front-end code."},
]

TRAINING_SCRIPT_TEMPLATE = '''"""Template training script for a cloud training job (scikit-learn, TF-IDF + Logistic Regression).

NOT TESTED ON MODELARTS. Adapt the argument names and paths to the current ModelArts documentation.
"""
import argparse, json, os
import joblib, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", required=True, help="folder containing train.csv and test.csv")
parser.add_argument("--output_dir", required=True, help="folder where the model and metrics are saved")
args = parser.parse_args()

train = pd.read_csv(os.path.join(args.data_dir, "train.csv"))
test = pd.read_csv(os.path.join(args.data_dir, "test.csv"))

model = Pipeline([("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                  ("clf", LogisticRegression(max_iter=2000))])
model.fit(train["text"].astype(str), train["label"])
pred = model.predict(test["text"].astype(str))

os.makedirs(args.output_dir, exist_ok=True)
joblib.dump(model, os.path.join(args.output_dir, "model.joblib"))
with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
    json.dump({"accuracy": accuracy_score(test["label"], pred),
               "report": classification_report(test["label"], pred, output_dict=True)}, f, indent=2)
print("accuracy:", accuracy_score(test["label"], pred))
'''

ARCHITECTURE_DOT = """
digraph G {
  rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];
  ui    [label="Streamlit app\\n(this project)", fillcolor="#DBEAFE"];
  local [label="LOCAL AI (working)\\nOCR, NLP, Vision, scikit-learn", fillcolor="#D1FAE5"];
  adapt [label="Optional adapters\\ncloud/*.py\\n(disabled by default)", fillcolor="#FEF3C7"];
  obs   [label="Huawei OBS", fillcolor="#F1F5F9"];
  ocr   [label="Huawei OCR", fillcolor="#F1F5F9"];
  ma    [label="ModelArts", fillcolor="#F1F5F9"];
  hl    [label="HiLens (device)", fillcolor="#F1F5F9"];
  ui -> local [label=" always used"];
  ui -> adapt [label=" only if enabled", style=dashed];
  adapt -> obs [style=dashed]; adapt -> ocr [style=dashed]; adapt -> ma [style=dashed]; adapt -> hl [style=dashed];
}
"""


UPLOAD_README = """# ModelArts package (prepared by the AI Cloud Intelligence app)

This package is laid out the way you would put it in an OBS bucket. NOTHING in it has been uploaded or run in the cloud.

    obs_layout/
      data/train/train.csv    labelled training documents (columns: text, label), SYNTHETIC data
      data/test/test.csv      held-out test documents
      code/train.py           training script (scikit-learn TF-IDF + Logistic Regression)

## Steps (check the current ModelArts documentation, because screens and options change)
1. In the Huawei Cloud console create an OBS bucket in the same region you will use for ModelArts.
2. Upload the `obs_layout` folders to the bucket, keeping the structure.
3. Create a ModelArts training job that runs `code/train.py`, with `--data_dir` pointing at the data folder
   and `--output_dir` pointing at an output folder in OBS. Pick the smallest CPU resources.
4. When the job ends, read `metrics.json` from the output folder.
5. To serve the model, import it and create an online service. A running service is billed until you stop it.

## Try the same script locally first (free)
    python code/train.py --data_dir data --output_dir out
(it expects train.csv and test.csv directly inside --data_dir; copy them from data/train and data/test)

## Costs
OBS storage and requests and ModelArts compute are billed. Check the price calculator before you start.
"""


def build_package() -> bytes:
    """A zip with the dataset, a training script and upload instructions, laid out like an OBS bucket."""
    from config.settings import TEST_CSV, TRAIN_CSV
    from modules.document_classifier import ensure_dataset

    ensure_dataset()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(TRAIN_CSV, "obs_layout/data/train/train.csv")
        z.write(TEST_CSV, "obs_layout/data/test/test.csv")
        z.writestr("obs_layout/code/train.py", TRAINING_SCRIPT_TEMPLATE)
        z.writestr("README_UPLOAD.md", UPLOAD_README)
    return buf.getvalue()


class ModelArtsAdapter(Adapter):
    service = "ModelArts"
    sdk_module = "huaweicloudsdkmodelarts"
    sdk_install = "pip install huaweicloudsdkmodelarts huaweicloudsdkcore"
    implemented = False  # this project documents the workflow; it does not start jobs
