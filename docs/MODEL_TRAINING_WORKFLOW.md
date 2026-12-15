# Model training workflow

## Image classifier: transfer learning (main path)
```mermaid
flowchart LR
  P[yolo26n-cls.pt<br/>pretrained on ImageNet] --> F[fine-tune on page images]
  D[(synthetic page images<br/>train / val / test)] --> F
  F --> B[best.pt]
  B --> E[evaluate on test images<br/>accuracy, precision, recall, F1, confusion matrix]
  B --> S[save as active model]
  F --> A[AutoML page: compare epochs and image sizes]
  S --> X[Edge page: export to ONNX and benchmark]
```

## Text classifier: classic machine learning
```mermaid
flowchart LR
  D[(train.csv / test.csv<br/>synthetic)] --> P[pre-process text] --> T[TF-IDF features]
  T --> M[train: LR / RF / SVM / NB] --> E[evaluate on test set] --> S[save joblib + metadata JSON]
  M --> A[AutoML page: compare algorithms + cross-validation]
```

## Cloud equivalent (documented and packaged, not executed)
OBS dataset -> ModelArts training job (the package from the Cloud Integration page) -> evaluation -> inference endpoint.
