# Data flow

```mermaid
flowchart LR
  A[Upload PDF/JPG/PNG] --> B{validate type, size, signature}
  B -- invalid --> X[friendly error]
  B -- ok --> C{PDF page has embedded text?}
  C -- yes --> E[use embedded text]
  C -- no --> D[render page, OCR]
  D --> E
  E --> F[extract fields: invoice no, name, date, total, email, phone]
  E --> G[document classifier: Invoice / Resume / Receipt / Form]
  E --> H[Text Intelligence: category, sentiment, keywords, summary, language]
  F --> I[download TXT / CSV]
  G --> J[dashboard counters]
```
Uploads stay in memory. Only numeric counters are stored (`results/metrics.json`); extracted text and names live
in the visitor's own session.
