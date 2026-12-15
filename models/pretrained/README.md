# Pretrained model files

Place these four files here (names must match exactly):

| File | Used for | Size | MD5 (tested file) |
|---|---|---|---|
| `craft_mlt_25k.pth` | OCR text detection (CRAFT, used by EasyOCR) | ~83 MB | 2f8227d2def4037cdb3b34389dcf9ec1 (EasyOCR's official checksum) |
| `english_g2.pth` | OCR text recognition (EasyOCR English) | ~15 MB | 5864788e1821be9e454ec108d61b887d (EasyOCR's official checksum) |
| `yolo26n-cls.pt` | Image classification (ImageNet, 1,000 classes) | ~5.8 MB | 72af31942e586ed178ce744c8f7e328c |
| `yolo26n.pt` | Object detection (COCO, 80 classes) | ~5.5 MB | cf3cca69f04cf639bafdeb2644bd0843 |

If a file is missing the app tries to download the official file with the same name
(EasyOCR for the two OCR files, Ultralytics for the two YOLO files). Check with: `md5sum models/pretrained/*`

Licences: Ultralytics YOLO = AGPL-3.0. CRAFT and EasyOCR have their own open-source licences; check the upstream projects.
