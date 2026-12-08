# Models

| File | What it is |
|---|---|
| `det.onnx` | PP-OCRv6 tiny text detection (DB), 1.8 MB |
| `rec.onnx` | PP-OCRv6 tiny text recognition (CTC), 4.5 MB |
| `dict.txt` | The recognizer's characters, one per line (6,904: Latin, digits, punctuation, CJK) |

These are [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)'s PP-OCRv6 tiny models,
exported to ONNX. They are © PaddlePaddle Authors, licensed under the Apache License 2.0
(see `LICENSE-PaddleOCR.txt`), and included here unchanged.

SHA-256:

```
193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8  det.onnx
9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6  rec.onnx
2af150bab777d86fa1ce821f6a37eabea90f1bb99ab9c41f031262e892a747bc  dict.txt
```

Other PP-OCR detection/recognition models exported to ONNX should work too, as long as
the recognizer comes with its own `dict.txt`. They need OpenCV 5's DNN engine: OpenCV
4.x cannot load the v5/v6 models.
