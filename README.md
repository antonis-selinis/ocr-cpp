# ocr-cpp

A small C++17 OCR library for reading text from screenshots and app/game interfaces:
buttons, titles, labels and numbers. It finds every line of text in an image and reads
it, or looks for a given text and tells you where it is (e.g. to tap a button by its label).

- **Pure C++ on OpenCV 5**: no Python and no extra inference runtime. OpenCV only runs the
  two neural networks; all the OCR logic around them is in this library.
- **Fast**: a full 1080×2400 phone screenshot takes about 0.3 s on a laptop CPU, and
  less if you only read a region.
- **Small**: the bundled models are 6.3 MB together.

```cpp
#include "ocrcpp/ocr.hpp"

ocrcpp::Ocr ocr("models");
cv::Mat screen = cv::imread("screenshot.png");

for (const auto& line : ocr.read(screen))
    std::cout << line.text << "  " << line.box << "  " << line.confidence << "\n";

if (auto hit = ocr.find(screen, "Quick Raid"))      // case, spaces, punctuation ignored
    tapAt(hit->box.x + hit->box.width / 2, hit->box.y + hit->box.height / 2);
```

## How it works

```
image ──► 1. text detection ──► boxes ──► 2. text recognition ──► "Quick Raid", ...
          (DB network)                    (CTC network, per box)
```

**1. Detection.** The image is resized (sides rounded to multiples of 32) and normalised,
and a [DB (Differentiable Binarization)](https://arxiv.org/abs/1911.08947) network returns a
map with the probability of text for every pixel. The map is thresholded and split into
connected regions. Each region is kept if its mean probability is high enough, then grown
back ("unclipped" by *area × ratio / perimeter*, as in the DB paper) because the network
marks a shrunk core of each word. Boxes are sorted into reading order.

**2. Recognition.** Each box is resized to 48 px high and read by a CTC network, which outputs
a score for every character class at every horizontal step. Greedy CTC decoding takes the
best class per step, merges repeats and drops "blank", giving the text. The mean score of
the kept characters is the line's confidence.

**Finding text.** Matching ignores case, spaces and punctuation, and works on part of a
line. For a part, the box is narrowed to roughly where those characters are, so its centre
is a good tap target. When several lines contain the text, the shortest line wins (a
button label beats a sentence that mentions it).

## Build

Needs CMake 3.16+, a C++17 compiler and **OpenCV 5** (the `core`, `imgproc`, `dnn` and
`imgcodecs` modules). OpenCV 4.x can't load these models.

```
cmake -S . -B build -DOpenCV_DIR=<path to OpenCV>/build
cmake --build build --config Release
```

On Windows with the prebuilt OpenCV: `-DOpenCV_DIR=C:/opencv5/build`, and copy
`opencv_world*.dll` next to `ocr.exe`.

### Command-line tool

```
ocr screenshot.png                      # every line: box, confidence, text
ocr screenshot.png --find "Quick Raid"  # where is it? (exit code 2 if not found)
ocr screenshot.png --roi 0 1800 1080 600
ocr screenshot.png --draw boxes.png     # save the image with the boxes drawn
```

### Use in your project

```cmake
add_subdirectory(ocr-cpp)                 # or FetchContent from this repo
target_link_libraries(your_app PRIVATE ocrcpp::ocrcpp)
# ${OCRCPP_MODELS_DIR} is the models folder, to copy next to your program
```

## API

| | |
|---|---|
| `Ocr(modelDir, Options)` | loads `det.onnx`, `rec.onnx`, `dict.txt`; check `ok()` / `error()` |
| `read(image, roi)` | every text line (box, UTF-8 text, confidence) |
| `find(image, text, roi)` | the line or part of a line matching `text`, or nothing |
| `detect(image)` / `recognize(line)` | the two steps on their own |
| `Options` | detection size, thresholds, unclip ratio, minimum confidence |

## Models

PaddleOCR's PP-OCRv6 tiny detection and recognition models, exported to ONNX, are in
`models/` (Apache 2.0; see `models/README.md`). The recognizer reads Latin letters,
digits, punctuation and Chinese/Japanese characters.

## Limits

- Text is assumed to be roughly horizontal (no rotated or curved text).
- Greedy CTC decoding; no dictionary or language model, so it reads exactly what it sees.

## License

MIT for the code. The models keep their own Apache 2.0 license.

Written with the help of AI (Claude).
