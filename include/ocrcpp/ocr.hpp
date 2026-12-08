#pragma once
// ocr-cpp: small C++ OCR for screenshots and app/game UIs.
//
// Pipeline (all pre/post-processing is in this library; OpenCV is only used to
// run the two ONNX networks):
//   1. Text detection  - a DB (Differentiable Binarization) network outputs a
//                        per-pixel "text" probability map; it is thresholded,
//                        split into connected regions, scored and expanded
//                        into one box per text line.
//   2. Text recognition - each box is resized to 48 px high and read by a CRNN/SVTR
//                        network; its per-column class scores are turned into a
//                        string with greedy CTC decoding.
// Models: PaddleOCR PP-OCRv6 tiny (Apache-2.0), exported to ONNX; see models/.

#include <opencv2/core.hpp>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ocrcpp {

struct TextLine {
    cv::Rect box;            // in the coordinates of the image you passed in
    std::string text;        // UTF-8
    float confidence = 0.f;  // mean score of the decoded characters, 0..1
};

struct Options {
    int detMaxSide = 960;        // the image is shrunk so its longer side is at most this
    float binThreshold = 0.2f;   // probability above which a pixel counts as text
    float boxThreshold = 0.4f;   // mean probability a region needs to be kept
    float unclipRatio = 1.6f;    // how much a region is grown to cover whole letters
    int minBoxSide = 3;          // smaller regions (in detection pixels) are noise
    float minConfidence = 0.5f;  // lines read with less confidence are dropped
    int recHeight = 48;          // the recognizer's input height
    int recMaxWidth = 1280;      // very long lines are squeezed to this width
};

class Ocr {
public:
    // modelDir must hold det.onnx, rec.onnx and dict.txt (one character per line).
    explicit Ocr(const std::string& modelDir, Options opt = {});
    ~Ocr();
    Ocr(const Ocr&) = delete;
    Ocr& operator=(const Ocr&) = delete;

    bool ok() const;                  // models loaded
    const std::string& error() const; // why not, if !ok()

    // Find and read every text line (inside roi if given), top to bottom, left to right.
    std::vector<TextLine> read(const cv::Mat& image, cv::Rect roi = {});

    // Only the boxes (step 1), and only the reading of one cropped line (step 2).
    std::vector<cv::Rect> detect(const cv::Mat& image);
    TextLine recognize(const cv::Mat& lineImage);

    // Look for `text` on the image. Matching ignores case, spaces and punctuation, and
    // can match part of a line ("Quick Raid" inside "Quick Raid x3"); the returned box
    // then covers roughly just that part, so its centre is a good place to tap.
    std::optional<TextLine> find(const cv::Mat& image, const std::string& text, cv::Rect roi = {});
    // Same, using lines you already read.
    static std::optional<TextLine> find(const std::vector<TextLine>& lines, const std::string& text);

    // Lower-case ASCII letters and digits only: "Free chances: 0" -> "freechances0".
    static std::string normalize(const std::string& s);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ocrcpp
