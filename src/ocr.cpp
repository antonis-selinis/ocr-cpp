#include "ocrcpp/ocr.hpp"

#include <opencv2/core/version.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/geometry.hpp>   // boundingRect, contourArea, arcLength moved here in OpenCV 5
#endif

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cmath>
#include <fstream>

namespace ocrcpp {

namespace {


// Decode one UTF-8 code point starting at s[i]; advances i.
uint32_t nextCodepoint(const std::string& s, size_t& i) {
    unsigned char c = static_cast<unsigned char>(s[i++]);
    if (c < 0x80) return c;
    int extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
    uint32_t cp = c & (0x3F >> extra);
    for (int k = 0; k < extra && i < s.size(); ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i++]) & 0x3F);
    return cp;
}

void appendUtf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) out += char(cp);
    else if (cp < 0x800) { out += char(0xC0 | (cp >> 6)); out += char(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { out += char(0xE0 | (cp >> 12)); out += char(0x80 | ((cp >> 6) & 0x3F)); out += char(0x80 | (cp & 0x3F)); }
    else { out += char(0xF0 | (cp >> 18)); out += char(0x80 | ((cp >> 12) & 0x3F)); out += char(0x80 | ((cp >> 6) & 0x3F)); out += char(0x80 | (cp & 0x3F)); }
}

// Accented Latin letters -> their base letter (the recognizer sometimes adds an accent,
// "Airship" -> "Áirship"). 0 = drop (not a letter or digit).
char foldLatin(uint32_t cp) {
    static const char* latin1 = "aaaaaaaceeeeiiiidnooooo0ouuuuyts"   // U+00C0..U+00DF
                                "aaaaaaaceeeeiiiidnooooo0ouuuuyty";  // U+00E0..U+00FF
    static const char* extA =                                        // U+0100..U+017F
        "aaaaaaccccccccddddeeeeeeeeeegggggggghhhhiiiiiiiiiiiijjjjkkk"
        "llllllllllnnnnnnnnnoooooooorrrrrrssssssssttttttuuuuuuuuuuuuwwyyyzzzzzzs";
    if (cp >= 0xC0 && cp <= 0xFF) { char c = latin1[cp - 0xC0]; return c == '0' ? 0 : c; }
    if (cp >= 0x100 && cp <= 0x17F) return extA[cp - 0x100];
    return 0;
}

// One normalised piece per code point (empty if dropped), so a match can be mapped back
// to code-point positions in the original text.
std::vector<std::string> normalizedPieces(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        uint32_t cp = nextCodepoint(s, i);
        std::string piece;
        if (cp < 0x80) {
            if (std::isalnum(static_cast<int>(cp))) piece = char(std::tolower(static_cast<int>(cp)));
        } else if (char f = foldLatin(cp)) {
            piece = f;
        } else if (cp >= 0x370) {                    // other scripts (Greek, CJK, ...): keep
            appendUtf8(piece, cp);
        }
        out.push_back(piece);
    }
    return out;
}

cv::Mat toBgr(const cv::Mat& img) {
    if (img.channels() == 3) return img;
    cv::Mat out;
    if (img.channels() == 4) cv::cvtColor(img, out, cv::COLOR_BGRA2BGR);
    else cv::cvtColor(img, out, cv::COLOR_GRAY2BGR);
    return out;
}

}  // namespace

struct Ocr::Impl {
    Options opt;
    cv::dnn::Net det, rec;
    std::vector<std::string> dict;   // index 0 = CTC blank, last = space
    std::string error;
    bool ok = false;
};

Ocr::Ocr(const std::string& modelDir, Options opt) : impl_(std::make_unique<Impl>()) {
    impl_->opt = opt;
    const std::string dir = modelDir.empty() || modelDir.back() == '/' || modelDir.back() == '\\'
                                ? modelDir : modelDir + "/";
    try {
        impl_->det = cv::dnn::readNetFromONNX(dir + "det.onnx");
        impl_->rec = cv::dnn::readNetFromONNX(dir + "rec.onnx");
    } catch (const cv::Exception& e) {
        impl_->error = std::string("cannot load the models from ") + dir + ": " + e.what();
        return;
    }
    if (impl_->det.empty() || impl_->rec.empty()) {
        impl_->error = "cannot load " + dir + "det.onnx / rec.onnx";
        return;
    }
    std::ifstream in(dir + "dict.txt", std::ios::binary);
    if (!in) {
        impl_->error = "cannot read " + dir + "dict.txt";
        return;
    }
    impl_->dict.push_back("");   // blank
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        impl_->dict.push_back(line);
    }
    while (impl_->dict.size() > 1 && impl_->dict.back().empty()) impl_->dict.pop_back();
    impl_->dict.push_back(" ");  // the models' extra "space" class
    impl_->ok = true;
}

Ocr::~Ocr() = default;

bool Ocr::ok() const { return impl_->ok; }
const std::string& Ocr::error() const { return impl_->error; }

std::vector<cv::Rect> Ocr::detect(const cv::Mat& image) {
    std::vector<cv::Rect> boxes;
    if (!impl_->ok || image.empty()) return boxes;
    const Options& o = impl_->opt;
    cv::Mat bgr = toBgr(image);

    // 1. Resize (sides must be multiples of 32) and normalise like the model was trained:
    //    (pixel/255 - mean) / std per channel, image kept in BGR order.
    const double r = std::min(1.0, double(o.detMaxSide) / std::max(bgr.cols, bgr.rows));
    const int nw = std::max(32, int(std::lround(bgr.cols * r / 32.0)) * 32);
    const int nh = std::max(32, int(std::lround(bgr.rows * r / 32.0)) * 32);
    cv::Mat x;
    cv::resize(bgr, x, cv::Size(nw, nh));
    x.convertTo(x, CV_32FC3, 1.0 / 255.0);
    cv::subtract(x, cv::Scalar(0.485, 0.456, 0.406), x);
    cv::divide(x, cv::Scalar(0.229, 0.224, 0.225), x);
    impl_->det.setInput(cv::dnn::blobFromImage(x));
    cv::Mat out = impl_->det.forward();                       // 1 x 1 x nh x nw
    cv::Mat prob(out.size[2], out.size[3], CV_32F, out.ptr<float>());

    // 2. Binarise, split into regions, keep the confident ones.
    cv::Mat mask = prob > o.binThreshold;
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
    const double sx = double(bgr.cols) / nw, sy = double(bgr.rows) / nh;
    for (const auto& c : contours) {
        cv::Rect b = cv::boundingRect(c);
        if (std::min(b.width, b.height) < o.minBoxSide) continue;
        cv::Mat regionMask = cv::Mat::zeros(b.size(), CV_8U);
        std::vector<std::vector<cv::Point>> shifted{c};
        for (auto& p : shifted[0]) p -= b.tl();
        cv::drawContours(regionMask, shifted, 0, cv::Scalar(255), cv::FILLED);
        if (cv::mean(prob(b), regionMask)[0] < o.boxThreshold) continue;

        // 3. The network marks a slightly shrunk core of each word; grow it back
        //    ("unclip") by area * ratio / perimeter, as in the DB paper.
        const double d = cv::contourArea(c) * o.unclipRatio / std::max(1.0, cv::arcLength(c, true));
        int x0 = std::max(0, int((b.x - d) * sx));
        int y0 = std::max(0, int((b.y - d) * sy));
        int x1 = std::min(bgr.cols, int(std::ceil((b.x + b.width + d) * sx)));
        int y1 = std::min(bgr.rows, int(std::ceil((b.y + b.height + d) * sy)));
        if (x1 > x0 && y1 > y0) boxes.emplace_back(x0, y0, x1 - x0, y1 - y0);
    }
    // Reading order: rows (boxes whose centres are within half a line), then left to right.
    std::sort(boxes.begin(), boxes.end(), [](const cv::Rect& a, const cv::Rect& b) {
        int ca = a.y + a.height / 2, cb = b.y + b.height / 2;
        if (std::abs(ca - cb) > std::min(a.height, b.height) / 2) return ca < cb;
        return a.x < b.x;
    });
    return boxes;
}

TextLine Ocr::recognize(const cv::Mat& lineImage) {
    TextLine t;
    if (!impl_->ok || lineImage.empty()) return t;
    const Options& o = impl_->opt;
    cv::Mat bgr = toBgr(lineImage);
    int w = int(std::lround(double(o.recHeight) * bgr.cols / std::max(1, bgr.rows)));
    w = std::clamp(w, 16, o.recMaxWidth);
    w = (w + 7) / 8 * 8;
    // (pixel - 127.5) / 127.5, BGR order.
    cv::Mat blob = cv::dnn::blobFromImage(bgr, 1.0 / 127.5, cv::Size(w, o.recHeight),
                                          cv::Scalar(127.5, 127.5, 127.5), false, false);
    impl_->rec.setInput(blob);
    cv::Mat out = impl_->rec.forward();                       // 1 x T x classes
    const int steps = out.size[1], classes = out.size[2];
    const float* p = out.ptr<float>();

    // Greedy CTC: best class per column, merge repeats, drop blanks.
    int prev = -1;
    double sum = 0;
    int n = 0;
    for (int s = 0; s < steps; ++s, p += classes) {
        const int best = int(std::max_element(p, p + classes) - p);
        if (best != prev && best != 0 && best < int(impl_->dict.size())) {
            t.text += impl_->dict[best];
            sum += p[best];
            ++n;
        }
        prev = best;
    }
    t.confidence = n ? float(sum / n) : 0.f;
    t.box = cv::Rect(0, 0, lineImage.cols, lineImage.rows);
    return t;
}

std::vector<TextLine> Ocr::read(const cv::Mat& image, cv::Rect roi) {
    std::vector<TextLine> lines;
    if (!impl_->ok || image.empty()) return lines;
    const cv::Rect full(0, 0, image.cols, image.rows);
    roi = roi.area() > 0 ? (roi & full) : full;
    if (roi.area() == 0) return lines;
    cv::Mat part = image(roi);
    for (const cv::Rect& b : detect(part)) {
        TextLine t = recognize(part(b));
        // Trim spaces the recogniser sometimes adds at the ends.
        while (!t.text.empty() && t.text.back() == ' ') t.text.pop_back();
        while (!t.text.empty() && t.text.front() == ' ') t.text.erase(t.text.begin());
        if (t.text.empty() || t.confidence < impl_->opt.minConfidence) continue;
        t.box = b + roi.tl();
        lines.push_back(std::move(t));
    }
    return lines;
}

std::string Ocr::normalize(const std::string& s) {
    std::string out;
    for (const auto& p : normalizedPieces(s)) out += p;
    return out;
}

std::optional<TextLine> Ocr::find(const std::vector<TextLine>& lines, const std::string& text) {
    const std::string want = normalize(text);
    if (want.empty()) return std::nullopt;

    // Candidates: every line, plus two lines stacked right under each other (a label
    // written on two lines, like "Quick" / "Raid" on one button).
    std::vector<TextLine> cands = lines;
    for (size_t a = 0; a < lines.size(); ++a)
        for (size_t b = 0; b < lines.size(); ++b) {
            const cv::Rect& A = lines[a].box;
            const cv::Rect& B = lines[b].box;
            const int gap = B.y - (A.y + A.height);
            const int ca = A.x + A.width / 2, cb = B.x + B.width / 2;
            if (a == b || gap < -A.height / 3 || gap > A.height * 0.6 ||
                std::abs(ca - cb) > std::max(A.width, B.width) / 2)
                continue;
            TextLine m;
            m.text = lines[a].text + " " + lines[b].text;
            m.box = A | B;
            m.confidence = std::min(lines[a].confidence, lines[b].confidence);
            cands.push_back(m);
        }

    std::optional<TextLine> best;
    size_t bestLen = 0;   // normalised length of the line the best hit came from
    for (size_t ci = 0; ci < cands.size(); ++ci) {
        const TextLine& l = cands[ci];
        const bool stacked = ci >= lines.size();   // a pair of stacked lines
        const auto pieces = normalizedPieces(l.text);
        std::string norm;
        std::vector<size_t> owner;   // normalised byte -> code point index
        for (size_t k = 0; k < pieces.size(); ++k)
            for (char c : pieces[k]) { norm += c; owner.push_back(k); }
        const size_t at = norm.find(want);
        if (at == std::string::npos) continue;

        TextLine hit = l;
        hit.text = text;
        // Box of just the matched part (stacked lines: the whole stack). Characters are
        // assumed to be about equally wide.
        const size_t total = std::max<size_t>(1, pieces.size());
        const size_t first = owner[at], last = owner[at + want.size() - 1] + 1;
        if (!stacked && (first > 0 || last < total)) {
            int x0 = l.box.x + int(double(l.box.width) * first / total);
            int x1 = l.box.x + int(std::ceil(double(l.box.width) * last / total));
            hit.box = cv::Rect(x0, l.box.y, std::max(1, x1 - x0), l.box.height);
        }
        // Prefer the shortest text that contains it: a button label "Claim" beats
        // a sentence that happens to contain the same word.
        if (!best || norm.size() < bestLen) {
            best = hit;
            bestLen = norm.size();
        }
        if (norm.size() == want.size()) break;                // exact: can't do better
    }
    return best;
}

std::optional<TextLine> Ocr::find(const cv::Mat& image, const std::string& text, cv::Rect roi) {
    return find(read(image, roi), text);
}

}  // namespace ocrcpp
