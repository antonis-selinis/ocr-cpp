// ocr - command-line demo of the ocr-cpp library.
//
//   ocr IMAGE                       print every text line with its box and confidence
//   ocr IMAGE --find "TEXT"         print where TEXT is (exit code 0 found, 2 not found)
//   ocr IMAGE --roi X Y W H         only look inside that rectangle
//   ocr IMAGE --draw OUT.png        also save the image with the boxes drawn on it
//   ocr IMAGE --models DIR          models folder (default: models next to the program,
//                                   then ./models)

#include "ocrcpp/ocr.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

namespace {
bool exists(const std::string& f) { return std::ifstream(f).good(); }

std::string defaultModels(const char* argv0) {
    std::string exe(argv0);
    size_t slash = exe.find_last_of("/\\");
    std::string dir = slash == std::string::npos ? "" : exe.substr(0, slash + 1);
    for (const std::string& d : {dir + "models", dir + "../models", dir + "../../models", std::string("models")})
        if (exists(d + "/det.onnx")) return d;
    return "models";
}

int usage() {
    std::cerr << "usage: ocr IMAGE [--find TEXT] [--roi X Y W H] [--draw OUT.png] [--models DIR]\n";
    return 1;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return usage();
    std::string image = argv[1], find, draw, models = defaultModels(argv[0]);
    cv::Rect roi;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--find" && i + 1 < argc) find = argv[++i];
        else if (a == "--draw" && i + 1 < argc) draw = argv[++i];
        else if (a == "--models" && i + 1 < argc) models = argv[++i];
        else if (a == "--roi" && i + 4 < argc) {
            roi = cv::Rect(std::atoi(argv[i + 1]), std::atoi(argv[i + 2]), std::atoi(argv[i + 3]), std::atoi(argv[i + 4]));
            i += 4;
        } else return usage();
    }

    cv::Mat img = cv::imread(image, cv::IMREAD_COLOR);
    if (img.empty()) { std::cerr << "cannot read " << image << "\n"; return 1; }
    ocrcpp::Ocr ocr(models);
    if (!ocr.ok()) { std::cerr << ocr.error() << "\n"; return 1; }

    auto t0 = std::chrono::steady_clock::now();
    auto lines = ocr.read(img, roi);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (!draw.empty()) {
        cv::Mat out = img.clone();
        for (const auto& l : lines) cv::rectangle(out, l.box, cv::Scalar(0, 0, 255), 2);
        cv::imwrite(draw, out);
    }

    if (!find.empty()) {
        auto hit = ocrcpp::Ocr::find(lines, find);
        if (!hit) { std::printf("\"%s\": not found (%.0f ms)\n", find.c_str(), ms); return 2; }
        std::printf("\"%s\": found at %d,%d  box %d %d %d %d  confidence %.2f (%.0f ms)\n", find.c_str(),
                    hit->box.x + hit->box.width / 2, hit->box.y + hit->box.height / 2,
                    hit->box.x, hit->box.y, hit->box.width, hit->box.height, hit->confidence, ms);
        return 0;
    }
    for (const auto& l : lines)
        std::printf("%5d %5d %5d %5d  %.2f  %s\n", l.box.x, l.box.y, l.box.width, l.box.height,
                    l.confidence, l.text.c_str());
    std::printf("%zu lines in %.0f ms\n", lines.size(), ms);
    return 0;
}
