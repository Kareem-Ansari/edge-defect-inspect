// Times the model on this machine's CPU.
// Protocol (same as scripts/eval_onnx.py): 5 warm-up runs, 30 timed runs, 3 repeats;
// report the median of the three medians and the spread between them.
// "inference" is the model alone. "end to end" adds resizing the image and
// decoding the boxes, which is what a camera loop would actually pay per frame.
//
// Usage: bench <model.onnx> [--image file] [--threads 0] [--device "name"] [--csv results.csv]
//              [--runs 30] [--warmup 5] [--repeats 3]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "args.hpp"
#include "detector.hpp"

namespace {
using Clock = std::chrono::steady_clock;

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Result {
    double median_ms, spread_ms;
};

template <typename Fn>
Result time_it(Fn&& fn, int warmup, int runs, int repeats) {
    std::vector<double> medians;
    for (int r = 0; r < repeats; ++r) {
        for (int i = 0; i < warmup; ++i) fn();
        std::vector<double> times;
        for (int i = 0; i < runs; ++i) {
            const auto start = Clock::now();
            fn();
            times.push_back(elapsed_ms(start));
        }
        medians.push_back(median(times));
    }
    const auto [lo, hi] = std::minmax_element(medians.begin(), medians.end());
    return {median(medians), *hi - *lo};
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args(argc, argv);
        const auto pos = args.positional();
        if (pos.size() != 1) {
            std::fprintf(stderr, "Usage: bench <model.onnx> [--image file] [--threads 0] [--device name] "
                                 "[--csv results.csv] [--runs 30] [--warmup 5] [--repeats 3]\n");
            return 2;
        }
        const int threads = static_cast<int>(args.number("threads", 0));
        const int runs = static_cast<int>(args.number("runs", 30));
        const int warmup = static_cast<int>(args.number("warmup", 5));
        const int repeats = static_cast<int>(args.number("repeats", 3));
        if (runs < 1 || repeats < 1 || warmup < 0) {
            std::fprintf(stderr, "runs and repeats must be at least 1\n");
            return 2;
        }

        Detector detector(pos[0], threads);

        cv::Mat image;
        const std::string image_path = args.get("image", "");
        if (image_path.empty()) {
            // No image given: fixed-seed noise at the dataset's 200 x 200 size.
            image = cv::Mat(200, 200, CV_8UC3);
            cv::RNG rng(0);
            rng.fill(image, cv::RNG::UNIFORM, 0, 256);
        } else {
            image = cv::imread(image_path, cv::IMREAD_COLOR);
            if (image.empty()) {
                std::fprintf(stderr, "Could not read image: %s\n", image_path.c_str());
                return 1;
            }
        }

        const std::vector<float> input = detector.preprocess(image);
        size_t sink = 0;  // uses the results so the compiler cannot skip the work
        const Result infer = time_it([&] { sink += detector.infer(input).size(); }, warmup, runs, repeats);
        const Result e2e = time_it([&] { sink += detector.detect(image).size(); }, warmup, runs, repeats);

        std::ifstream file(pos[0], std::ios::binary | std::ios::ate);
        const double size_mb = static_cast<double>(file.tellg()) / 1e6;
        const std::string device = args.get("device", "unknown");
        const std::string threads_label = threads > 0 ? std::to_string(threads) : "default";

        std::printf("model            %s (%.1f MB)\n", pos[0].c_str(), size_mb);
        std::printf("device           %s, threads: %s\n", device.c_str(), threads_label.c_str());
        std::printf("inference        %.2f ms median (spread %.2f ms)\n", infer.median_ms, infer.spread_ms);
        std::printf("end to end       %.2f ms median (spread %.2f ms) = %.1f frames per second\n",
                    e2e.median_ms, e2e.spread_ms, 1000.0 / e2e.median_ms);

        const std::string csv = args.get("csv", "");
        if (!csv.empty()) {
            const bool is_new = !std::ifstream(csv).good();
            std::ofstream out(csv, std::ios::app);
            if (!out) {
                std::fprintf(stderr, "Could not write %s\n", csv.c_str());
                return 1;
            }
            if (is_new) out << "device,model,threads,infer_median_ms,infer_spread_ms,e2e_median_ms,e2e_spread_ms,fps,size_MB\n";
            char line[512];
            std::snprintf(line, sizeof(line), "%s,%s,%s,%.2f,%.2f,%.2f,%.2f,%.1f,%.1f\n", device.c_str(),
                          pos[0].c_str(), threads_label.c_str(), infer.median_ms, infer.spread_ms,
                          e2e.median_ms, e2e.spread_ms, 1000.0 / e2e.median_ms, size_mb);
            out << line;
            std::printf("Added a row to %s\n", csv.c_str());
        }
        return sink > 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
