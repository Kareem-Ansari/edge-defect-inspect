// Detects defects in one image and prints one line per detection:
//   class_index class_name score x1 y1 x2 y2
// Usage: detect <model.onnx> <image> [--conf 0.25] [--iou 0.45] [--threads 0] [--out annotated.jpg]
#include <cstdio>
#include <exception>
#include <string>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "args.hpp"
#include "detector.hpp"

int main(int argc, char** argv) {
    try {
        const Args args(argc, argv);
        const auto pos = args.positional();
        if (pos.size() != 2) {
            std::fprintf(stderr, "Usage: detect <model.onnx> <image> [--conf 0.25] [--iou 0.45] "
                                 "[--threads 0] [--out annotated.jpg]\n");
            return 2;
        }
        const float conf = static_cast<float>(args.number("conf", 0.25));
        const float iou_thr = static_cast<float>(args.number("iou", 0.45));

        cv::Mat image = cv::imread(pos[1], cv::IMREAD_COLOR);
        if (image.empty()) {
            std::fprintf(stderr, "Could not read image: %s\n", pos[1].c_str());
            return 1;
        }

        Detector detector(pos[0], static_cast<int>(args.number("threads", 0)));
        Timing timing;
        const auto dets = detector.detect(image, conf, iou_thr, &timing);

        for (const Detection& d : dets) {
            std::printf("%d %s %.6f %.3f %.3f %.3f %.3f\n", d.cls,
                        class_name(d.cls, detector.num_classes()).c_str(), d.score, d.x1, d.y1, d.x2, d.y2);
        }
        std::fprintf(stderr, "%zu detection(s). preprocess %.2f ms, inference %.2f ms, postprocess %.2f ms\n",
                     dets.size(), timing.pre_ms, timing.infer_ms, timing.post_ms);

        const std::string out_path = args.get("out", "");
        if (!out_path.empty()) {
            for (const Detection& d : dets) {
                const cv::Point p1(static_cast<int>(d.x1), static_cast<int>(d.y1));
                const cv::Point p2(static_cast<int>(d.x2), static_cast<int>(d.y2));
                char label[64];
                std::snprintf(label, sizeof(label), "%s %.2f",
                              class_name(d.cls, detector.num_classes()).c_str(), d.score);
                cv::rectangle(image, p1, p2, cv::Scalar(0, 0, 255), 2);
                cv::putText(image, label, cv::Point(p1.x, std::max(p1.y - 4, 10)),
                            cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 0, 255), 1);
            }
            if (!cv::imwrite(out_path, image)) {
                std::fprintf(stderr, "Could not write %s\n", out_path.c_str());
                return 1;
            }
            std::fprintf(stderr, "Wrote %s\n", out_path.c_str());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
