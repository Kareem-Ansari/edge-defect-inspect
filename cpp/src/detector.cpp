#include "detector.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace {
double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}
}  // namespace

std::vector<Detection> decode(const float* out, int channels, int boxes, float conf_threshold,
                              float scale_x, float scale_y, float image_w, float image_h) {
    std::vector<Detection> dets;
    const int num_classes = channels - 4;
    for (int i = 0; i < boxes; ++i) {
        // Best class for box i. Value for (row c, box i) sits at out[c * boxes + i].
        int best = 0;
        float best_score = out[4 * boxes + i];
        for (int c = 1; c < num_classes; ++c) {
            const float s = out[(4 + c) * boxes + i];
            if (s > best_score) {
                best_score = s;
                best = c;
            }
        }
        if (best_score <= conf_threshold) continue;

        const float cx = out[0 * boxes + i], cy = out[1 * boxes + i];
        const float w = out[2 * boxes + i], h = out[3 * boxes + i];
        Detection d;
        d.x1 = std::clamp((cx - w / 2) * scale_x, 0.0f, image_w);
        d.y1 = std::clamp((cy - h / 2) * scale_y, 0.0f, image_h);
        d.x2 = std::clamp((cx + w / 2) * scale_x, 0.0f, image_w);
        d.y2 = std::clamp((cy + h / 2) * scale_y, 0.0f, image_h);
        d.score = best_score;
        d.cls = best;
        dets.push_back(d);
    }
    return dets;
}

Detector::Detector(const std::string& model_path, int threads)
    : env_(ORT_LOGGING_LEVEL_WARNING, "defect_cpp") {
    Ort::SessionOptions options;
    if (threads > 0) options.SetIntraOpNumThreads(threads);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = Ort::Session(env_, model_path.c_str(), options);

    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_.GetInputNameAllocated(0, allocator).get();
    output_name_ = session_.GetOutputNameAllocated(0, allocator).get();

    const auto in_shape = session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const auto out_shape = session_.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (in_shape.size() != 4 || in_shape[1] != 3 || in_shape[2] <= 0 || in_shape[3] <= 0)
        throw std::runtime_error("Expected a fixed input of shape [1, 3, height, width]");
    if (out_shape.size() != 3 || out_shape[1] <= 4 || out_shape[2] <= 0)
        throw std::runtime_error("Expected an output of shape [1, 4 + classes, boxes]");
    in_h_ = static_cast<int>(in_shape[2]);
    in_w_ = static_cast<int>(in_shape[3]);
    channels_ = static_cast<int>(out_shape[1]);
    boxes_ = static_cast<int>(out_shape[2]);
}

std::vector<float> Detector::preprocess(const cv::Mat& bgr) const {
    // Same steps as the Python demo: stretch to the model size, RGB, scale to 0..1.
    // The stretch does not keep the aspect ratio. NEU-DET images are square, so
    // nothing is distorted here; a model for other shapes would need letterboxing.
    cv::Mat resized, rgb;
    cv::resize(bgr, resized, cv::Size(in_w_, in_h_));
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    // OpenCV stores pixels as height x width x channel. The model wants
    // channel x height x width, so each colour goes to its own plane.
    const int plane = in_w_ * in_h_;
    std::vector<float> input(3 * plane);
    for (int y = 0; y < in_h_; ++y) {
        const unsigned char* row = rgb.ptr<unsigned char>(y);
        for (int x = 0; x < in_w_; ++x) {
            for (int c = 0; c < 3; ++c) input[c * plane + y * in_w_ + x] = row[3 * x + c] / 255.0f;
        }
    }
    return input;
}

std::vector<float> Detector::infer(const std::vector<float>& input) {
    const std::array<int64_t, 4> shape{1, 3, in_h_, in_w_};
    const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    // The tensor only points at our vector; nothing is copied going in.
    Ort::Value tensor = Ort::Value::CreateTensor<float>(
        memory, const_cast<float*>(input.data()), input.size(), shape.data(), shape.size());
    const char* in_names[] = {input_name_.c_str()};
    const char* out_names[] = {output_name_.c_str()};
    auto outputs = session_.Run(Ort::RunOptions{nullptr}, in_names, &tensor, 1, out_names, 1);
    const float* data = outputs[0].GetTensorData<float>();
    return std::vector<float>(data, data + static_cast<size_t>(channels_) * boxes_);
}

std::vector<Detection> Detector::postprocess(const std::vector<float>& out, int image_w, int image_h,
                                             float conf, float iou_thr) const {
    const float sx = static_cast<float>(image_w) / in_w_;
    const float sy = static_cast<float>(image_h) / in_h_;
    auto candidates = decode(out.data(), channels_, boxes_, conf, sx, sy,
                             static_cast<float>(image_w), static_cast<float>(image_h));
    return nms(std::move(candidates), iou_thr);
}

std::vector<Detection> Detector::detect(const cv::Mat& bgr, float conf, float iou_thr, Timing* timing) {
    auto t = std::chrono::steady_clock::now();
    const std::vector<float> input = preprocess(bgr);
    const double pre = ms_since(t);

    t = std::chrono::steady_clock::now();
    const std::vector<float> out = infer(input);
    const double inf = ms_since(t);

    t = std::chrono::steady_clock::now();
    auto dets = postprocess(out, bgr.cols, bgr.rows, conf, iou_thr);
    const double post = ms_since(t);

    if (timing) *timing = Timing{pre, inf, post};
    return dets;
}

std::string class_name(int cls, int num_classes) {
    static const std::array<const char*, 6> neu_det{"crazing", "inclusion", "patches",
                                                    "pitted_surface", "rolled_in_scale", "scratches"};
    if (num_classes == 6 && cls >= 0 && cls < 6) return neu_det[cls];
    return "class_" + std::to_string(cls);
}
