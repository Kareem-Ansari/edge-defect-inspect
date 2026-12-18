// Runs a YOLO11 detection model exported to ONNX, on the CPU, with ONNX Runtime.
#pragma once
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include "nms.hpp"

// Turns the model's raw output into boxes in original-image pixels.
// The output is laid out as [4 + classes][boxes]: rows 0 to 3 are centre x,
// centre y, width and height in model-input pixels, and each later row is one
// class's score for every box. No model is needed to call this, so it is unit tested.
std::vector<Detection> decode(const float* out, int channels, int boxes, float conf_threshold,
                              float scale_x, float scale_y, float image_w, float image_h);

struct Timing {
    double pre_ms = 0, infer_ms = 0, post_ms = 0;
    double total_ms() const { return pre_ms + infer_ms + post_ms; }
};

class Detector {
public:
    // threads = 0 lets ONNX Runtime choose (all cores).
    explicit Detector(const std::string& model_path, int threads = 0);

    // Full pipeline on one BGR image as loaded by cv::imread.
    std::vector<Detection> detect(const cv::Mat& bgr, float conf = 0.25f, float iou_thr = 0.45f,
                                  Timing* timing = nullptr);

    // The three stages, public so the benchmark can time inference alone.
    std::vector<float> preprocess(const cv::Mat& bgr) const;
    std::vector<float> infer(const std::vector<float>& input);
    std::vector<Detection> postprocess(const std::vector<float>& out, int image_w, int image_h,
                                       float conf, float iou_thr) const;

    int input_width() const { return in_w_; }
    int input_height() const { return in_h_; }
    int num_classes() const { return channels_ - 4; }

private:
    Ort::Env env_;
    Ort::Session session_{nullptr};
    std::string input_name_, output_name_;
    int in_w_ = 0, in_h_ = 0;
    int channels_ = 0, boxes_ = 0;
};

// Name for a class index: the six NEU-DET defect types, or "class_N" for other models.
std::string class_name(int cls, int num_classes);
