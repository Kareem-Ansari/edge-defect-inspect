// Non-maximum suppression, written by hand so the program does not depend on
// OpenCV's dnn module.
#pragma once
#include <vector>

struct Detection {
    float x1, y1, x2, y2;  // corners, in pixels of the original image
    float score;           // highest class score for this box
    int cls;               // index of that class
};

// Intersection over union of two boxes. 0 when they do not overlap.
float iou(const Detection& a, const Detection& b);

// Keeps the highest-scoring box, drops every remaining box that overlaps it by
// more than iou_threshold, and repeats. Classes are not separated, which
// matches the Python demo in space/app.py. Result is sorted by score, highest first.
std::vector<Detection> nms(std::vector<Detection> dets, float iou_threshold);
