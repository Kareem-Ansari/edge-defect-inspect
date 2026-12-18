// Unit tests for the parts that need no model: IoU, NMS and output decoding.
// No test framework: each CHECK prints a line on failure and the program
// returns 1 if any failed, which is all CTest needs.
#include <cmath>
#include <cstdio>
#include <vector>

#include "detector.hpp"
#include "nms.hpp"

static int failures = 0;
#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAILED line %d: %s\n", __LINE__, #cond);            \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

static bool close_to(float a, float b, float tol = 1e-5f) { return std::fabs(a - b) <= tol; }

static Detection box(float x1, float y1, float x2, float y2, float score, int cls = 0) {
    return Detection{x1, y1, x2, y2, score, cls};
}

static void test_iou() {
    CHECK(close_to(iou(box(0, 0, 10, 10, 1), box(0, 0, 10, 10, 1)), 1.0f));   // same box
    CHECK(close_to(iou(box(0, 0, 10, 10, 1), box(20, 20, 30, 30, 1)), 0.0f)); // far apart
    CHECK(close_to(iou(box(0, 0, 10, 10, 1), box(10, 0, 20, 10, 1)), 0.0f));  // only touching
    // Half overlap: intersection 50, union 150.
    CHECK(close_to(iou(box(0, 0, 10, 10, 1), box(5, 0, 15, 10, 1)), 50.0f / 150.0f));
    // One inside the other: 25 / 100.
    CHECK(close_to(iou(box(0, 0, 10, 10, 1), box(0, 0, 5, 5, 1)), 0.25f));
    // A box with no area must not divide by zero.
    CHECK(close_to(iou(box(3, 3, 3, 3, 1), box(3, 3, 3, 3, 1)), 0.0f));
}

static void test_nms() {
    CHECK(nms({}, 0.45f).empty());

    // Two heavy overlaps and one separate box: keep the best of the pair plus the separate one.
    auto kept = nms({box(0, 0, 10, 10, 0.6f), box(1, 0, 11, 10, 0.9f), box(50, 50, 60, 60, 0.7f)}, 0.45f);
    CHECK(kept.size() == 2);
    CHECK(close_to(kept[0].score, 0.9f));  // sorted, highest first
    CHECK(close_to(kept[1].score, 0.7f));

    // IoU of this pair is 1/3. Below a 0.45 threshold both stay; above a 0.3 threshold one goes.
    std::vector<Detection> pair{box(0, 0, 10, 10, 0.9f), box(5, 0, 15, 10, 0.8f)};
    CHECK(nms(pair, 0.45f).size() == 2);
    CHECK(nms(pair, 0.30f).size() == 1);

    // A chain A-B-C where A overlaps B and B overlaps C, but A does not overlap C.
    // B is removed by A, so C survives. This is the standard greedy behaviour.
    kept = nms({box(0, 0, 10, 10, 0.9f), box(4, 0, 14, 10, 0.8f), box(8, 0, 18, 10, 0.7f)}, 0.4f);
    CHECK(kept.size() == 2);
    CHECK(close_to(kept[1].x1, 8.0f));

    // Classes are not separated: a different class in the same place is still removed.
    kept = nms({box(0, 0, 10, 10, 0.9f, 0), box(0, 0, 10, 10, 0.8f, 3)}, 0.45f);
    CHECK(kept.size() == 1);
    CHECK(kept[0].cls == 0);
}

static void test_decode() {
    // A made-up output with 3 boxes and 2 classes, so 6 rows of 3 values.
    const int channels = 6, boxes = 3;
    const std::vector<float> out = {
        160, 100, 300,    // centre x
        160, 50,  300,    // centre y
        40,  20,  100,    // width
        80,  10,  100,    // height
        0.9f, 0.1f, 0.2f, // class 0 scores
        0.3f, 0.2f, 0.8f, // class 1 scores
    };
    // Model input 320 x 320, original image 640 x 160: x doubles, y halves.
    auto dets = decode(out.data(), channels, boxes, 0.25f, 2.0f, 0.5f, 640.0f, 160.0f);
    CHECK(dets.size() == 2);  // the middle box scores 0.2 at best and is dropped

    CHECK(dets[0].cls == 0);
    CHECK(close_to(dets[0].score, 0.9f));
    CHECK(close_to(dets[0].x1, 280.0f));  // (160 - 20) * 2
    CHECK(close_to(dets[0].y1, 60.0f));   // (160 - 40) * 0.5
    CHECK(close_to(dets[0].x2, 360.0f));
    CHECK(close_to(dets[0].y2, 100.0f));

    CHECK(dets[1].cls == 1);
    CHECK(close_to(dets[1].score, 0.8f));
    CHECK(close_to(dets[1].x1, 500.0f));  // (300 - 50) * 2
    CHECK(close_to(dets[1].x2, 640.0f));  // 700 clipped to the image width
    CHECK(close_to(dets[1].y2, 160.0f));  // 175 clipped to the image height

    // A score exactly at the threshold is not kept (same rule as the Python demo).
    CHECK(decode(out.data(), channels, boxes, 0.9f, 1, 1, 320, 320).empty());
}

int main() {
    test_iou();
    test_nms();
    test_decode();
    if (failures == 0) std::printf("All tests passed\n");
    return failures == 0 ? 0 : 1;
}
