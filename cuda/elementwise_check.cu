/*
Checking operations perform correctly on GPU after wrapping.
*/

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "../layers.h"
#include "elementwise.cuh"

float max_abs_difference(const Tensor& expected, const Tensor& actual) {
    float max_difference = 0.0f;
    for (std::size_t i = 0; i < expected.data.size(); ++i) {
        max_difference = std::max(max_difference, std::fabs(expected.data[i] - actual.data[i]));
    }
    return max_difference;
}

void report(const char* name, float max_difference, float tolerance) {
    std::printf("%-6s max diff vs CPU: %g  %s\n", name, max_difference,
                max_difference <= tolerance ? "PASS" : "FAIL");
}

int main() {
    Tensor left({5, 3000});
    Tensor right({5, 3000});
    for (std::size_t i = 0; i < left.data.size(); ++i) {
        left.data[i] = std::sin(0.01f * i) * 4.0f;
        right.data[i] = std::cos(0.02f * i);
    }

    // moving to GPU VRAM
    DeviceTensor device_left = upload(left);
    DeviceTensor device_right = upload(right);

    // same function names: Tensor arguments -> CPU version, DeviceTensor arguments -> GPU version
    report("add", max_abs_difference(add(left, right), download(add(device_left, device_right))), 0.0f);
    report("scale", max_abs_difference(scale(left, 0.125f), download(scale(device_left, 0.125f))), 0.0f);
    report("gelu", max_abs_difference(gelu(left), download(gelu(device_left))), 1e-5f);
    return 0;
}
