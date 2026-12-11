// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Trent Nelson
#include <algorithm>
#include <cmath>
#include <cstdint>

// Flow points from the current source frame into the latest anchor. Use a
// small motion tile and attenuate mismatched pixels (occlusion or a bad match).
extern "C" void transfer(std::uint8_t* current, const std::uint8_t* anchor,
                         const std::uint8_t* enhanced, int width, int height,
                         const float* flow, int fw, int fh) {
    constexpr int tile = 8;
    const float sx = static_cast<float>(width) / fw;
    const float sy = static_cast<float>(height) / fh;
    #pragma omp parallel for schedule(static) num_threads(6)
    for (int y = 0; y < height; ++y) {
        const int fy = std::min(fh - 1, static_cast<int>(y / sy));
        for (int x = 0; x < width; x += tile) {
            const int fx = std::min(fw - 1, static_cast<int>((x + tile / 2) / sx));
            const auto* v = &flow[2 * (fy * fw + fx)];
            const int ax = x + std::lround(v[0] * sx);
            const int ay = y + std::lround(v[1] * sy);
            const int n = std::min(tile, width - x);
            if (ay < 0 || ay >= height || ax < 0 || ax + n > width) continue;
            const int a = ay * width + ax, p = y * width + x;
            for (int i = 0; i < n; ++i) {
                const int value = current[p+i];
                const int weight = std::max(0, 32 - 2 * std::abs(value - anchor[a+i]));
                const int delta = enhanced[a+i] - anchor[a+i];
                current[p+i] = std::clamp(value + (delta * weight) / 32, 0, 255);
            }
        }
    }
}
