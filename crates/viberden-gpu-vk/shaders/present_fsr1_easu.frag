// SPDX-FileCopyrightText: Copyright (c) 2021 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// EASU, the upscaling half of FidelityFX Super Resolution 1.0, after FsrEasuF of AMD's ffx_fsr1.h.
// Rebuild `PRESENT_FSR1_EASU_FRAG_SPV` in src/shaders.rs with:
//   glslc --target-env=vulkan1.3 -O present_fsr1_easu.frag

#version 450

layout (set = 0, binding = 0) uniform sampler2D source;
layout (location = 0) in vec2 uv;
layout (location = 0) out vec4 color;

// The 12 texels around the output pixel:
//     b c
//   e f g h
//   i j k l
//     n o
const int B = 0, C = 1, E = 2, F = 3, G = 4, H = 5, I = 6, J = 7, K = 8, L = 9, N = 10, O = 11;
const vec2 OFFSETS[12] = vec2[](
    vec2(0, -1), vec2(1, -1),
    vec2(-1, 0), vec2(0, 0), vec2(1, 0), vec2(2, 0),
    vec2(-1, 1), vec2(0, 1), vec2(1, 1), vec2(2, 1),
    vec2(0, 2), vec2(1, 2));

vec2 direction = vec2(0.0);
float edge = 0.0;

// How much one axis is an edge: 0 where the gradient turns back, 1 where it keeps going.
float edge_of(float before, float center, float after) {
    const float steepest = max(abs(after - center), abs(center - before));
    const float straight = clamp(abs(after - before) / max(steepest, 1.0 / 32768.0), 0.0, 1.0);
    return straight * straight;
}

// Adds the gradient of the "+" around one of the four nearest texels, by its bilinear weight.
void add_gradient(float weight, float up, float left, float center, float right, float down) {
    direction += vec2(right - left, down - up) * weight;
    edge += (edge_of(left, center, right) + edge_of(up, center, down)) * weight;
}

void main() {
    const vec2 size = vec2(textureSize(source, 0));
    const vec2 position = uv * size - 0.5;
    const vec2 origin = floor(position);
    const vec2 pp = position - origin;

    vec3 tap[12];
    float luma[12];
    for (int i = 0; i < 12; ++i) {
        tap[i] = textureLod(source, (origin + OFFSETS[i] + 0.5) / size, 0.0).rgb;
        luma[i] = dot(tap[i], vec3(0.5, 1.0, 0.5));
    }

    add_gradient((1.0 - pp.x) * (1.0 - pp.y), luma[B], luma[E], luma[F], luma[G], luma[J]);
    add_gradient(pp.x * (1.0 - pp.y), luma[C], luma[F], luma[G], luma[H], luma[K]);
    add_gradient((1.0 - pp.x) * pp.y, luma[F], luma[I], luma[J], luma[K], luma[N]);
    add_gradient(pp.x * pp.y, luma[G], luma[J], luma[K], luma[L], luma[O]);

    const float squared = dot(direction, direction);
    direction = squared < 1.0 / 32768.0 ? vec2(1.0, 0.0) : direction * inversesqrt(squared);
    edge = edge * 0.5;
    edge *= edge;

    // On an edge the kernel gets longer along it (y) and a little narrower across it (x).
    const float stretch = 1.0 / max(abs(direction.x), abs(direction.y));
    const vec2 anisotropy = vec2(1.0 + (stretch - 1.0) * edge, 1.0 - 0.5 * edge);
    // The window shrinks to zero at `reach`; past it the polynomial would grow again.
    const float lobe = 0.5 + (0.25 - 0.04 - 0.5) * edge;
    const float reach = 1.0 / lobe;

    vec3 sum = vec3(0.0);
    float total = 0.0;
    for (int i = 0; i < 12; ++i) {
        const vec2 offset = OFFSETS[i] - pp;
        const vec2 rotated = vec2(dot(offset, direction),
                                  dot(offset, vec2(-direction.y, direction.x))) * anisotropy;
        const float d2 = min(dot(rotated, rotated), reach);
        const float base = 0.4 * d2 - 1.0;
        const float window = lobe * d2 - 1.0;
        const float weight = (1.5625 * base * base - 0.5625) * window * window;
        sum += tap[i] * weight;
        total += weight;
    }

    // The negative lobe rings; the four nearest texels bound the result.
    const vec3 low = min(min(tap[F], tap[G]), min(tap[J], tap[K]));
    const vec3 high = max(max(tap[F], tap[G]), max(tap[J], tap[K]));
    color = vec4(clamp(sum / total, low, high), 1.0);
}
