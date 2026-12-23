// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <musa_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "magpietts_cuda_sampling.h"

namespace {

bool forbidden_token(int id, int audio_codebook_size, int audio_eos_id, bool forbid_audio_eos) {
    const int base = audio_codebook_size;
    if (id == base || id == base + 2 || id == base + 3 || id == base + 4 || id == base + 5 ||
        id == base + 6 || id == base + 7) {
        return true;
    }
    return forbid_audio_eos && id == audio_eos_id;
}

int oracle_argmax(const std::vector<float> & cond, const std::vector<float> & uncond, int codebook,
                  int vocab_size, int audio_codebook_size, int audio_eos_id, bool use_cfg,
                  float cfg_scale, bool forbid_audio_eos) {
    int best_id = 0;
    float best = -INFINITY;
    const size_t off = static_cast<size_t>(codebook) * vocab_size;
    for (int id = 0; id < vocab_size; ++id) {
        float value = cond[off + id];
        if (use_cfg) {
            value = cfg_scale * value + (1.0f - cfg_scale) * uncond[off + id];
        }
        if (forbidden_token(id, audio_codebook_size, audio_eos_id, forbid_audio_eos)) {
            value = -INFINITY;
        }
        if (value > best || (value == best && id < best_id)) {
            best = value;
            best_id = id;
        }
    }
    return best_id;
}

bool expect(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "[musa-sampling] %s\n", message);
        return false;
    }
    return true;
}

} // namespace

int main() {
    int device_count = 0;
    if (!expect(musaGetDeviceCount(&device_count) == musaSuccess && device_count > 0,
                "no MUSA device available")) {
        return 1;
    }
    musaDeviceProp prop{};
    if (!expect(musaGetDeviceProperties(&prop, 0) == musaSuccess, "device query failed")) {
        return 1;
    }
    std::printf("[musa-sampling] runtime=5.3 device=%s path=MUSA-kernel host-fallback=disabled\n",
                prop.name);

    constexpr int codebooks = 2;
    constexpr int vocab_size = 4096;
    constexpr int audio_codebook_size = 4;
    constexpr int audio_eos_id = 9;
    const size_t elements = static_cast<size_t>(codebooks) * vocab_size;
    std::vector<float> cond(elements, -4.0f);
    std::vector<float> uncond(elements, -2.0f);
    cond[3] = 7.0f;
    cond[vocab_size + 2] = 6.0f;
    uncond[3] = 1.0f;
    uncond[vocab_size + 2] = 2.0f;
    // The numerically larger forbidden token must never win.
    cond[4] = 100.0f;
    cond[vocab_size + 6] = 100.0f;

    float * d_cond = nullptr;
    float * d_uncond = nullptr;
    if (!expect(musaMalloc(reinterpret_cast<void **>(&d_cond), elements * sizeof(float)) == musaSuccess,
                "conditional allocation failed") ||
        !expect(musaMalloc(reinterpret_cast<void **>(&d_uncond), elements * sizeof(float)) == musaSuccess,
                "unconditional allocation failed")) {
        return 1;
    }
    bool ok = musaMemcpy(d_cond, cond.data(), elements * sizeof(float), musaMemcpyHostToDevice) == musaSuccess &&
              musaMemcpy(d_uncond, uncond.data(), elements * sizeof(float), musaMemcpyHostToDevice) == musaSuccess;
    if (!expect(ok, "device upload failed")) {
        musaFree(d_cond);
        musaFree(d_uncond);
        return 1;
    }

    magpietts_cuda_sampler * sampler = magpietts_cuda_sampler_create(codebooks);
    if (!expect(sampler != nullptr, "sampler creation failed")) {
        musaFree(d_cond);
        musaFree(d_uncond);
        return 1;
    }

    char error[256] = {};
    std::vector<int32_t> codes(codebooks, -1);
    std::vector<int32_t> argmax(codebooks, -1);
    ok = magpietts_cuda_sample_codebooks(
        sampler, d_cond, d_uncond, codebooks, vocab_size, audio_codebook_size, audio_eos_id, true,
        1.5f, 0.0f, 3, true, 1234, 7, 2, codes.data(), argmax.data(), error, sizeof(error));
    if (!expect(ok, error[0] ? error : "nominal sampling failed")) {
        magpietts_cuda_sampler_free(sampler);
        musaFree(d_cond);
        musaFree(d_uncond);
        return 1;
    }
    const int expected0 = oracle_argmax(
        cond, uncond, 0, vocab_size, audio_codebook_size, audio_eos_id, true, 1.5f, true);
    const int expected1 = oracle_argmax(
        cond, uncond, 1, vocab_size, audio_codebook_size, audio_eos_id, true, 1.5f, true);
    ok = expect(argmax[0] == expected0 && argmax[1] == expected1 && codes == argmax,
                "nominal output differs from CPU oracle");
    std::printf("[musa-sampling] nominal codes=%d,%d oracle=%d,%d\n", codes[0], codes[1], expected0, expected1);

    // Boundary: top_k=0 is clamped to one candidate and vocab_size=1 is valid.
    std::vector<float> boundary_cond(elements, -1.0f);
    ok = ok &&
         musaMemcpy(d_cond, boundary_cond.data(), elements * sizeof(float), musaMemcpyHostToDevice) == musaSuccess;
    std::fill(codes.begin(), codes.end(), -1);
    std::fill(argmax.begin(), argmax.end(), -1);
    std::memset(error, 0, sizeof(error));
    ok = ok && magpietts_cuda_sample_codebooks(
                    sampler, d_cond, nullptr, 1, 1, 0, 0, false, 1.0f, 0.0f, 0, false, 77, 0, 0,
                    codes.data(), argmax.data(), error, sizeof(error));
    ok = ok && expect(codes[0] == 0 && argmax[0] == 0, "boundary output is not deterministic");
    std::printf("[musa-sampling] boundary top_k=0 vocab=1 code=%d\n", codes[0]);

    // Failure: the production limit is reported, with no fallback path.
    std::memset(error, 0, sizeof(error));
    const bool failure = magpietts_cuda_sample_codebooks_device(
        sampler, d_cond, nullptr, 1, vocab_size + 1, audio_codebook_size, audio_eos_id, false, 1.0f,
        0.0f, 1, false, 1, 0, 0, 0, error, sizeof(error));
    ok = ok && expect(!failure && std::strstr(error, "exceeds supported limit") != nullptr,
                      "invalid vocab failure was not reported");
    std::printf("[musa-sampling] failure invalid_vocab=%d error=%s\n", vocab_size + 1, error);

    magpietts_cuda_sampler_free(sampler);
    musaFree(d_cond);
    musaFree(d_uncond);
    return ok ? 0 : 1;
}
