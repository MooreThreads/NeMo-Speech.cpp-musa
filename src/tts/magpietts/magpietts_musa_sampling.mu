// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// MUSA translation unit for the shared production sampler.  Keeping the
// implementation in the .cu file preserves the CUDA build while this .mu
// entry point makes CMake invoke mcc in MUSA mode instead of CUDA mode.
#ifndef NEMO_SPEECH_MUSA
#    define NEMO_SPEECH_MUSA 1
#endif
#include "magpietts_cuda_sampling.cu"
