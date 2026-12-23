# MUSA MagpieTTS sampler path

The first repository-owned MUSA production slice is the MagpieTTS codebook
sampler in `src/tts/magpietts/magpietts_cuda_sampling.cu`.  Its kernel and
sampling behavior remain shared with CUDA; `magpietts_musa_sampling.mu` is the
MUSA translation-unit entry point, and `magpietts_gpu_runtime.h` is the small
compatibility boundary that maps the CUDA-shaped runtime calls to the MUSA 5.3
`musa_*` API when `NEMO_SPEECH_MUSA` is defined.  No CPU sampler is linked into
the focused target.

## Build and runtime evidence

On an MTT S5000 host, with the inherited logical `musa:0` device and no physical selector
set, the focused production source and oracle test were built with:

```bash
export MUSA_HOME=/usr/local/musa
export PATH=/usr/local/musa/bin:$PATH
mcc -x musa -DNEMO_SPEECH_MUSA=1 -std=c++17 \
  -I/usr/local/musa/include -Isrc/tts/magpietts -c \
  src/tts/magpietts/magpietts_musa_sampling.mu -o /outputs/magpie_sampling_musa.o
mcc -x musa -DNEMO_SPEECH_MUSA=1 -std=c++17 \
  -I/usr/local/musa/include -Isrc/tts/magpietts -c \
  tests/cpp/test_magpietts_musa_sampling.mu -o /outputs/test_magpie_musa.o
mcc /outputs/magpie_sampling_musa.o /outputs/test_magpie_musa.o \
  -L/usr/local/musa/lib -lmusart -lmusa -Wl,-rpath,/usr/local/musa/lib \
  -o /outputs/test_magpietts_musa_sampling
LD_LIBRARY_PATH=/usr/local/musa/lib:$LD_LIBRARY_PATH \
  /outputs/test_magpietts_musa_sampling
```

The mounted toolkit reports MUSA 5.3 and `musaInfo` reports `MTT S5000`.
The runtime test output was:

```text
[musa-sampling] runtime=5.3 device=MTT S5000 path=MUSA-kernel host-fallback=disabled
[musa-sampling] nominal codes=3,2 oracle=3,2
[musa-sampling] boundary top_k=0 vocab=1 code=0
[musa-sampling] failure invalid_vocab=4097 error=CUDA sampler vocab size exceeds supported limit
```

The test compares nominal output (including CFG and forbidden-token handling)
with a deterministic CPU oracle, checks the `top_k=0`/`vocab_size=1` boundary,
and checks the invalid-vocabulary failure.  The device-pointer launch and
explicit `MUSA-kernel` marker establish that this target does not fall back to
CPU sampling.  Raw compiler and runtime logs are retained under `/outputs`:
`musa_build_production.log`, `musa_build_test.log`, `musa_build_link.log`, and
`musa_build_runtime.log`; the bounded `musa_device_identity.log` captures the
toolkit/device query, and `musa_runtime_linkage.log` shows the executable
resolves `libmusart.so.5`.  The equivalent Ninja target was also configured and
built successfully with the toolkit's `EnableMUSALanguage` module; its bounded
logs are `musa_cmake_check_config.log`, `musa_cmake_check_build.log`, and
`musa_cmake_check_runtime.log`.  A repository-wide configure was not used
because this checkout's `ggml` submodule is uninitialized; the focused target
does not depend on it.

## Remaining CUDA-only surfaces

This change intentionally does not port the in-tree cuBLAS shim
(`kernels/cublas_shim.cu`, `NEMO_SPEECH_CUBLAS_SHIM`) or the patched ggml CUDA
backend and its fused attention, depthwise-convolution, BF16, NVFP4, and
CUDA-graph kernels.  Those surfaces still require the CUDA toolchain; the
MUSA production slice is limited to MagpieTTS codebook sampling.
