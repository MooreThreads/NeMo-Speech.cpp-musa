// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Runtime header used by the MagpieTTS GPU sampler.  MUSA 5.3 provides a
// CUDA-shaped kernel language through mcc, but its public runtime names are
// musa*.  Keep the production sampler source shared while making that ABI
// boundary explicit and local.
#if defined(NEMO_SPEECH_MUSA)
#    include <musa_runtime.h>

#    ifndef cudaError_t
#        define cudaError_t musaError_t
#    endif
#    ifndef cudaStream_t
#        define cudaStream_t musaStream_t
#    endif
#    ifndef cudaDeviceProp
#        define cudaDeviceProp struct musaDeviceProp
#    endif
#    ifndef cudaSuccess
#        define cudaSuccess musaSuccess
#    endif
#    ifndef cudaStreamNonBlocking
#        define cudaStreamNonBlocking musaStreamNonBlocking
#    endif
#    ifndef cudaMemcpyDeviceToDevice
#        define cudaMemcpyDeviceToDevice musaMemcpyDeviceToDevice
#    endif
#    ifndef cudaMemcpyDeviceToHost
#        define cudaMemcpyDeviceToHost musaMemcpyDeviceToHost
#    endif
#    ifndef cudaGetDeviceCount
#        define cudaGetDeviceCount musaGetDeviceCount
#    endif
#    ifndef cudaGetDevice
#        define cudaGetDevice musaGetDevice
#    endif
#    ifndef cudaGetDeviceProperties
#        define cudaGetDeviceProperties musaGetDeviceProperties
#    endif
#    ifndef cudaGetLastError
#        define cudaGetLastError musaGetLastError
#    endif
#    ifndef cudaGetErrorString
#        define cudaGetErrorString musaGetErrorString
#    endif
#    ifndef cudaStreamCreateWithFlags
#        define cudaStreamCreateWithFlags musaStreamCreateWithFlags
#    endif
#    ifndef cudaStreamDestroy
#        define cudaStreamDestroy musaStreamDestroy
#    endif
#    ifndef cudaStreamSynchronize
#        define cudaStreamSynchronize musaStreamSynchronize
#    endif
#    ifndef cudaMalloc
#        define cudaMalloc musaMalloc
#    endif
#    ifndef cudaFree
#        define cudaFree musaFree
#    endif
#    ifndef cudaMemcpyAsync
#        define cudaMemcpyAsync musaMemcpyAsync
#    endif
#else
#    include <cuda_runtime.h>
#endif
