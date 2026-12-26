# Third-Party Notices

This repository (`sm86-diffusion-exato-kernels`) is licensed under the Apache License, Version 2.0, except where noted below.

## ampere-int8-attention (MIT License)

The source files under `csrc/ampere_int8_attention/` and the compiled library
`build/torch-cuda/sm86_diffusion_exato/libampere_int8_attention.so` are distributed under the MIT License
(see `csrc/ampere_int8_attention/LICENSE`):

Copyright (c) 2026 JoaoZaokk

## NVIDIA CUTLASS & CUDA Runtime

- `csrc/dp_gemm.cu` is compiled against NVIDIA CUTLASS 4.x headers (BSD 3-Clause License).
- Compiled `.so` binaries statically link the NVIDIA CUDA Runtime (`cudart_static`), governed by the NVIDIA CUDA Toolkit End User License Agreement (Attachment A permits redistribution).
