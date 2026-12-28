# Third-party notices

The [MIT license](LICENSE) covers Q4Engine code. External libraries, container
layers and model files retain their own terms. The source tree contains build
instructions for the libraries below. It does not bundle their distributions.

## Native dependencies

| Component | Where Q4Engine uses it | Upstream terms |
|---|---|---|
| OpenSSL libcrypto | `native/model.cpp` computes SHA-256 checksums. CMake looks for OpenSSL in both CPU and CUDA builds. | OpenSSL 3.0 and later use Apache License 2.0. Older versions have different terms. See [OpenSSL licensing by release](https://openssl-library.org/source/license/). |
| NVIDIA CUDA Toolkit | CUDA builds use the CUDA runtime, cuBLAS and cuBLASLt for GPU execution and matrix operations. | Consult the agreement for the installed toolkit version. The default Docker build uses [CUDA 13.0.0](https://docs.nvidia.com/cuda/archive/13.0.0/eula/index.html). |

## Python and test data

The Python client uses the standard library. [pyproject.toml](pyproject.toml)
lists its build and development tools. The [tokenizer tests](tests/native/engine_tokenizer_test.cpp)
include reference token IDs generated with Python `tokenizers` 0.22.2.
Running the tests does not require that package.

## Model files

Supply main and draft weights, tokenizer files and model configurations
separately. Check the terms for each exact model revision, including the
quantized checkpoint and any assistant model. Q4Engine's license grants
no rights to redistribute those files.

## Binary and container releases

Include the Q4Engine license with distributed binaries. Check the libraries
actually shipped, including any statically linked components, and retain the
license texts and notices required by those versions.

The [Dockerfile](ops/Dockerfile) uses NVIDIA CUDA images based on Ubuntu.
The runtime image also includes operating system packages such as
`libssl3t64`, `curl` and `ca-certificates`. Preserve the base image notices
and check the package copyright files under `/usr/share/doc/` in the final
image. Record the exact image digest and package versions when releasing
an image so recipients can identify the components it contains.
