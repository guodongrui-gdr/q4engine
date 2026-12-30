<img src="console/web/public/q4.svg" align="right" width="80" height="80" alt="">

# Q4Engine

[English](README.md) | **简体中文**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

面向 **NVIDIA Blackwell（SM120）** 单卡优化的原生 C++20/CUDA 大模型推理引擎，**除 CUDA 与 OpenSSL 外零第三方运行时依赖**。

专为 **NVIDIA RTX PRO 6000 Blackwell Workstation Edition**（SM120 架构，188 个流多处理器，96 GiB GDDR7 显存，标称带宽 1,792 GB/s）优化，当前内置四套开源模型插件：**Qwen4-35B-A3B-FP8**、**Muse-Glimmer-1.5-30B-NVFP4**（含 **DFlash2-16**）、多模态模型 **Hy4.1-flash-INT4**（含 **SigLIP2** 视觉编码器与 **DFly2.1** 投机草稿模型）以及 **gpt-oss-120b**（MXFP4 MoE 与 Harmony 协议）。

## 支持的模型

| 模型 | 网络结构 | 量化与显存特点 | 上下文与注意力 | 投机解码 | 亮点说明 |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B-FP8** | 40 层混合（30 层 GDN + 10 层 QSA），4 路多路残差（HC），256 个路由专家 + 1 个共享专家（每次激活 8 个） | 路由专家原生 FP8 E4M3 + 原始 **FP32 `128×128` 缩放系数**；GDN 递归状态保持 FP32；稠密层与主输出头为 BF16/FP32 | **1M（`1,048,576`）** token；QSA 采用 NVFP4 主缓存 + FP8 索引缓存（每步选前 512 块，压缩比 4） | **MTP** 与 **DFlash2**（使用主 BF16 输出头无损校验） | 可选 `--ple-on-cpu` 将约 19.07 GiB 的第 1 层查表放到主机内存，多腾出约 1,450 个 KV Cache 页 |
| **Muse-Glimmer-1.5-30B-NVFP4 + DFlash2-16** | 52 层稠密混合注意力（39 层 2,048 局部窗口 + 13 层全局无位置编码），GQA `Q=32 / KV=2`（`D=128`） | NVFP4 主权重；BF16 或 NVFP4 分页 KV Cache（开启 `--kv-cache-dtype nvfp4` 可省 **3.56×** KV 显存） | **1M（`1,048,576`）** token；无循环状态 | **DFlash2-16**（5 层，16 token 并行草稿块，无损校验） | 使用配套草稿模型时设置 `--dflash-block-size 16` |
| **Hy4.1-flash-INT4**（多模态） | 42 层 4 路恒等超连接（iHC），1 层稠密 + 41 层 LatentMoE（512 个路由专家 + 1 个共享专家，每次激活 16 个），27 层 SigLIP2 视觉编码器 + 2×2 感知适配层 | 对称 **INT4** LatentMoE（`group_size=128`）、FP8 E4M3 `128×128` 分块线性层、BF16/FP8 MLA 缓存、原生 16 位 BF16 内存映射（mmap）**Engram** N-gram 查表（层 `{1, 11, 21, 31}`） | **1M（`1,048,576`）** token；**30** 层 SWA-512 滑动窗口 + **12** 层 IndexPool 稀疏 MLA（压缩比 4，选前 512 组 / 2,048 候选） | **DFly2.1**（5 层，块长 8：1 个锚点 + 7 个草稿槽，复用稀疏层 KV 与索引） | `q4_cli` 支持可重复传入 `--image <path>`；配套 `q4_bench --mode hy41` 文本与多模态基准测试 |
| **gpt-oss-120b** | 36 层交替注意力（18 层 128 局部滑动窗口 + 18 层全局），GQA `Q=64 / KV=8`（`D=64`，带可学习 `attn_sinks`），128 个路由专家（每次激活 4 个） | 原生 **MXFP4** 路由专家（OCP FP4 E2M1 + UE8M0 32 元素块缩放）；注意力、路由、词嵌入与主输出头为 BF16/FP32；BF16 KV Cache | **128K（`131,072`）** token（YaRN RoPE）；256 槽滑动窗口环 + 分页全局 KV（每页 `9 MiB`） | — | 内置 O200k Harmony 对话、流式思考与工具调用适配；配套 `q4_bench --mode gptoss` 基准测试 |

## 硬件与环境要求

| 场景 | 要求 |
|---|---|
| **GPU 推理（SM120）** | NVIDIA Blackwell 显卡（`120-real` / `120a-real`，例如 RTX PRO 6000 Blackwell 96 GiB GDDR7）；CUDA **12.8+**；Linux x86_64；CMake **3.25+**；g++ **12+**（支持 C++20）；OpenSSL 开发库（`libssl-dev`） |
| **纯 CPU 编译、测试与 Python SDK** | 任意 Linux x86_64/arm64 主机（无需 GPU）；CMake **3.25+**；g++ **12+**（支持 C++20）；OpenSSL 开发库（`libssl-dev`）；Python **3.10+**（客户端仅依赖标准库） |

## 无 GPU 快速体验

CPU 版本可以模拟推理、运行单元测试和验证 Python SDK，无需下载模型。要在 GPU 上生成文本，请参阅[模型获取与运行指南](docs/MODEL_SETUP.md)，其中列出了固定版本、使用条款和文件检查步骤。

在 Ubuntu 24.04 上，先运行 `sudo apt install cmake g++ libssl-dev python3-venv`，然后在项目根目录执行以下命令。

```bash
# 1. 使用 cpu-only 预设配置并编译（Q4_CUDA=OFF）
cmake --preset cpu-only
cmake --build build-cpu -j4 --target engine_all

# 2. 运行全量纯 CPU 单元测试
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ctest --test-dir build-cpu -L cpu --no-tests=error --output-on-failure

# 3. 运行零依赖 Python SDK 自检示例（内置模拟服务，无需 GPU）
python3 examples/q4_sdk_quickstart.py --self-test

# 4. 在虚拟环境中安装测试工具，运行 SDK 单元测试
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e ".[dev]"
python3 -m pytest -q tests/test_prod_client_sdk.py
```

## 文档导航

- 架构与显存说明：[docs/ARCHITECTURE_SM120.md](docs/ARCHITECTURE_SM120.md)
- 多模型扩展与首次启动加速指南：[docs/MODEL_EXTENSION_GUIDE.md](docs/MODEL_EXTENSION_GUIDE.md)
- Muse Glimmer 1.5 30B NVFP4 + DFlash2-16 架构与运行方法：[docs/MUSE_GLIMMER_SM120.md](docs/MUSE_GLIMMER_SM120.md)
- 混合批处理设计（首次处理输入与逐词生成合并执行）：[docs/DESIGN_UNIFIED_MIXED_BATCH.md](docs/DESIGN_UNIFIED_MIXED_BATCH.md)
- 推理优化与复测方法：[docs/INFERENCE_OPTIMIZATION.md](docs/INFERENCE_OPTIMIZATION.md)
- 离线回归对比：[docs/BENCH_REGRESSION.md](docs/BENCH_REGRESSION.md)（介绍如何核对两组基准的配置、贪心输出和性能中位数）
- 生产部署、监控与故障排查手册：[docs/PRODUCTION_RUNBOOK.md](docs/PRODUCTION_RUNBOOK.md)
- gpt-oss-120b 架构、MXFP4 算子与运行指南：[docs/GPTOSS_SM120.md](docs/GPTOSS_SM120.md)

## Hy4.1 并发与请求来源

所有请求共享 KV Cache。配置 `--max-kv-pages 2048` 时，每页 256 个 token，`/v1/models` 返回的单请求上限为 524,288 个 token。输入含模板和图片，另需预留 `max_tokens` 指定的输出长度（默认 16,384）。总长度超限时，服务在发送流式响应头之前返回 HTTP 400。可用页暂时不足时，新请求按到达顺序排队，已运行的请求保留继续 Prefill 和 Decode 所需的页。

启用 `--log-format json` 后，可通过 `req_id` 关联 `request_started` 和 `request`。日志记录 TCP 对端 IP、端口和客户端产品名及版本。经代理或 SSH 隧道访问时，对端可能是代理或本机。请限制日志访问权限。输入长度包含共享前缀，不能直接换算为实际显存占用。

在 `/metrics` 中，`q4engine_admission_waiting_requests` 表示等待准入的请求数，`q4engine_scheduler_active_requests` 包含已进入 Prefill 或 Decode 的请求。日志中的 `queue_wait_ms` 统计请求提交给后端后等待准入或取消的时间，TTFT 包含这段时间。若 CUDA 严重错误导致上下文失效，健康检查和新推理请求将返回 HTTP 503，需要重启服务。

## 本机管理后台

[Q4Engine Console](console/README.md) 可连接现有推理服务，也可在空闲端口托管一个新实例。后台提供模型启停与切换、逐请求跟踪、GPU 和 KV Cache 监控、配置预检、热更新及流式对话。逐请求记录只包含计数、耗时和状态，不保存输入输出文本。历史数据存入 SQLite，也可查询 Prometheus 聚合曲线。

在仓库根目录使用 Node.js 22.12 或更高版本、npm 和 uv 打包。安装后运行后台无需 Node.js。下面的命令连接已有的本机服务。

```bash
./scripts/build_console.sh
uv venv --python 3.13 .local/console-env
uv pip install --python .local/console-env/bin/python .local/console-wheels/*.whl nvidia-ml-py
.local/console-env/bin/q4_console --engine-url http://127.0.0.1:31004
```

后台默认只监听本机回环地址。打开 [http://127.0.0.1:31005](http://127.0.0.1:31005)，使用终端打印的一次性口令登录。长期使用可运行 `.local/console-env/bin/q4_console --hash-password` 生成密码哈希，并通过 `Q4_CONSOLE_PASSWORD_HASH` 配置。推理和管理密钥分别通过 `Q4_API_KEY`、`Q4_ADMIN_KEY` 传入，取值需与引擎一致。

需要从受信网络内的其他设备访问时，在启动后台的命令中添加 `--host 0.0.0.0`，监听所有 IPv4 网卡。浏览器使用 `http://<服务器实际 IPv4 地址>:31005` 访问。若修改了 `--port`，请使用对应的后台端口。浏览器写操作要求 `Host` 与 `Origin` 同源。HTTP 流量未经加密，仅在受信网络使用。后台仍通过本机回环地址连接 `q4_serve`，禁止转发引擎的 `/admin/` 路径。

需要启动、停止和切换模型时，在后台命令中添加 `--server-bin ./build/q4_serve --model-root /var/models`，并为受管实例选择未占用的引擎端口。后台不会接管外部进程。切换模型会中断服务，旧进程退出后才会加载新模型。后台退出时受管引擎继续运行。

新版引擎启用 `Q4_ADMIN_KEY` 后，通过 `GET /admin/requests?after=0&limit=256` 提供活跃请求和最近 4096 条完成记录。后台按游标补读短请求。旧版引擎仍可查看聚合指标，需在维护窗口重启至新版才能使用逐请求跟踪。配置重载和缓存重置可同时发送 `X-Q4-Run-Id` 与 `X-Q4-Revision`，运行标识或配置版本已变化时引擎返回 HTTP 409。

## 四个模型共用的配置热更新

Qwen4、Muse-Glimmer、Hy4.1 和 gpt-oss-120b 共用同一组管理接口。默认关闭，启动新版服务时需单独设置 `Q4_ADMIN_KEY`，与推理密钥分开。管理请求使用 Bearer 鉴权，只允许本机回环连接。反向代理和隧道也可能从回环地址连接，部署时应禁止转发 `/admin/`。

用 `GET /admin/config` 查询配置、预估显存和当前进程的配置版本。先向 `POST /admin/config/validate` 发送要修改的字段，确认结果后再向 `POST /admin/config/reload` 发送相同的 JSON。预检不会预留显存。下面的命令只预检 Hy4.1 的 BF16 512K、16 并发配置。

```bash
curl --fail-with-body -H "Authorization: Bearer $Q4_ADMIN_KEY" -H 'Content-Type: application/json' \
  -d '{"max_batch_size":16,"max_kv_pages":2048,"kv_cache_dtype":"bf16"}' \
  "http://127.0.0.1:${Q4_PORT:-31004}/admin/config/validate"
```

| 预检结果 | 可修改的字段 | 生效方式 |
|---|---|---|
| `online` | `temperature`、`top_p`、`top_k`、`log_format`、`kv_admission_watermark`、`cors_origin`、`max_body_bytes`、`read_timeout_ms`、`write_timeout_ms`、`shutdown_timeout_ms` | 无需排空，立即对新请求、响应头、超时和下一次准入判断生效；`max_body_bytes` 下限为 16 KiB，防止管理接口被自身锁死。 |
| `drain` | `enable_mixed_batch`、`max_prefill_chunk`、`max_prefill_chunk_with_decode`、`decode_steps_per_prefill_chunk`、`decode_recent_grace_steps`、`short_prefill_fast_tokens`、`short_prefill_first`、`prewarm_small_graphs`；Qwen4 另支持 `enable_lpm_admission`、`prefix_coalesce_min_tokens`、`enable_tree_mtp`、`enable_mixed_mtp`、`enable_tool_spec` | 等现有请求结束后更换调度或解码策略，保留模型权重与 KV 缓存。Hy4.1 的 Prefill 单块仍受 1536 token 安全上限约束。 |
| `rebuild` | `max_batch_size`、`max_kv_pages`、`kv_cache_dtype`、`scratch_bytes`、`dflash_block_size`、`enable_cuda_graphs`、`speculation_enabled`；Qwen4 另支持 `max_resident_states` | 排空请求后按需重建资源，保留模型权重，可能清空前缀缓存和 CUDA Graph。`scratch_bytes` 设为 `0` 表示自动规划，显式值低于模型最低需求时会自动向上钳位。 |

Qwen4 固定使用 NVFP4 QSA 和 FP8 索引。Muse 支持 `bf16`、`nvfp4`，Hy4.1 支持 `bf16`、`fp8`。gpt-oss-120b 使用 BF16 KV Cache（单请求上限 131,072 token）。Muse 默认按需分配，启用水位后会按输入与最大输出预留 KV 页，可能降低并发度。投机解码只能启用已加载的草稿模型，关闭后仍保留草稿权重。

排空时新推理请求和健康检查返回 HTTP 503 和 `Retry-After`，重复提交更新返回 409。可用 `GET /admin/config/status` 查看进度。更新失败时尝试恢复原配置，回滚失败或 CUDA 上下文失效时需要重启。向 `POST /admin/cache/reset` 发送 `{}` 可排空请求并重置会话缓存。更换主模型、草稿权重、加载参数、监听地址或程序版本仍需重启。

默认只在本进程内生效。可将 `Q4_RUNTIME_CONFIG` 指向模型目录之外、仅服务用户可写的专用 JSON 文件。成功更新后原子替换文件，下次启动时已保存的字段优先于启动参数。文件无效、模型 ID 或架构不匹配会阻止启动。

## 冷启动加载调优

可通过 `Q4_LOAD_THREADS`（1–32）、`Q4_LOAD_STREAMS`（1–16）、`Q4_LOAD_CHUNK_MIB`（1–64）和 `Q4_LOAD_READAHEAD_MIB`（1–512）设置读取线程数、CUDA 拷贝流数、每个暂存区大小和近似预读距离。0 保留原默认值。开启预读后，Hy4.1 和 Muse 会拆分大张量供多个线程读取。Qwen4 加载专家时，暂存区至少容纳一个专家。增加线程数和分块大小会增加锁页内存占用。用 `Q4_LOAD_PROFILE=1` 记录传输耗时，实际收益需用相同模型和缓存条件对比。

### 单独测量权重读取

Linux 上可用 `Q4_LOAD_DIRECT=1` 让 Hy4.1 和 Muse 的 `pread` 加载器尝试使用 `O_DIRECT`。此选项默认关闭，启用时会跳过 `Q4_LOAD_READAHEAD_MIB` 设置的预读和拆分。读取至少 1 MiB 的数据时，加载器将文件区间向外对齐到 4 KiB，只上传张量本身。小块、文件系统不支持直读或暂存区不满足对齐要求时自动回退到普通读取。直读可减少 CPU 开销，也可能绕过已经命中的文件缓存。Qwen4 使用独立加载器，不受此开关影响。

`q4_weight_io` 使用与服务相同的权重读取代码，只读到普通主机内存，不创建 CUDA 上下文。默认从 12 个 Hy4.1 专家分片各读取 128 MiB。下面的命令在相同分片和偏移上比较两种读取方式。

```bash
CUDA_VISIBLE_DEVICES='' flock /tmp/q4_build.lock cmake --build build -j4 --target q4_weight_io
CUDA_VISIBLE_DEVICES='' ./build/q4_weight_io --model "$Q4_MODEL_DIR" --threads 12 --chunk-mib 16
CUDA_VISIBLE_DEVICES='' ./build/q4_weight_io --model "$Q4_MODEL_DIR" --threads 12 --chunk-mib 16 --direct
```

可用 `--shards`、`--sample-mib` 和 `--start-mib` 指定分片数、总样本大小和各张量内的起始偏移。需要回放全部设备权重时，单独使用 `--full-hy41` 替代这三个参数。全量测试会持续占用磁盘带宽，应选择磁盘空闲时运行。测试跳过 Engram 主表、查找表和形状元数据。

交替运行多轮，比较 `elapsed_ms` 和 `gb_s` 的中位数。检查 `direct_bytes`、`buffered_bytes` 和 `direct_fallbacks` 确认实际读取路径。`read_bytes` 来自 Linux 进程 I/O 统计，明显低于 `bytes` 时需考虑页缓存命中。`cpu_ms` 是进程累计 CPU 时间。`worker_pread_ms_sum` 和 `worker_evict_ms_sum` 分别累计各线程读取和请求回收缓存的时间，包含并行重叠，不能直接相加估算启动耗时。服务启动还包括锁页、GPU 传输与资源初始化，需另行实测。

## 核心名词白话说明

| 名词 | 通俗解释 |
|---|---|
| 预填充（Prefill） | 第一次处理用户输入的提示词，把文本转换成模型内部状态和缓存。 |
| 逐词生成（Decode） | 根据已有上下文，每次生成一个新 token。 |
| 首字延迟（TTFT） | 从发出请求到收到第一个输出 token 的等待时间，越小越好。 |
| 单字生成耗时（TPOT） | 生成阶段平均每吐出一个 token 需要的时间，越小越快。 |
| 缓存复用（Prefix Cache / 精确尾部缓存） | 多轮对话或相似请求共用前面的计算结果，避免重复计算。 |
| 写时复制 | 分叉或共享会话时先共用同一份显存数据，真正修改时再复制一份。 |
| 多词预测投机解码（MTP） | 用一个小草稿层先猜后面几个 token，再由主模型一次性校验，猜对就省时间，猜错就回退，结果不失真。 |
| 混合批处理 | 把“正在首次处理输入”和“正在逐词生成”的请求合到同一次模型计算里，减少重复读取权重。 |
| 短请求优先 | 当多个请求一起等待时，剩余输入更短的请求先算，减少短请求的等待时间。 |
| 最长前缀匹配优先 | 把输入前缀重合度最高的请求优先排到一起，提高缓存命中率。 |
| 过载限流 | 并发或排队到达上限时直接返回 HTTP `503` 和 `Retry-After`，避免服务拖慢或崩溃。 |
| 门控线性注意力（GDN） | Qwen4 中 30 层使用的线性循环注意力层，需要保存每路请求的 FP32 状态。 |
| 稀疏注意力（QSA / IndexPool MLA） | 先挑出最相关的上文片段再做注意力计算，支持 1M（1,048,576）token 长文本。 |
| 逐层词表嵌入（PLE） | Qwen4 第 1 层使用的约 19 GiB 大查表，可放在显存里（更快），也可放在主机内存里（腾出更多并发缓存空间）。 |
| 多路残差连接（HC / iHC） | 模型主干上 4 路并行传递的特征通道；Hy4.1 使用恒等超连接变体 iHC。 |
| 混合专家（MoE / LatentMoE） | 每层包含大量路由专家和 1 个共享专家，每个 token 每次只激活最相关的少数路由专家（Qwen4 为 256 选 8，Hy4.1 为 512 选 16）。 |
| Engram N-gram 查表 | Hy4.1 在层 `{1, 11, 21, 31}` 使用的 16 位 BF16 内存映射记忆查表，按 token 组合哈希检索。 |
| SigLIP2 视觉编码器 | Hy4.1 内置的 27 层视觉编码器，将输入图片转换为视觉 token 供语言主干联合理解。 |
| 普通逐词生成 | 不使用草稿加速、每次由主模型直接生成一个新 token 的默认方式。 |
| 精度格式（FP32 / BF16 / FP8 / NVFP4 / INT4） | 依次表示 32 位、16 位脑浮点、8 位浮点、4 位浮点和 4 位整数；位数越少越省显存，引擎按模块严格守住精度底线。 |
| DFlash2 / DFly2.1 | 多步并行草稿投机模型，一次提出多个候选 token，再交回主模型无损校验。 |
| 编译后的显卡机器指令 | CUDA 程序编译后显卡真正执行的底层指令，离线检查可确保没有寄存器溢出和降精度计算。 |

## 运行安全边界

- **服务端口配置**：`q4_serve` 默认监听 `127.0.0.1:31004`，可通过 `--port <port>` 或环境变量 `Q4_PORT` 指定任意端口；压力测试与小范围试运行示例使用 `30099`。
- **模型目录只读**：所有模型权重目录仅允许读取，严禁修改。
- **直接加载 safetensors**：通过 `--model <path>` 或环境变量 `Q4_MODEL_DIR` 直接加载官方 `safetensors` 模型目录，**无需生成 `weights.tsv` 索引文件**。

## 引擎模块说明（`native/engine/`）

根 [CMakeLists.txt](CMakeLists.txt) 引入 `native/engine/CMakeLists.txt`，按 5 层单向依赖结构组织（`apps -> models + tokenizer -> ops -> core`），聚合构建目标为 `engine_all`：

| CMake 模块 | 构建目标 | 职责说明 | 对应测试 |
|---|---|---|---|
| `cmake/core.cmake` | `q4_engine_core`（含兼容别名 `q4_engine_runtime`） | 模型规格解析（`model_spec`）、后端注册中心（`model_registry`）、并行加载权重（`fast_loader`）、图片解码（`image_decode`）、分页会话池、KV 分层缓存、连续批调度器与 HTTP/SSE 服务 | `engine_runtime_test`、`engine_kv_tier_test`、`engine_core_utils_test` |
| `cmake/ops.cmake` | `q4_engine_ops` | 跨模型共享的 SM120 基础算子（矩阵乘法 `gemm`、NVFP4 `nvfp4_gemm`、混合注意力 `paged_gqa_attn`（含 `D=64` YaRN 与 `attn_sinks`）、`moe_routing`、`mxfp4_moe`、无损采样器 `sampler`） | `engine_nvfp4_test`、`engine_nvfp4_gpu_test`、`engine_gqa_test`、`engine_gqa_gpu_test`、`engine_moe_routing_test`、`engine_mxfp4_moe_test` |
| `cmake/tokenizer.cmake` | `q4_engine_tokenizer` | 通用 C++20 `BpeTokenizer`（支持 Qwen4 与 O200k 预分词）、`IChatTokenizerAdapter`（含 `MuseGlimmerChatAdapter` / `<atem:function_calls>` 与 `HarmonyChatAdapter`）与 `ChatAdapterRegistry` | `engine_tokenizer_test` |
| `cmake/models.cmake` → `models/qwen4/CMakeLists.txt` | `q4_engine_weights`、`q4_engine_hc_gemm`、`q4_engine_moe`、`q4_engine_gdn`、`q4_engine_qsa`、`q4_engine_mtp`、`q4_engine_dflash2`、`q4_engine`、`q4_engine_cuda_backend` | 隔离的 Qwen4 架构插件（40 层整机推理、FP8 MoE、FP32 GDN、NVFP4 QSA、MTP/DFlash2 投机与 CUDA 后端注册） | `engine_weights_test`、`engine_hc_gemm_test`、`engine_moe_test`、`engine_moe_gpu_test`、`engine_gdn_test`、`engine_gdn_gpu_test`、`engine_qsa_test`、`engine_hc_gpu_test`、`engine_qsa_gpu_test`、`engine_mtp_test`、`engine_mtp_gpu_test`、`engine_dflash2_test`、`engine_dflash2_gpu_test`、`engine_e2e_test`、`engine_cuda_backend_test` |
| `cmake/models.cmake` → `models/muse/CMakeLists.txt` | `q4_engine_muse_weights`、`q4_engine_muse_dflash2`、`q4_engine_muse`、`q4_engine_muse_backend` | 完整的 Muse Glimmer 1.5 30B NVFP4 架构插件（52 层稠密混合注意力、BF16/NVFP4 分页 KV、DFlash2-16 无损投机与 CUDA 后端注册，见 [docs/MUSE_GLIMMER_SM120.md](docs/MUSE_GLIMMER_SM120.md)） | `engine_muse_weights_test`、`engine_muse_weights_gpu_test`、`engine_muse_dflash2_test`、`engine_muse_dflash2_gpu_test`、`engine_muse_test`、`engine_muse_backend_test`、`engine_muse_gpu_test`、`engine_extensibility_test` |
| `cmake/models.cmake` → `models/hy41/CMakeLists.txt` | `q4_engine_hy41_weights`、`q4_engine_hy41_ops`、`q4_engine_hy41_engram`、`q4_engine_hy41_vision`、`q4_engine_hy41_dfly2`、`q4_engine_hy41`、`q4_engine_hy41_backend` | 隔离的 Hy4.1-flash-INT4 多模态架构插件（42 层 iHC、FP8 `128×128` 线性层、INT4 LatentMoE、MLA/SWA-512/IndexPool 稀疏注意力、16 位 BF16 mmap Engram 查表、27 层 SigLIP2 视觉编码器、DFly2.1 草稿投机与 CUDA 后端注册） | `engine_hy41_test`、`engine_hy41_gpu_test` |
| `cmake/models.cmake` → `models/gptoss/CMakeLists.txt` | `q4_engine_gptoss_weights`、`q4_engine_gptoss`、`q4_engine_gptoss_backend` | 隔离的 gpt-oss-120b 架构插件（36 层交替 SWA-128 / 全局 GQA `D=64` 含 `attn_sinks` 与 YaRN RoPE、MXFP4 路由 MoE、CUDA Graph 解码与 CUDA 后端注册，见 [docs/GPTOSS_SM120.md](docs/GPTOSS_SM120.md)） | `engine_gptoss_weights_test`、`engine_gptoss_test`、`engine_gptoss_backend_test`、`engine_gptoss_gpu_test` |
| `cmake/audit.cmake` | `engine_math_audit_test` | 算子数值正确性与结果确定性检查 | `engine_math_audit_test` |
| `cmake/apps.cmake` | `q4_cli`、`q4_serve`、`q4_bench` | 模型无关命令行工具、兼容 OpenAI 接口的 HTTP 服务、基准测试工具（支持 `--arch` 与并行加载权重） | `engine_apps_test`、`engine_extensibility_test` |

## 常用构建、测试、服务与压力测试命令

日常编译与纯 CPU 测试建议隐藏 GPU，避免抢占显存：

```bash
# 1. 配置与编译（无 CUDA 环境可用 --preset cpu-only 或 -DQ4_CUDA=OFF；并发编译最多 -j4）
CUDA_VISIBLE_DEVICES='' flock /tmp/q4_build.lock cmake --preset release \
  -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" \
  -DQ4_MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8
CUDA_VISIBLE_DEVICES='' flock /tmp/q4_build.lock cmake --build build -j4 --target engine_all

# 2. 运行纯 CPU 单元测试（标签 cpu，不占显存）
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ctest --test-dir build -L cpu --no-tests=error --output-on-failure

# 3. 仅在确认 GPU 空闲的独占窗口内执行
flock /tmp/q4_gpu.lock ctest --test-dir build -L gpu --no-tests=error --output-on-failure
```

开启 `BUILD_TESTING` 时，`engine_all` 会编译所有已注册的测试，不会自动执行。也可以单独构建 `engine_cpu_tests`、`engine_gpu_tests`（需要 CUDA）或 `engine_test_all`。构建时最多同时运行两个 CUDA 编译任务。CTest 会将整项跳过的测试单独列出，独占窗口验收时应确认跳过数为零。

`scripts/run_gpu_sanitizers.sh --sass-only` 可随时离线运行；脚本会单列无设备函数的对象，反汇编失败或缺少有效记录时会报错。运行时检查会在脚本内部取得 GPU 锁并核查端口与设备状态。

CPU 检查脚本的 `--clean` 和 `--remove-build` 只清理脚本自己创建并标记的构建目录。多个会话同时修改代码时，建议用 `--remove-build` 指向新目录；脚本会在构建前复制根目录的 `CMakeLists.txt`、`native/` 和 `tests/native/`，避免编译期间改动头文件导致同一个类型在不同目标中的布局不一致。

### 命令行工具、服务与基准测试

模型列表和详情接口的 `id` 与 `root` 均使用公开模型名。默认名称由模型架构决定，也可用 `--model-id` 指定公开别名。CLI 的 `index` 字段用 `auto` 或 `explicit` 表示是否显式指定了索引。

原始基准报告可能包含模型路径、服务地址、请求内容和启动参数。对外分享前，可运行 `python3 scripts/share_bench.py .local/raw.json .local/public.json` 提取汇总指标，再检查输出。回归对比仍需使用原始报告。

在项目根目录运行 `docker build -f ops/Dockerfile -t q4engine-local:0.2.0 .` 可构建 Compose 默认使用的本地服务镜像。

所有实际使用 GPU 的示例均需独占 GPU 空闲窗口。贪心验证必须逐词一致，`--allow-tie-mismatch` 仅供诊断。

`q4_serve` 默认监听 `127.0.0.1:31004`，可通过 `--port <port>` 或环境变量 `Q4_PORT` 指定任意端口。所有模型均直接通过 `--model <path>` 或环境变量 `Q4_MODEL_DIR` 从 `safetensors` 目录加载，不需要 `weights.tsv`。

```bash
# 命令行工具：仅在 CPU 上估算显存和内存预算
./build/q4_cli --model /path/to/Qwen4-35B-A3B-FP8 --dry-run --print-budget --json

# 命令行工具：Qwen4 在 GPU 上生成文本（3 步 MTP 投机）
flock /tmp/q4_gpu.lock ./build/q4_cli --model /path/to/Qwen4-35B-A3B-FP8 \
  --prompt "1+2=" --max-tokens 64 --greedy --mtp-depth 3

# 命令行工具：Muse-Glimmer + DFlash2-16 投机解码
flock /tmp/q4_gpu.lock ./build/q4_cli --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --dflash-block-size 16 --prompt "def fibonacci(n):\n" --max-tokens 128 --greedy

# 命令行工具：Hy4.1-flash-INT4 图文多模态推理（--image 可重复传入，需搭配 --prompt）
flock /tmp/q4_gpu.lock ./build/q4_cli --model /path/to/Hy4.1-flash-INT4 \
  --image /path/to/photo.png --prompt "描述这张图片。" --max-tokens 128 --greedy

# 命令行工具：gpt-oss-120b 文本生成（MXFP4 MoE，Harmony 对话格式）
flock /tmp/q4_gpu.lock ./build/q4_cli --model /path/to/gpt-oss-120b \
  --prompt "用两句话解释投机解码。" --max-tokens 128 --greedy

# HTTP 服务：启动兼容 OpenAI 的流式服务（加 --dry-run 可做纯 CPU 模拟运行）
flock /tmp/q4_gpu.lock ./build/q4_serve --host 127.0.0.1 --port 31004 \
  --model /path/to/Qwen4-35B-A3B-FP8 \
  --mtp-depth 3 --max-batch-size 32 --max-kv-pages 512 --max-resident-states 64

# HTTP 服务：gpt-oss-120b（BF16 KV Cache，单请求上限 131,072 token）
flock /tmp/q4_gpu.lock ./build/q4_serve --host 127.0.0.1 --port 31004 \
  --model /path/to/gpt-oss-120b \
  --max-batch-size 32 --max-kv-pages 256

# 基准测试：纯 CPU 模拟检查
./build/q4_bench --dry-run --mode all --json

# 离线比较两组已有的实测 JSON，每个场景至少 3 个样本
python3 scripts/compare_bench.py .local/base/ .local/candidate/ --min-samples 3 --json

# 基准测试：关闭投机解码，测试冷预填充、增量续写和多并发解码吞吐
flock /tmp/q4_gpu.lock ./build/q4_bench --mode all --mtp-depth 0 \
  --max-kv-pages 512 --max-resident-states 64 --json

# 基准测试：对比关闭与开启 3 步投机解码（贪心与随机采样）
flock /tmp/q4_gpu.lock ./build/q4_bench --mode mtp-real --mtp-depth 3 --decode-steps 64 \
  --temperature 0.0 --top-p 1.0 --top-k -1 --json
flock /tmp/q4_gpu.lock ./build/q4_bench --mode mtp-real --mtp-depth 3 --decode-steps 64 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --json

# 基准测试：混合投机解码、多并发长短混合压力测试、Muse 与 Hy4.1 套件
flock /tmp/q4_gpu.lock ./build/q4_bench --mode hybrid-spec --mtp-depth 3 --json
flock /tmp/q4_gpu.lock ./build/q4_bench --mode multi-concurrency-soak --mtp-depth 3 --json
flock /tmp/q4_gpu.lock ./build/q4_bench --mode muse --prompt-preset real --decode-steps 64 \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --dflash-block-size 16 --kv-cache-dtype bf16 --max-kv-pages 540 --json
flock /tmp/q4_gpu.lock ./build/q4_bench --mode hy41 \
  --model /path/to/Hy4.1-flash-INT4 --decode-steps 64 --json
flock /tmp/q4_gpu.lock ./build/q4_bench --mode gptoss \
  --model /path/to/gpt-oss-120b --decode-steps 64 --json

# 在线服务全流程压力测试与异常测试（示例端口 30099）
./scripts/prod_soak_test.py --url http://127.0.0.1:30099 \
  --soak-requests 100 --check-openai-ext --long-context

# 统一 0 显存必过检查（串联编译、CPU 单元测试、离线显卡机器指令检查、pytest、代码检查与脚本语法检查）
./scripts/verify.sh

# CPU 内存/线程/未定义行为检查 & 离线 GPU 指令红线检查（0 显存占用）
./scripts/run_ci_sanitizers.sh --sanitizer asan --jobs 4 --remove-build
./scripts/run_gpu_sanitizers.sh --sass-only --build-dir build
```

`q4_bench` 还支持 `--cold-lens <csv>`（自定义冷预填充长度列表，支持 `K`/`M` 后缀）和 `--inc-cases <csv>`（显式 `history+append` 增量预填充用例列表，与 `--inc-history-lens` / `--inc-append-lens` 互斥）。

## 服务功能、监控与客户端概览

- **OpenAI 接口扩展**：支持 `GET /v1/models/{id}`、`stream_options.include_usage`（流式末尾返回用量）、`response_format={"type":"json_object"}`（校验输出是否为合法 JSON 对象，通过响应头 `X-Response-Format-Valid` 标记）、`X-Request-Id` 请求追踪、关闭反向代理缓冲（`X-Accel-Buffering: no`）、可选 `--api-key` / `Q4_API_KEY` 令牌鉴权与 `--cors-origin` 跨域设置。
- **显存与缓存策略**：`--gpu-memory-utilization <0.10..0.98>`（或环境变量 `Q4_GPU_MEMORY_UTILIZATION`）可自动计算 KV Cache 页数并保留 `1.5 GiB` 安全余量；`--ple-on-cpu` 将 Qwen4 约 `19.07 GiB` 的第 1 层查表放在主机内存中，可多腾出约 `1,450` 个 KV Cache 页用于超长并发。
- **调度与投机开关**：
  - 混合批与投机：`--enable-mixed-batch` / `--disable-mixed-batch`（默认开启）、`--enable-tree-mtp` / `--disable-tree-mtp`（默认开启）、`--enable-mixed-mtp` / `--disable-mixed-mtp`（默认开启）、`--enable-tool-spec` / `--disable-tool-spec`（默认开启）。
  - 分块与延迟保护：`--max-prefill-chunk`（默认 `4096`）、`--max-prefill-chunk-with-decode`（默认 `1024`，Hy4.1 为 `512`）、`--decode-steps-per-prefill`（默认 `2`，Hy4.1 为 `3`，每次长预填充后先跑相应步数解码保护流畅度）、`--decode-grace-steps`（默认 `2`，解码队列刚清空后的缓冲步数）、`--short-prefill-fast-tokens`（默认 `512`，短输入优先直接处理）、`--prewarm-graphs` / `--no-prewarm-graphs`（默认开启启动预热）。
  - 排序与限流：`--no-short-prefill-first`（关闭短请求优先）、`--no-lpm-admission`（关闭最长前缀匹配优先）、`--prefix-coalesce-min-tokens`（默认 `4096`，避免相同长前缀重复同时计算）、`--kv-admission-watermark`（默认 `0.90`，缓存使用率高于 90% 时暂缓大型冷请求准入）。
- **日志与指标**：`--log-format <text|json>`（默认 `text`；`json` 输出单行 JSON 日志，不记录密钥、提示词或回复内容）；`/metrics` 提供请求数、延迟、KV Cache、前缀命中/淘汰、闲置页回收、调度排队与限流、混合批处理、双分支投机与工具模板命中等 Prometheus 指标。完整说明见 [docs/PRODUCTION_RUNBOOK.md](docs/PRODUCTION_RUNBOOK.md)。
- **运维配置（`ops/`）**：[ops/prometheus_alerts.yml](ops/prometheus_alerts.yml)（37 条告警规则）、[ops/grafana_q4engine_dashboard.json](ops/grafana_q4engine_dashboard.json)（49 个监控面板：37 个图表/统计面板 + 12 个分组标题 Row）、[ops/q4-serve.service](ops/q4-serve.service)（`systemd` 服务模板）和 [ops/docker-compose.prod.yml](ops/docker-compose.prod.yml)（Docker Compose 监控部署栈）。
- **零依赖 Python 客户端**：[python/q4engine_client/](python/q4engine_client/) 仅使用 Python 标准库，支持同步/流式对话、`<think>` 思考过程分离、工具调用、`response_format`、`include_usage`、`X-Request-Id`、鉴权、指标解析、重试与取消。流式响应在收到 `[DONE]` 前结束时抛出 `Q4StreamError`，避免把截断的回复当作成功结果。

## 文档与工具索引

| 模块 | 用途 |
|---|---|
| [架构说明](docs/ARCHITECTURE_SM120.md) · [混合批设计](docs/DESIGN_UNIFIED_MIXED_BATCH.md) · [运维手册](docs/PRODUCTION_RUNBOOK.md) | 引擎显存布局、模型结构、混合批处理、执行图固化、快速回滚、缓存策略与部署告警 |
| [CMakePresets.json](CMakePresets.json) · [pyproject.toml](pyproject.toml) · [Dockerfile](ops/Dockerfile) | 标准化 CMake 预设（`release` / `release-ninja-ccache` / `cpu-only`）、Python SDK 打包配置与多阶段 SM120 生产镜像 |
| [Python 客户端](python/q4engine_client/) · [快速示例](examples/q4_sdk_quickstart.py) · [客户端测试](tests/test_prod_client_sdk.py) | 零依赖标准库客户端、自检示例与离线单元测试 |
| [Compose 部署](ops/docker-compose.prod.yml) · [告警规则](ops/prometheus_alerts.yml) · [Grafana 面板](ops/grafana_q4engine_dashboard.json) · [systemd 模板](ops/q4-serve.service) | 37 条 Prometheus 告警、49 个 Grafana 面板、服务托管与容器编排配置 |
| [统一验证入口](scripts/verify.sh) · [CPU 内存/线程检查](scripts/run_ci_sanitizers.sh) · [GPU 离线/运行检查](scripts/run_gpu_sanitizers.sh) · [编译并发限流](scripts/limit_cuda_compile.sh) · [共享锁工具](scripts/q4_locks.sh) | 0 显存必过检查、ASan/TSan、离线指令红线核查、`nvcc` 双槽限流（支持 `ccache` 命中免排队）与构建/GPU 锁 |
| [在线压力测试](scripts/prod_soak_test.py) · [自动健康检查脚本](scripts/health_watchdog.sh) · [对照压力测试](scripts/vllm_parity_bench.py) · [凭证探测](scripts/probe_credentials.py) · [共享脚本工具](scripts/_common.py) | 全流程压力测试、日常巡检、参考服务对比、凭证探测与脚本公共工具 |

## 精度底线与防卡死规则

- **精度底线**：官方权重只读；Qwen4 路由专家保持原生 **FP8 E4M3 + 原始 FP32 `128×128` 缩放系数**（严禁改用 8 位纯指数缩放格式）；gpt-oss-120b 路由专家保持原生 **MXFP4**（OCP FP4 E2M1 + UE8M0 32 元素块缩放），注意力（含 `attn_sinks`）、路由与主输出头保持 BF16/FP32 并严格使用 FP32 累加；稠密计算与主输出头保持 **BF16 存储 + 严格 FP32 累加**；GDN 递归状态保持 **FP32**；Qwen4 稀疏注意力保持 **NVFP4 主缓存 + FP8 索引缓存**（每步选前 512 块，压缩比 4）与完整 **1,048,576 token** 上下文；Hy4.1 保持 IndexPool 稀疏 MLA（压缩比 4，选前 512 组）与原生 16 位 BF16 mmap Engram 查表；轻量化输出头仅用于投机解码草稿提议，最终校验始终使用主输出头和无损拒绝采样。
- **防内存耗尽与卡死规则**：单次编译并发上限 **`-j4`**，同时运行的 CUDA 编译最多 **2 个**；禁止并行运行 `ncu` / `compute-sanitizer`，GPU 运行时检查必须用 `flock /tmp/q4_gpu.lock` 串行执行；仅在确认 GPU 空闲的独占窗口内执行会占用显存或创建 CUDA 上下文的程序。

## 开源协作与许可证

- 贡献指南：[CONTRIBUTING.md](CONTRIBUTING.md)
- 安全问题报告：[SECURITY.md](SECURITY.md)
- 行为准则：[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- 开源协议：Q4Engine 代码采用 [MIT 许可证](LICENSE)。外部依赖和模型文件另有[第三方许可说明](THIRD_PARTY_NOTICES.md)。
