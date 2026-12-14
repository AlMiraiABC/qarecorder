# apps/server

服务端主服务。技术栈决策见 [001 服务端技术栈](../../docs/decisions/001-backend-stack.md)。

## 结构

```
apps/server/
├── pyproject.toml          依赖、ruff、mypy、pytest 配置
├── dev_local.py            零外部依赖的演示入口（内存仓储 + 真模型）
├── collect_pred.py         把服务端转写导出成 evaluate.py 的输入
├── evaluate_search.py      M3 检索问答集与召回跑分
├── eval/qa.jsonl           50 条检索问答基线
├── src/qarecorder/
│   ├── main.py             应用工厂与 Resources 容器
│   ├── config.py           环境变量配置
│   ├── worker.py           转写 worker（PG SKIP LOCKED 取任务）
│   ├── purge.py            跨库清理 worker
│   ├── actions.py          待确认动作执行器
│   ├── export.py           导出产物生成（zip: srt/vtt/txt/json + 音频）
│   ├── api/
│   │   ├── errors.py       RFC 7807 problem+json
│   │   ├── deps.py         Bearer 鉴权
│   │   ├── health.py       /healthz、/v1/me
│   │   ├── audio.py        音频源与分片上传
│   │   ├── transcript.py   转写列表、PATCH、playback、波形
│   │   ├── search.py       语义检索
│   │   ├── deletion.py     按范围删除
│   │   ├── jobs.py         导出任务与下载
│   │   ├── terminology.py  术语表
│   │   ├── tags.py         时间点标签
│   │   ├── speakers.py     说话人与合并
│   │   ├── chat.py         会话与 SSE 消息流
│   │   └── actions.py      提议的确认与取消
│   ├── audio/              解码、VAD、分段、波形
│   ├── transcribe/         切句、ASR、管线
│   ├── retrieval/          embedding、向量索引、检索、时间意图
│   ├── generation/         答案生成（抽取式 / OpenAI 兼容）+ 引用强制
│   ├── speaker/            声纹聚类算法
│   ├── repositories/       RDB 仓储（PG + 内存两套实现）
│   └── storage/            对象存储（S3 + 内存两套实现）
└── tests/
```

## OpenAPI 文档

API 以 FastAPI 路由和模型为唯一来源。安装开发依赖后，在本目录执行：

```powershell
uv sync --frozen --extra onnx --extra dev
uv run --frozen --extra onnx --extra dev python export_openapi.py
# 可选：导出到其他位置
uv run --frozen --extra onnx --extra dev python export_openapi.py --output openapi.local.yaml
```

默认更新 [api/openapi.yaml](../../api/openapi.yaml)，无需启动应用生命周期、数据库或模型，不要手工修改该生成文件。CI 会重新导出并检查差异，单元测试比较完整规范。接口修改后应一起提交导出结果。

服务运行时，`/openapi.json` 提供同源规范，`/docs` 为 Swagger UI，`/redoc` 为 ReDoc。不再依赖 Node.js / Bun 或预生成 TypeScript 类型。生成器不会自动补全代码中未声明的响应和协议细节，参见 [客户端接入指南](../../api/CLIENT.md)。

## 推理依赖（四选一）

无 extra 的基线不安装 Torch、ORT、Qwen ASR、Silero 或文本模型依赖，不是完整的转写环境。
CPU 默认支持路线请显式选择 `--extra onnx`；`dev` 可与任一推理 extra 组合：

| extra | PyTorch 2.9.1 来源 | ONNX Runtime | 用途 |
| --- | --- | --- | --- |
| `pytorch-cuda` | 官方 cu128 index | CPU `>=1.32,<1.33` | NVIDIA PyTorch ASR，VAD / embedding 用 CPU ORT |
| `onnx` | 官方 CPU index | CPU `>=1.32,<1.33` | CPU 推理，保留 CPU Torch 预处理 / 对齐 |
| `onnx-openvino` | 官方 CPU index | CPU `>=1.32,<1.33` + Plugin EP `1.8.1` | Windows x64 Intel 实验路径 |
| `onnx-cuda` | 官方 cu128 index | GPU `>=1.26,<1.27` | 保留已使用的 Torch 2.9.1 cu128 / ORT 1.26 配对及 DLL 预加载 |

四个 extra 通过 `tool.uv.conflicts` 两两互斥，不能 `--all-extras`；切换时用 `uv sync` 精确同步，
不要用 `uv pip install` 叠加不同 ORT 发行包（它们覆盖同名 `onnxruntime` 模块）。
GPU ORT 本身也提供 CPU EP，`onnx-cuda` 不另装 CPU ORT。
VAD 使用 `silero-vad-lite==0.4.0`，自带 CPU ONNX Runtime 和模型，不依赖 Torch。
默认使用 Lite 自带模型；可通过 `VAD_ONNX_PATH=/absolute/path/silero_vad.onnx`
或 `Settings(vad_onnx_path=...)` 指定兼容的逐帧模型（不支持 `silero_vad_16k_sequence.onnx`）。
自定义路径在首次检测时加载，文件缺失或模型不兼容会报错，不自动回退。
更换模型可能改变检测结果；需保持旧行为时应显式指定原模型文件。
Qwen ASR 0.0.6 及其传递依赖不会额外拉入 CPU ORT。Torch 均通过 extra-specific 官方显式 index 选择，
避免 Linux 默认隐式安装 CUDA。CUDA extra 仅用于有匹配轮子和驱动的 Windows/Linux NVIDIA 环境，不支持 macOS。
OpenVINO 插件仅在 Windows AMD64 安装；上游虽发布 Linux x86_64 manylinux_2_28 轮子，
尚未验证其运行时兼容性，因此本配置不扩大 Linux 插件支持范围。
配置依据：[uv 官方 PyTorch extras / conflicts 指南](https://docs.astral.sh/uv/guides/integration/pytorch/#configuring-accelerators-with-optional-dependencies)。

extra **只选择依赖，不设置运行参数**：`ASR_BACKEND` 仍默认 `pytorch`、设备仍默认 CPU，
选择 `onnx` extra 也可运行 CPU PyTorch；要启用 ONNX 请显式设置 `ASR_BACKEND=onnx`、本地模型路径和 EP，
对齐后端由 `ASR_ALIGNER_BACKEND` 独立选择。模型验收边界不因依赖解析成功而改变。
每次 `uv run` 都显式携带相同的推理 extra（测试还需 `--extra dev`），避免后续同步丢失依赖。

## 本地运行

```bash
cd apps/server
uv sync --frozen --extra onnx --extra dev
uv run --frozen --extra onnx --extra dev pytest  # 全部用例，无需 Docker
uv run --frozen --extra onnx uvicorn qarecorder.main:app --reload
```

### 不依赖任何服务的演示

```bash
uv run --frozen --extra onnx python dev_local.py
```

用内存仓储与内存对象存储 + 真实 ASR 起服务，不连 PostgreSQL / MinIO。数据在进程退出后清空。
然后用浏览器打开下面任一页面：

| 页面 | 用途 |
| --- | --- |
| [dev-console.html](../../tools/dev-console.html) | 上传音频、看转写、点击回放 |
| [timeline.html](../../tools/timeline.html) | 波形 + 按小时分组、播放跟随高亮、就地改错字 |
| [tools/search.html](../../tools/search.html) | 语义检索：问一句话，找到原话并直接播放 |
| [library.html](../../tools/library.html) | 库管理：删除范围预览（dryRun）、导出下载、标签 |
| [speakers.html](../../tools/speakers.html) | 说话人：建档、改名转正、合并、看声纹样本 |
| [annotate.html](../../tools/annotate.html) | 逐句校对、标说话人、导出 `golden.jsonl` 给评测用 |

### 本地 ONNX 文本向量（可选，默认关闭）

三个入口（正式、`dev_local.py`、`dev_pg.py`）默认 `EMBEDDING_MODEL=`，不加载文本模型，
`/v1/search` 沿用 501「检索未启用」。聊天沿用缺少检索服务时的降级行为。
当前未选模型，无需迁移历史向量。适配器仅加载本地文件，不访问模型仓库或下载缓存。
配置模板见 [infra/.env.example](../../infra/.env.example)；启动服务时需将变量放入进程环境
或当前工作目录 `.env`（不会自动读取 `infra/.env`）。

启用必须同时提供：`EMBEDDING_MODEL`（不可变模型/权重修订标识）、`EMBEDDING_ONNX_PATH`、
`EMBEDDING_TOKENIZER_PATH`（tokenizers 的完整 `tokenizer.json`）、`EMBEDDING_DIM`、
`EMBEDDING_OUTPUT_NAME`、`EMBEDDING_POOLING`、`EMBEDDING_NORMALIZE`、`EMBEDDING_MAX_LENGTH`、
`EMBEDDING_PAD_ID`、`EMBEDDING_PAD_TOKEN`、`EMBEDDING_ADD_SPECIAL_TOKENS`。
不能只填模型名，也不能凭名称猜测这些参数。缺少配置或本地文件会明确报错。

- 输入仅支持二维 int32/int64 `input_ids`、可选 `attention_mask` / `token_type_ids`；其他输入不支持。
- `cls`：显式取 `[batch, sequence, dim]` 的第一个有效位置（要求位置 0 非 padding）；
  `mean`：按 tokenizer attention mask 对全部有效 token（包括 special tokens）求均值；
  `pooled`：图已输出 `[batch, dim]`，不再池化。不支持猜测多输出、last-token 或自定义指令池化。
- 输出名称必须精确匹配，浮点类型、维度、批/序列 shape 与有限值均校验；可选 L2 归一化拒绝零范数。
- tokenizer 截断长度、padding ID/token 和是否加 special tokens 均须依据实际导出契约配置。
  仅支持右侧 padding，CLS 仅适用于首位置有效的契约。
- `EMBEDDING_QUERY_PREFIX` 默认空，仅添加到查询；文档不加前缀。
  `EMBEDDING_BATCH_SIZE` 默认 32。仅支持适配该动态批/序列形状的图，固定形状不匹配会报错。
- Embedding 固定 `CPUExecutionProvider`，不继承 ASR/OpenVINO 配置。
  图、tokenizer 与推理契约摘要参与 `model_id`，保留索引身份不匹配拒绝机制与用户隔离。
  外部权重需随图预置，改动时必须更新 `EMBEDDING_MODEL` 修订标识；运行时不要替换模型文件。
  更换模型/契约需重建索引，Qdrant 集合维度必须匹配 `EMBEDDING_DIM`。

适配器尚未用实际模型验收；不能将历史小样本分数视为当前实现的验证结果。

### NVIDIA GPU 转写（Windows）

正式 STT 为 `Qwen/Qwen3-ASR-1.7B`，默认 CPU / float32；GPU 推荐 float16。
时间戳由 `Qwen/Qwen3-ForcedAligner-0.6B` 在 CPU 上计算，给 ASR 预留显存。
三个入口均读取 `ASR_MODEL`、`ASR_ALIGNER_MODEL`、`ASR_DEVICE`、`ASR_COMPUTE_TYPE`。
NVIDIA PyTorch 部署选择 `pytorch-cuda`，并安装兼容 CUDA 12.8 的驱动：

```powershell
uv sync --frozen --extra pytorch-cuda --extra dev
$env:ASR_DEVICE = "cuda:0"
$env:ASR_COMPUTE_TYPE = "float16"
uv run --frozen --extra pytorch-cuda --extra dev python dev_pg.py
# 内存演示也可用：uv run --frozen --extra pytorch-cuda python dev_local.py
```

也可在本目录未提交的 `.env` 中保存 `ASR_DEVICE=cuda`、`ASR_COMPUTE_TYPE=float16`，
重启服务生效。首次运行需要下载 ASR 与强制对齐两个模型，也可通过模型配置指定本地目录。
模型配置应使用 Qwen 模型 ID 或本地目录；计算类型使用适配设备的 `float32` / `float16`。
GPU 加速仅针对 ASR，不代表检索向量模型、VAD 或强制对齐也使用 GPU。
CUDA 初始化或推理失败会保留错误，不会静默切回 CPU。

### ONNX ASR（跨硬件实验后端）

三个入口均支持 `ASR_BACKEND=onnx`。默认仍为 `pytorch`，以免尚未验收的后端改变已有部署。
默认 ForcedAligner 仍单独在 CPU 上使用 PyTorch，不加载 PyTorch ASR 权重。
对齐后端可独立切换为 ONNX（见下文），预处理仍复用 qwen_asr 的 CPU torch 张量，不能移除 PyTorch，
也不代表完整语音链路已运行在 NPU 上。

使用 [andrewleech 的 1.7B 导出](https://huggingface.co/andrewleech/qwen3-asr-1.7b-onnx)，
下载修订固定为 `df916193ac67e59347769891a21e10d81d12acdd`。一个目录必须同时包含：

- `encoder.onnx`、`decoder_init.onnx`、`decoder_step.onnx`；分别负责编码、prefill、携带 KV cache 的逐 token 解码。
- `decoder_weights.data`（两个 decoder 引用的外部权重）。
- `embed_tokens.bin`、`config.json`、`tokenizer.json`、`preprocessor_config.json`。

`ASR_ONNX_QUANTIZATION=int4` 时，三个 ONNX 文件使用 `.int4.onnx` 后缀，外部权重为
`decoder_weights.int4.data`；其他文件不变。encoder 的 `.int4` 文件名不代表其权重已量化。
只选择一个完整变体，不要混用 FP32 与 int4 的图和权重，也不要下载整个仓库中的重复压缩包。

```powershell
$env:ASR_BACKEND = "onnx"
$env:ASR_ONNX_DIR = "E:\Models\qwen3-asr-1.7b-onnx"
$env:ASR_ONNX_QUANTIZATION = "fp32"
$env:ASR_ONNX_PROVIDERS = '["CPUExecutionProvider"]'
uv run --frozen --extra onnx python dev_local.py
```

没有本地目录时，可清空 `ASR_ONNX_DIR` 并显式设置 `ASR_ONNX_DOWNLOAD=true`，
首次推理只下载固定修订中所选变体的必需文件。模型仍有数 GB，默认不会自动下载。
`ASR_ONNX_MAX_NEW_TOKENS` 默认 1024；达到上限但没有 EOS 时任务失败，不保存截断文本。

#### Execution Provider 配置

`ASR_ONNX_PROVIDERS` 为有序 JSON 数组，三个 session 都使用同一组 EP 和选项。
`ASR_ONNX_PROVIDER_OPTIONS` 为按 EP 名称索引的 JSON 对象，例如 CUDA：

```powershell
$env:ASR_ONNX_PROVIDERS = '["CUDAExecutionProvider","CPUExecutionProvider"]'
$env:ASR_ONNX_PROVIDER_OPTIONS = '{"CUDAExecutionProvider":{"device_id":"0"}}'
```

| 硬件 | 可配置 EP | 注意 |
| --- | --- | --- |
| CPU | `CPUExecutionProvider` | 仓库默认运行时支持；真实小型图测试覆盖 |
| NVIDIA | `CUDAExecutionProvider` | 需匹配的 ORT GPU 包、CUDA、cuDNN；cuDNN 不是独立 EP |
| Intel CPU / GPU / NPU | `OpenVINOExecutionProvider` | 需相应运行时；例如选项 `{"OpenVINOExecutionProvider":{"device_type":"GPU"}}`；NPU 算子和动态形状支持需单独验证 |
| AMD | `ROCMExecutionProvider` / `MIGraphXExecutionProvider` | 取决于操作系统、驱动和 ORT 构建；ROCm EP 已在上游弃用，不保证新版本仍提供 |
| Windows GPU | `DmlExecutionProvider` | 需对应运行时；后端自动关闭 memory pattern 并使用顺序执行；不能据此宣称此模型在所有 GPU 上正确运行 |

运行环境必须实际提供所选 EP；缺失、初始化失败、session 更换 provider 都会明确报错。
仅显式列出 `CPUExecutionProvider` 才允许 CPU 算子回退；不列出时禁用 CPU 回退，
不支持的图将失败，而不是静默伪装成硬件加速。EP 初始化成功也不证明所有计算均在加速器执行。

CPU 路线选择 `--extra onnx`；Intel 插件路线选择 `--extra onnx-openvino`，
Windows x64 安装 `onnxruntime-ep-openvino==1.8.1` 与 CPU ORT 共存。
NVIDIA ONNX 路线的每条 `uv sync` / `uv run` 命令改用 `--extra onnx-cuda`，
再显式设置上面的 CUDA EP；该路线仅安装 GPU ORT，沿用 Torch cu128 的 CUDA DLL 预加载。
不要叠加安装 `onnxruntime`、`onnxruntime-gpu`、`onnxruntime-openvino` 或 `onnxruntime-directml`。
本地 ONNX 文本向量适配器、音频预处理和 Silero VAD 保持 CPU；仅显式配置的 ASR / ForcedAligner session 使用加速 EP。

#### Intel Core Ultra 核显 / NPU（实验性，未实机推理验收）

本机硬件查询为 Core Ultra 5 225H、Arc 130T 核显，另有状态正常的 Intel AI Boost（NPU）。
这里的 NPU 不是 Google TPU。核显/NPU 使用共享系统内存，不能把显示的显存容量视为独立显存。
需安装与 OpenVINO 兼容的 Intel 显卡及 NPU 驱动；设备管理器状态正常不等于模型可执行。
上游资料：[ORT OpenVINO EP](https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html)、
[Plugin EP 接入](https://github.com/onnxruntime/onnxruntime-ep-openvino/blob/main/docs/QuickStart.md)。

先 `uv sync --frozen --extra onnx-openvino`，启动时也用
`uv run --frozen --extra onnx-openvino python dev_local.py`（持久入口额外加 `--extra dev`）。
选择 OpenVINO 时，后端按需注册插件、枚举设备并通过 ORT 的设备 API 绑定 GPU 或 NPU。
不修改全局默认后端，避免影响现有部署及触发隐式模型下载；以下配置需在后续手动启用。
可保存在本目录未提交的 `.env` 中（目录替换为完整本地制品目录）：

```dotenv
ASR_BACKEND=onnx
ASR_ONNX_DIR=D:\Models\qwen3-asr-1.7b-onnx
ASR_ONNX_DOWNLOAD=false
ASR_ONNX_QUANTIZATION=fp32
ASR_ONNX_PROVIDERS=["OpenVINOExecutionProvider","CPUExecutionProvider"]
ASR_ONNX_PROVIDER_OPTIONS={"OpenVINOExecutionProvider":{"device_type":"GPU"}}
ASR_ALIGNER_BACKEND=onnx
ASR_ALIGNER_ONNX_DIR=D:\Models\qwen3-forcedaligner-onnx-q4
ASR_ALIGNER_ONNX_DOWNLOAD=false
ASR_ALIGNER_ONNX_QUANTIZATION=q4
ASR_ALIGNER_ONNX_PROVIDERS=["OpenVINOExecutionProvider","CPUExecutionProvider"]
ASR_ALIGNER_ONNX_PROVIDER_OPTIONS={"OpenVINOExecutionProvider":{"device_type":"GPU"}}
```

ASR 使用上文固定修订的 1.7B split ONNX 导出，对齐器使用下文固定修订的 q4 导出；
目录名可自定，但文件布局和模型契约必须一致，不代表任意同名 ONNX 导出均兼容。
两个 `device_type` 可分别改为 `NPU`；默认建议先评估核显，再单独验收 NPU。
显式列出的 CPU EP 允许不支持的节点在 CPU 上执行，不保证整个模型使用核显/NPU。
需要严格拒绝 CPU 节点时，移除对应 providers 数组中的 `CPUExecutionProvider`。
插件、设备或编译不可用会失败，不会静默切换整个 session。

**可行性边界：** 核显具有 OpenVINO 加速路径；NPU 也有驱动/运行时路径，但可变音频长度、
动态 KV cache 和 q4 `MatMulNBits` 是否受支持须以完整图编译及 profiling 为准。
ASR int4 同样需独立验证，不能因 CPU/CUDA 可用便认定 OpenVINO GPU/NPU 可用。
本次仅进行依赖解析和静态检查，不安装项目依赖、不运行服务、测试或模型；不承诺速度、
实时性、q4 兼容性或完整 NPU 覆盖。历史 CUDA 实测不是本机验证结果。

当前验证包括真实 ONNX Runtime 执行的小型 encoder/prefill/step 图、预处理与 PyTorch 导出参考的数值对比，
以及 RTX 4050 6 GB 上完整 1.7B int4 + ForcedAligner 0.6B q4 的五分钟真实录音测试。
四个 session 的 profiling 均确认执行 CUDA 节点；部分算子仍在显式允许的 CPU EP 上执行。
CUDA 推理结束后收缩当前设备的 arena，防止四个独立 session 保留峰值内存导致后续长窗口分配失败。
OpenVINO、AMD 尚未完成真实模型验收。
int4 的 `MatMulNBits` 等算子在不同 EP 上支持不同；格式可移植不等于所有硬件直接可用。

### ONNX ForcedAligner（独立选择）

`ASR_ALIGNER_BACKEND` 默认 `pytorch`，保留 `ASR_ALIGNER_MODEL` 和原有 CPU float32 行为。
设为 `onnx` 时，ONNX ASR 和 PyTorch ASR 都可使用项目内适配器
`qarecorder.transcribe.aligner_onnx.Qwen3OnnxForcedAligner`。PyTorch ASR 保留上游分块与时间偏移处理，
仅替换其对齐器；不会额外加载 PyTorch 对齐权重，也不会修改 site-packages 或静默回退。

```powershell
$env:ASR_ALIGNER_BACKEND = "onnx"
$env:ASR_ALIGNER_ONNX_DIR = "E:\Models\qwen3-forced-aligner-onnx"
$env:ASR_ALIGNER_ONNX_QUANTIZATION = "q4" # 或 fp32
$env:ASR_ALIGNER_ONNX_PROVIDERS = '["CPUExecutionProvider"]'
$env:ASR_ALIGNER_ONNX_PROVIDER_OPTIONS = '{}'
```

模型 `ASR_ALIGNER_ONNX_MODEL` 默认且目前仅支持
`valoomba/Qwen3-ForcedAligner-0.6B-ONNX`，下载修订固定为
`261c9ed100c1b18a4a1fbc488e05625dc9a4ae5c`。本地目录保留仓库结构：

- fp32：`onnx/model.onnx` + `onnx/model.onnx_data`。
- q4：`onnx/model_q4.onnx`（无外部权重文件）。
- 两者共享根目录 `config.json`、`preprocessor_config.json`、`tokenizer_config.json`、
  `tokenizer.json`、`special_tokens_map.json`、`added_tokens.json`、`vocab.json`、`merges.txt`、`chat_template.jinja`。

无本地目录时，需显式设置 `ASR_ALIGNER_ONNX_DOWNLOAD=true`，首次使用才下载固定修订所选变体。
已有目录不会触发下载；缺失制品、不可用 EP 或推理错误直接失败。EP 的顺序、options、CPU fallback 和
DirectML 约束与 ASR 相同，但使用独立配置，允许两个模型使用不同设备。q4 的 MatMulNBits 支持须按 EP 实测。

适配器复用已安装 qwen_asr 0.0.6 的音频规范化、processor、文本编码及时间戳解析，仅模型前向走 ORT；
不使用模型 README 中当前安装版本不支持的 `backend="onnx"` 参数，也不执行远程模型代码。
可直接调用 `Qwen3OnnxForcedAligner(model_dir=..., quantization="fp32").align(audio=(pcm, 16000), text=..., language="Chinese")`，
返回与上游一致的结果（秒），产品层继续转换为毫秒。聚焦测试分别执行 fp32/q4 文件选择的小型真 ORT 图，
并复用上游时间戳解析；这不等于完整模型质量或各硬件验收，真实制品验证须单独运行。

#### CUDA 离线缓存配置与实测

`hf download` 已有缓存无需再次下载：将两个 `*_DIR` 指向缓存的 **snapshot 修订目录**，
而非 `models--组织--仓库` 根目录，保留两个 `*_DOWNLOAD=false`。本目录 `.env` 示例：

```dotenv
ASR_BACKEND=onnx
ASR_ONNX_DIR=C:\Users\YOUR_USER\.cache\huggingface\hub\models--andrewleech--qwen3-asr-1.7b-onnx\snapshots\df916193ac67e59347769891a21e10d81d12acdd
ASR_ONNX_DOWNLOAD=false
ASR_ONNX_QUANTIZATION=int4
ASR_ONNX_PROVIDERS=["CUDAExecutionProvider","CPUExecutionProvider"]
ASR_ONNX_PROVIDER_OPTIONS={"CUDAExecutionProvider":{"device_id":"0","arena_extend_strategy":"kSameAsRequested","cudnn_conv_algo_search":"HEURISTIC","cudnn_conv_use_max_workspace":"0"}}
ASR_ALIGNER_BACKEND=onnx
ASR_ALIGNER_ONNX_DIR=C:\Users\YOUR_USER\.cache\huggingface\hub\models--valoomba--Qwen3-ForcedAligner-0.6B-ONNX\snapshots\261c9ed100c1b18a4a1fbc488e05625dc9a4ae5c
ASR_ALIGNER_ONNX_DOWNLOAD=false
ASR_ALIGNER_ONNX_QUANTIZATION=q4
ASR_ALIGNER_ONNX_PROVIDERS=["CUDAExecutionProvider","CPUExecutionProvider"]
ASR_ALIGNER_ONNX_PROVIDER_OPTIONS={"CUDAExecutionProvider":{"device_id":"0","arena_extend_strategy":"kSameAsRequested","cudnn_conv_algo_search":"HEURISTIC","cudnn_conv_use_max_workspace":"0"}}
```

2026-12-02，`segmented_2.wav` 前 300 秒，人工校对文本归一化后 894 字：

| 结果 | CER | 编辑错误数 | 转写条数 | 耗时 |
| --- | --- | --- | --- | --- |
| 历史 PyTorch CUDA float16，CPU ForcedAligner | 9.73% | 87 | 87 | 155.11 s |
| ONNX CUDA int4，ONNX CUDA q4 ForcedAligner | 9.96% | 89 | 85 | 136.36 s（不含加载 31.92 s） |

本次为 46 个 VAD 窗口，最终实现未开启 profiling 的完整复跑成功；profiling 独立运行耗时 180.10 s，
decoder_step 的事件数达到上限，因此 profiling 计数不是完整性能统计。
**历史 PCM SHA256 为 `a5a506cb…`，本次为 `50b6d614…`，输入不完全一致，且历史计时边界未复核，
不能据此断言量化质量损失或严格加速比。** ONNX 相对历史文本有 17 次归一化字符编辑差异。
本地产物位于 `.devdata/asr-eval/segmented_2-first5-onnx-cuda/` 的 `prediction.json`、`comparison.json`，
保留输入哈希与四个 session 的 CUDA/CPU 节点执行计数；音频与转写不提交到仓库。

### Windows ONNX 本地启动

在仓库根目录运行：

```powershell
.\apps\server\start.ps1            # 内存模式
.\apps\server\start.ps1 -Mode pg   # 持久化开发模式
```

脚本在启动 Python 前设置进程环境变量 `HF_HOME=D:\files\huggingface`，并切换到
服务端目录，让 `Settings` 从该目录的 `.env` 读取配置；退出后恢复原工作目录。
需要已安装 uv 和对应运行依赖，并且系统执行策略允许运行 PowerShell 脚本；
若执行策略禁止脚本，需先按本机管理规范获得许可，不应绕过策略。
此路径为本机缓存位置，其他机器需修改脚本。
`.env` 是忽略提交的本地配置，切换工作树时需单独准备，不会随脚本一起复制。

ASR 与 ForcedAligner 使用 ONNX 时，分别设置 `ASR_BACKEND=onnx`、
`ASR_ALIGNER_BACKEND=onnx`，将各自的 `*_ONNX_DIR` 指向缓存 snapshot 目录，
并设 `*_ONNX_DOWNLOAD=false`。Intel GPU 的两个 `*_ONNX_PROVIDERS` 均设为
`["OpenVINOExecutionProvider","CPUExecutionProvider"]`，两个 `*_ONNX_PROVIDER_OPTIONS`
均设为 `{"OpenVINOExecutionProvider":{"device_type":"GPU"}}`。
本机配置选择 `ASR_ONNX_QUANTIZATION=fp32` 和 `ASR_ALIGNER_ONNX_QUANTIZATION=fp32`。
运行环境必须实际提供 OpenVINO provider 和可用的 Intel GPU 驱动；配置本身不会安装它们，
仅有 CPU provider 的环境无法使用该配置，不能把配置加载成功当作 GPU 推理验收。
`HF_HOME` 不能只写进 `.env`：`Settings` 不会将额外字段导出到进程环境。

### 转写中断恢复

worker 处理任务时持有 PostgreSQL 任务级会话锁。连接断开后锁自动释放，
其他 worker 会重新领取遗留的 `running` 任务；活跃任务不会被重复领取。
恢复仍受重试上限约束，转写按整音频源事务覆盖写入，不会累积重复文本。
正常停止时会等待后台推理与写入结束后再释放任务锁。

每个并行 worker 占用一个长连接，连接池需要额外预留查询与写入连接。

## 测试分层

| 层 | 依赖 | 说明 |
| --- | --- | --- |
| 单元 | 无 | 路由走内存仓储与内存存储，覆盖状态机与校验 |
| 集成 | moto + pgserver | 假 S3 走真实 boto3，嵌入式 PostgreSQL 16 跑真实迁移 |

集成测试用 `-m integration` 单独跑。两者都不需要 Docker：moto 是 Python 进程，pgserver 自带 PostgreSQL 二进制。

## 约定

- 配置全部走环境变量，命名与 `infra/.env.example` 一致
- 错误统一 `application/problem+json`，不返回 FastAPI 默认的 `{"detail": ...}`
- `/healthz` 在依赖不可用时返回 `degraded` 但仍是 200：监控看 `dependencies` 字段
- 鉴权当前是固定 token，`require_user` 是唯一替换点
