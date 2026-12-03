# ASR Spike

一次性技术验证，不是产品代码。目的只有一个：**用真实数据回答「ASR 在多人对话上够不够准」**，因为整条产品链路都建立在这个假设上。

## 实验记录

- [YAMNet 声学上下文辅助 Qwen3-ASR 实验结果](./yamnet-context-results.md)：前五分钟音频的两版 prompt 对照、CER、提示复述案例及评测限制。两版均未优于空 context，尚未接入产品链路。

## 为什么先做这个

[执行计划](../../docs/plan.md) 里 M1 的验收线是 CER ≤ 15%、边界误差 P90 ≤ 200ms，这两个数字是按行业经验估的，没有实测。如果实际是 30%，受影响的不只是 M1：

- 时间戳不准 → 「每句可跳回原声」失效
- 转写错得多 → 引用无法解释原文
- 错字污染 → noun 归并、事实抽取、问答全线退化

所以先花 1–3 天拿到数据，再决定要不要按 4 周的 M1 投入。

## 单元测试约束

本目录的测试仅允许使用 Python 标准库 `unittest`，不得依赖 pytest 或其他第三方测试框架。
测试文件使用 `test_*.py` 命名，测试用例继承 `unittest.TestCase`；参数化场景使用 `subTest`，异常断言使用 `assertRaises`。

测试及其导入的模块必须在未安装第三方依赖的环境中运行，不得要求外部服务、GPU、模型下载或真实音频数据。
实验运行所需的 NumPy、TensorFlow 等依赖应在实际使用它们的函数中延迟导入，避免影响纯逻辑测试的收集与执行。

新增或修改测试后，必须通过 [CI 工作流](../../.github/workflows/ci.yml) 的 `validate` 作业。在仓库根目录执行相同检查：

```powershell
python -m unittest discover -s experiments\asr-spike -p "test_*.py" -v
```

可增加 `-S` 禁用第三方 site-packages，确认测试仅依赖标准库：

```powershell
python -S -m unittest discover -s experiments\asr-spike -p "test_*.py" -v
```

此约束仅适用于本目录，不改变服务端的 pytest 测试方式。

## 环境准备

`evaluate.py` 和 `mock` 后端只用标准库，零依赖可直接运行。实验后端保留 `mock` 和 `openai`；调用自建 OpenAI 兼容服务需要安装 `openai` extra。环境需要 Python 3.10+ 和 uv：

```bash
uv --version
```

Windows 控制台是 GBK 代码页，脚本已强制 UTF-8 输出；若终端仍显示乱码，先执行 `chcp 65001`。

### Intel 无独显电脑

`yamnet` extra 使用 `tensorflow-cpu`，在 CPU 上运行声学分类；`openai` extra 仅用于访问
显式配置的 OpenAI 兼容服务，不需要本机 GPU/NPU 依赖。`mock` / 评测仍不需要第三方依赖。
本项目不增加 OpenVINO：正式 ONNX ASR 1.7B 与 q4 ForcedAligner 的 Intel 核显/NPU
接入位于 [服务端](../../apps/server/README.md)。
历史 `yamnet_context.py` 的 Qwen 推理仍固定 CUDA，不能在无 NVIDIA 显卡的本机直接运行；
切换 TensorFlow 依赖不会改变该历史实验的推理设备，也不代表该实验已适配 Intel 加速。

## 快速开始（不装 ASR 依赖）

用 mock 后端造出带误差的预测，验证评测链路本身是否正确：

```bash
cd experiments/asr-spike

# 注入 10% 字符错误、120ms 边界抖动、3% 漏检
uv run python transcribe.py --backend mock --golden sample/golden.jsonl \
  --out sample/prediction.json --mock-cer 0.10 --mock-jitter-ms 120

uv run python evaluate.py --golden sample/golden.jsonl --pred sample/prediction.json
```

预期输出 `FAIL`：注入的误差超过了目标线，说明度量确实在起作用。

验证边界情况：

```bash
# 完美预测 → 应 PASS
uv run python transcribe.py --backend mock --golden sample/golden.jsonl \
  --out /tmp/perfect.json --mock-cer 0 --mock-jitter-ms 0 --mock-drop-rate 0 --mock-false-positives 0
uv run python evaluate.py --golden sample/golden.jsonl --pred /tmp/perfect.json

# 全部漏检 → CER 100%、覆盖 0%
uv run python transcribe.py --backend mock --golden sample/golden.jsonl \
  --out /tmp/empty.json --mock-drop-rate 1.0 --mock-false-positives 0
uv run python evaluate.py --golden sample/golden.jsonl --pred /tmp/empty.json
```

## 先验证管线（手头没有对话录音时）

如果暂时拿不到真实录音，可以用系统 TTS 造一段**带精确时间标注**的音频，用来确认 VAD 分段、时间戳对齐与评测链路是否工作。

⚠️ 合成语音过于干净，CER 会明显好于真实场景。**它只能证明代码对，不能用来判断质量**，结论不得用于产品决策。

Windows 上用系统中文语音逐句生成（PowerShell）：

```powershell
$dir = "tts-parts"; New-Item -ItemType Directory -Path $dir -Force | Out-Null
Add-Type -AssemblyName System.Speech
$texts = @(
  '我们下周把这个方案定下来吧',
  '可以，不过得先确认预算范围',
  '预算我这边初步估了三十万左右',
  '那就要走采购流程了'
)
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice('Microsoft Huihui Desktop')
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(
  16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
  [System.Speech.AudioFormat.AudioChannel]::Mono)
for ($i = 0; $i -lt $texts.Count; $i++) {
  $n = ($i + 1).ToString('0000')
  $s.SetOutputToWaveFile("$dir\seg_$n.wav", $fmt)
  $s.Speak($texts[$i])
  [System.IO.File]::WriteAllText("$dir\seg_$n.txt", $texts[$i], (New-Object System.Text.UTF8Encoding($false)))
}
$s.SetOutputToNull(); $s.Dispose()
```

再拼成一段并生成标注：

```bash
uv run python build_tts_sample.py --indir tts-parts \
  --out-audio sample/tts.wav --out-golden sample/tts_golden.jsonl
```

`startMs` / `endMs` 由各句实际时长累加得出，无需人工打轴。

## 跑真实模型

### 自建 OpenAI 兼容服务（如 vLLM 部署的 Qwen3-ASR）

```bash
uv sync --extra openai

uv run python transcribe.py --backend openai --audio meeting.wav \
  --api-base http://localhost:8000/v1 --api-key "$KEY" \
  --model Qwen3-ASR --chunk-seconds 30 \
  --out out/qwen3-asr.json
```

`openai` 后端的 `--model` 为必填项，填写服务实际提供的模型名，不使用默认模型。
按 `--chunk-seconds` 切块上传，时间戳会按块偏移累加还原。

### 多模型对比

通过自建兼容服务指定不同模型，分别生成候选预测文件后，在同一份独立标注上比较：

```bash
uv run python evaluate.py --golden golden.jsonl \
  --pred out/qwen3-asr.json out/qwen3-asr-candidate.json \
  --json-out out/compare.json
```

## 标注数据

`golden.jsonl` 一行一句，格式见 [M1](../../docs/plan/M1.md)：

```json
{"audio": "meeting.wav", "startMs": 12400, "endMs": 15890, "text": "我们下周把这个方案定下来吧", "speakerLabel": "spk0"}
```

要求：

- **至少 20 分钟**真实对话，双人或三人，最好包含一次会议室远场录音
- `startMs` / `endMs` 是相对音频文件起点的毫秒数，边界标到字的起止
- 不要用朗读稿或合成语音，那测不出真实场景的难度

标注 20 分钟大约需要 1–2 小时，是这次验证里最耗人力但最不能省的部分。

标注方式：先在 `apps/server` 下跑 `uv run python dev_local.py` 起服务、上传录音走一遍 ASR，再用浏览器打开 [tools/annotate.html](../../tools/annotate.html) 逐句校对——改错字、改 `startMs`/`endMs`、标 A/B 说话人，导出就是这里要的 `golden.jsonl`。从转写草稿改比从空白手写快数倍，也不容易把时码抄错。

导出时把「文件名」填成与预测文件 `audio` 字段一致（`evaluate.py` 按文件名 basename 匹配）。

同一原句包含多人时，在标注页点击「加前段」，填写每段的文字、说话人和起止时间。导出会给这些片段共同的 `sourceId`；评测按时间拼接同组文字，与该原句的预测比较一次，并只比较整体的外部起点。配对、漏检和边界指标按原句组统计，不测量组内的说话人切换点，也不能证明原始转写没有漏掉语音。拆句必须完整填写才能导出；不含 `sourceId` 的旧文件仍使用原有配对规则。

### 用服务端跑分（真实录音到手后的主路径）

标注完成后不必手工抄一遍转写结果，直接从运行中的服务导出：

```bash
# 在 apps/server 下
uv run python collect_pred.py --out pred/ --map 1=meeting.wav
cd ../../experiments/asr-spike
uv run python evaluate.py --golden golden.jsonl --pred ../../apps/server/pred/1.json
```

`--map` 把 audioSourceId 映射到标注里的文件名；不给的话用 `{id}.wav` 兜底，
与标注对不上时会被跳过并提示。

### 盲听纯文本 CER（不标时间）

如果要避免参考文本受 ASR 结果影响，可先只听音频，把实际听到的内容按顺序写入 UTF-8 纯文本文件；不要先查看预测，也不需要填写说话人或时间戳。预测 JSON 中的片段会按时间排序后拼接，零时长片段按其时间点纳入 CER（此模式不评估边界）：

```bash
# 从 experiments/asr-spike 目录运行；参考文件只写对应时间范围内的完整句子
uv run python evaluate.py --reference-text "C:\Users\HaoZh\QARecorder-eval-new\reference.txt" \
  --pred "C:\Users\HaoZh\QARecorder-eval-new\pred\1.json" --text-range-ms 0 300000
```

`--text-range-ms` 的范围为音频起点后的毫秒数；示例比较前 5 分钟。参考文本应包含范围内完整句子，预测则按与该时间窗重叠的整句纳入。纯文本模式只报告 CER，**不评估边界误差或覆盖率，不能据此判定 M1 全部验收通过**。单人盲听可避免参考文本来自 ASR，但不等同于多标注者复核。

若对话存在大量重叠发言，整段文本的先后顺序可能有歧义；应把结果视为文本质量估计，而不是完整的多人语音评测。

## 指标怎么读

| 指标 | 含义 | 目标 |
| --- | --- | --- |
| CER | 字错率，编辑距离 / 标注字数，含漏检惩罚 | ≤ 15% |
| 边界误差 P90 | 预测起点与标注起点偏差的 90 分位 | ≤ 200ms |
| 覆盖完整性 | 被正确切出的标注字符占比 | ≥ 95% |
| 漏检 / 误检 | 未匹配的标注句数 / 未匹配的预测句数 | 参考值 |

**漏检会被算成整句全错**，这是刻意的：漏掉一句话比把某个字听错严重得多，不能让「少输出」反而让 CER 好看。

匹配采用按时间重叠的一对一贪心。重叠为 0 的不配对，因此整段错位会被计成漏检 + 误检，而不是错字。

## 结论怎么写回文档

跑完把结果写到 [M1 §评测](../../docs/plan/M1.md)，并回答三个问题：

1. 用的什么模型、什么硬件、多少小时素材
2. CER 和边界误差实测多少，与目标差多少
3. 走哪条分支：达标 → 按 M1 开工；接近 → 调参数后重测；差距大 → 重新评估产品形态

## 注意

- **不要把真实工作录音上传到第三方 ASR 服务**。涉及他人对话内容，即使 spike 阶段也不可以。优先本地模型，或使用公开语料、自己录制的非敏感对话
- `out/` 下的预测文件不入库，见 `.gitignore`
