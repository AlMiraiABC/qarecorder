# YAMNet 声学上下文辅助 Qwen3-ASR 实验结果

## 结论与适用范围

2026-11-28 至 2026-11-29，对 `segmented_2.wav` 的前五分钟进行本地实验：

```text
Silero VAD → YAMNet 声音分类 → 声学背景 prompt → Qwen3-ASR
```

**两版声学背景 prompt 均未降低本样本的字符错误率（CER）。** 第一版英文 prompt 的 CER 为 9.84%，第二版简短中文 prompt 为 10.74%，空 context 对照为 9.73%。第二版还出现了模型将 prompt 原文输出为转写文字的现象。

当前不建议将这两版 prompt 接入默认转写链路。该结论仅针对本次样本与配置，不意味着 YAMNet 分类无效，也不意味着所有 ASR 上下文提示都无效。本实验不是生产功能验收，也不评估声音分类准确率。

## 样本与参考答案

- 音频：仓库根目录的 `segmented_2.wav`，仅读取 0～300000 ms；16 kHz、单声道、PCM16 WAV。
- 参考：仓库根目录的 `human-review-draft.json`，选择 `originalAudio = segmented_2.wav`、`clipStartOffsetMs = 0`、`clipEndOffsetMs = 300000` 的 51 条记录。
- 51 条记录均为 `reviewed = true`；按局部时间排序，拼接 `correctedText`。不使用 `teacherText`，不评估后续十分钟。
- 参考文件 SHA-256：`2f830d07ac58e6eba51dc8390d74df02160cf1d52d72340b903ef6d921b3f216`。
- 参考文本归一化后为 894 字符。归一化沿用 [evaluate.py](./evaluate.py)：Unicode NFC、忽略空白及标点/分隔符/符号类别、转小写；随后计算全文 Levenshtein 编辑距离。
- CER = 编辑距离 ÷ 参考字符数，越低越好；不将 `1 − CER` 表述为逐字分类准确率。

人工参考仅在转写完成后用于评测，未用于提取人名、术语或生成 prompt。音频在本机处理，未上传；首次分类下载了 YAMNet 模型。

## 实验配置

实验入口为 [yamnet_context.py](./yamnet_context.py)，与产品代码分离。

| 环节 | 配置 |
| --- | --- |
| 输入 PCM | 读取前 4800000 个 PCM16 样本，转 float32 并除以 32768 |
| Silero VAD | threshold = 0.5，min_silence_ms = 500 |
| 区间整理 | 默认参数：短段过滤 250 ms、邻近段合并阈值 500 ms、前后各扩展 200 ms、最长段 30000 ms |
| 最终窗口 | 46 个；本次三个实验组复用相同 PCM 与窗口 |
| YAMNet | `https://tfhub.dev/google/yamnet/1?tf-hub-format=compressed`，TensorFlow 本地 CPU 推理 |
| 声音标签筛选 | 每个窗口内帧分数取均值，取前五类，再保留分数 ≥ 0.2 的类别；分数不作为校准后的置信概率 |
| Qwen | `Qwen/Qwen3-ASR-1.7B`，CUDA FP16，中文，单段推理，max_new_tokens = 1024，torch seed = 0 |
| 强制对齐 | `Qwen/Qwen3-ForcedAligner-0.6B`，CPU float32 |
| context 注入 | 通过 Qwen SDK 的 `context` 参数传入 |

实际达到标签筛选阈值的类别只有 `Speech` 和 `Music`。YAMNet 不决定是否删除窗口；所有 VAD 窗口均送入 ASR。

实验输出保留每个 VAD 窗口的原始转写文字；预测 JSON 的起止时间标记为 `timestampKind = vad-window`，不是句级或词级时间戳。本报告仅比较全文 CER，不据此比较对齐边界质量。

### 第一版：英文声学描述与转写指令

按标签拼接：

```text
Acoustic context (automatic estimates, may be inaccurate): Speech, Music. Transcribe the audible speech faithfully; do not include sound event descriptions.
```

没有达到阈值的标签时使用空 context；只有一个合格标签时仅包含该标签。42 个窗口包含 `Speech`，13 个包含 `Music`，两类可同时出现。

### 第二版：简短中文声学背景

去掉英文转写指令，按合格标签生成：

| prompt | 窗口数 |
| --- | ---: |
| `音频背景：有人说话。` | 33 |
| `音频背景：有人说话，可能有背景音乐。` | 9 |
| `音频背景：可能有背景音乐。` | 4 |

第二版仅映射 `Speech`、`Music` 两类；无支持的合格标签时使用空 context。没有加入主题推断、预计台词、人名或专业词。

## 对比结果

| 组别 | 参考字符数 | 预测字符数 | 编辑错误数 | CER | 相对空 context 的 CER 变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 历史 Qwen 基线 | 894 | 905 | 87 | 9.73% | 0 |
| 本次 VAD → Qwen，空 context | 894 | 905 | 87 | 9.73% | — |
| 第一版英文 prompt | 894 | 907 | 88 | 9.84% | +0.11 个百分点 |
| 第二版简短中文 prompt | 894 | 912 | 96 | 10.74% | +1.01 个百分点 |

历史基线与本次空 context 对照的归一化全文完全一致。相对空 context，第一版有 4 个窗口的归一化文字发生变化，第二版有 6 个；这些变化不是全部改善，也不能用窗口变化数量代替 CER。

## 观察到的失败模式

在 77880～79368 ms 的窗口中，第二版使用：

```text
音频背景：可能有背景音乐。
```

空 context 输出为一个语气词，第二版却直接输出了上述 prompt 原文。这是明确的提示复述现象：简短中文描述不能保证模型将其只作为声学背景使用。不能通过事后删除这段文字来宣称原始识别准确率提高；本次 CER 保留该输出并计入错误。

另外，在仅含 `Speech` 提示的窗口也出现词语替换和口语字符增删。声音类型没有提供可用于消除具体词汇歧义的信息，添加 context 仍会改变解码结果。

## 可比性与限制

1. **历史输入哈希未匹配。** 历史预测记录的 PCM SHA-256 为 `a5a506cb564b7b6ab7ac9eda275b6dd8d8ae7c81093853a1e13099d73694e6ce`；本次输入为 `50b6d614d6bbd94e22447febbbaafcf6603b853bec8f5d2445b02dd10a2b215d`，差异原因尚未确认。历史基线不能视为输入身份已核实的严格复现。
2. **本次组间输入一致。** 空 context、英文 prompt、中文 prompt 复用相同 PCM 和 46 个窗口；第二版运行前校验 PCM 哈希，运行后核对切段与空 context 对照一致。因此组间比较不依赖历史哈希相符。
3. **单样本、每组单次运行。** 未做多次重复、置信区间或独立测试集评估，不宣称统计显著性或跨场景收益。
4. **同一样本上的探索。** 第二版在查看第一版结果后设计，属于探索性迭代，不是盲测；后续即使取得改善，也需要独立样本验证。
5. **参考是人工转写，不是完整声音真值。** 其记录存在未收录背景说话声的说明；CER 反映与该参考的文字一致性，不代表对音频内所有声音的完整识别能力。
6. **只测试提示，不测试过滤或分离。** 未使用 YAMNet 删除片段、降噪或分离音乐，也未测试独立确认的词汇上下文。不能将本结果外推至这些方案。
7. **模型身份记录有限。** 实验预测保存模型名称，未固定本次 Qwen/YAMNet 权重 revision 或权重文件哈希；相同名称不保证未来重新下载得到相同权重。

## 本地产物与代码记录

以下文件是本地输入/输出，不随报告提交；在没有运行本次实验的检出中可能不存在。路径均相对仓库根目录。

| 路径 | 内容 |
| --- | --- |
| `apps/server/.devdata/asr-eval/segmented_2-first5-qwen3/prediction.json` | 用户指定的历史 Qwen 基线 |
| `apps/server/.devdata/asr-eval/segmented_2-first5-yamnet/pcm.npy` | 本次前五分钟 float32 PCM |
| `apps/server/.devdata/asr-eval/segmented_2-first5-yamnet/windows.json` | VAD 窗口与输入哈希 |
| `apps/server/.devdata/asr-eval/segmented_2-first5-yamnet/contexts.json` | YAMNet 分数与第一版 prompt |
| `apps/server/.devdata/asr-eval/segmented_2-first5-yamnet/control-prediction.json` | 空 context 对照 |
| `apps/server/.devdata/asr-eval/segmented_2-first5-yamnet/yamnet-prediction.json` | 第一版输出及实际使用的 context |
| `apps/server/.devdata/asr-eval/segmented_2-first5-yamnet/yamnet-v2-prediction.json` | 第二版输出及实际使用的 context |
| `apps/server/.devdata/asr-eval/segmented_2-first5-yamnet/comparison.json` | 第一轮三组指标 |
| `apps/server/.devdata/asr-eval/segmented_2-first5-yamnet/comparison-v2.json` | 四组指标，本文数值来源 |
| `apps/server/.devdata/asr-eval/segmented_2-first5-yamnet/text-changes.json` | 第一版相对空 context 的文字变化 |
| `apps/server/.devdata/asr-eval/segmented_2-first5-yamnet/text-changes-v2.json` | 第二版相对空 context 的文字变化 |

- 实验分支：`experiment/yamnet-context-asr`。
- 第一轮工具提交：`04b6baa`。
- 第二轮工具提交：`19f82e2`。
- [针对性测试](./test_yamnet_context.py)及现有评测测试：第一轮 45 项测试、6 个子测试通过；第二轮 49 项测试、6 个子测试通过；两轮 Ruff 和 mypy 检查均通过。

这些检查验证实验工具与评测逻辑，不证明 prompt 有识别收益。后续优先保持空 context 基线；如继续探索，应预先固定提示策略，在独立音频上比较，并检查提示复述与非语音幻觉，不能只追求同一样本的 CER 降低。
