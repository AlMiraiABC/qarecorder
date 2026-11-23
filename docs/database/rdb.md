# 主库

PostgreSQL。存用户信息与结构化正文。向量与图见 [向量数据库](./vec.md)、[图数据库](./graph.md)。

## STT-Text

语音转文本内容库

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| Id | long | 主键，全局唯一，作为向量库与图库的关联键 |
| Text | str | 文本内容 |
| AbsoluteStartDateTime | datetime with zone | 该段文本起始UTC时间 |
| AbsoluteEndDateTime | datetime with zone | 该段文本截止UTC时间 |
| AudioSource | long | 语音原文件（AudioSource.Id） |
| AudioStartOffset | long | 距音频源起点的毫秒数，含 |
| AudioEndOffset | long | 距音频源起点的毫秒数，不含 |
| Speaker | long | 说话人ID（Speaker-Print.Id），未识别时为 NULL |
| SpeakerLabel | str | 说话人分离标签（如 spk1），仅在本音频源内有意义；M2 解析为 Speaker 后清空 |
| User | long | 用户ID |

## Speaker-Print

说话人声纹

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| Id | long | 主键 |
| Name | str | 说话人显示名 |
| VoicePrintRef | str | 主声纹在向量库中的ID，声纹实体不入关系库 |
| Choices | list<long> | 代表性 STT-Text 的 Id，用于重建/更新声纹。物理实现为 `speaker_sample` 关联表 |
| IsPlaceholder | bool | 是否为未识别占位条目，用户重命名后转正 |
| UpdatedAt | datetime with zone | 声纹最后更新时间 |
| User | long | 用户ID |

## Terminology

术语库

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| Id | long | 主键 |
| Vocab | str | 词汇（标准写法） |
| Description | str | 说明 |
| User | long | 用户ID |

## Tag

用户自定义标签

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| Id | long | 主键 |
| Name | str | 标签名 |
| Description | str | 说明/备注 |
| AbsoluteDateTime | datetime with zone | 标签指向的时间点 |
| AudioSource | long | 语音原文件（AudioSource.Id） |
| AudioOffset | long | 距音频源起点的毫秒数 |
| User | long | 用户ID |

## AudioSource

音频源文件

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| Id | long | 主键 |
| Path | str | 文件路径 |
| Metadata | json | 文件属性（采样率、时长、编码等） |
| AbsoluteStartDateTime | datetime with zone | 该音频起始UTC时间 |
| AbsoluteEndDateTime | datetime with zone | 该音频截止UTC时间 |
| User | long | 用户ID |

## PurgeTask

跨库删除任务。真相源为主库，向量库与图库的清理为最终一致。

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| Id | long | 主键 |
| TargetType | str | audio_source / stt_text / speaker |
| TargetId | long | 目标 ID，目标行已删除故不设外键 |
| Status | str | pending / running / done / failed |
| Attempts | int | 已重试次数，达 3 次置 failed 并告警 |
| LastError | str | 最后一次失败原因 |
| User | long | 用户ID |

## ChatSession / ChatMessage

会话记录。仅用于回看，不参与新会话的上下文构建（记忆范围仅当前会话）。默认保留 90 天。

| 表 | 关键字段 |
| --- | --- |
| ChatSession | `Id`(uuid)、`Title`、`CreatedAt`、`LastActiveAt`、`User` |
| ChatMessage | `Id`、`SessionId`、`Role`(user/assistant/tool)、`Content`、`Citations`(json)、`ToolName`、`TokenCount`、`CreatedAt` |

## PendingAction

写操作的待确认提议。未确认绝不落库，5 分钟过期。

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| Id | uuid | 主键 |
| ActionType | str | rename_speaker / add_tag |
| Payload | json | 意图描述，确认后才执行 |
| Preview | str | 给用户看的一句话 |
| Status | str | pending / confirmed / cancelled / expired / done / failed |
| ExpiresAt | datetime with zone | 过期时间 |
| SessionId | uuid | 来源会话 |
| User | long | 用户ID |

## AsyncJob

导出与超长范围总结共用的异步任务。

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| Id | uuid | 主键 |
| JobType | str | export / summarize |
| Payload | json | 筛选条件 |
| Status | str | pending / running / done / failed |
| Progress | int | 0–100 |
| ResultPath | str | 导出产物在对象存储中的键 |
| ResultPayload | json | 总结结果 |
| ExpiresAt | datetime with zone | 产物过期时间，默认 7 天 |
| User | long | 用户ID |

## 索引建议

- `STT-Text(User, AbsoluteStartDateTime)`：时间线浏览与范围过滤
- `STT-Text(AudioSource, AudioStartOffset)`：按音频定位
- `STT-Text(Speaker)`：按说话人检索
- `Terminology(User, Vocab)` 唯一：术语归一
- `Tag(User, Name)`：标签过滤
