# 向量数据库

Qdrant。只存 embedding 与过滤用 payload，不存正文。Tag 即 payload 字段。

## STT-Text

存储STT-Text的embedding，不包含文本内容

Tag：

+ User
+ STTId
+ Speaker
+ AbsoluteStartDateTime
+ VoicePrint

## Terminology

存储Terminology的embedding，不包含description文本

Tag:

+ User
+ Vocab

## GraphNoun

存储图数据库中的名词embedding

Tag:

+ User
+ Noun

## Voiceprint

说话人声纹。一个人可有多个样本点，比对时按 `SpeakerId` 聚合取 top 5 均值。

Tag:

+ User
+ SpeakerId
+ SttId

## 约定

- 集合名：`stt-text`、`terminology`、`noun`、`voiceprint`
- 文本向量维度由 embedding 模型决定（默认 1024）；声纹维度由 ECAPA-TDNN 决定（默认 192），两者独立配置
- 所有检索必须带 `User` 过滤
- 删除时按 `STTId` / `Vocab` / `Noun` / `SpeakerId` 精确删除对应点
