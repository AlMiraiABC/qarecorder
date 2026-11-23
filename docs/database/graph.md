# 图数据库

Neo4j。存储事实关联，正文不落在这里，节点与边只保留 `sttId` 指针。

## 节点

| 标签 | 属性 | 说明 |
| --- | --- | --- |
| `User` | `userId` | 租户根节点，所有查询强制带 |
| `Noun` | `nounId`, `name`, `normalizedName`, `type`, `userId` | 事实中的名词。`type`: person / place / org / thing / event / concept |
| `Fact` | `factId`, `sttId`, `userId`, `absoluteDateTime`, `predicate`, `confidence`, `rawText` | 一条事实，来源于某段 STT-Text |

说话人也是 `Noun`（`type = person`），额外带 `speakerId` 与人员库主键对应。

## 关系

| 关系 | 起点 → 终点 | 属性 | 说明 |
| --- | --- | --- | --- |
| `OWNS` | `User` → `Noun` / `Fact` | — | 租户归属 |
| `SUBJECT` | `Fact` → `Noun` | — | 事实主语 |
| `OBJECT` | `Fact` → `Noun` | — | 事实宾语 |
| `MENTIONS` | `Fact` → `Noun` | — | 事实中出现的其他名词 |
| `REL` | `Noun` → `Noun` | `predicate`, `factId`, `confidence`, `validFrom`, `validTo` | 由事实归纳的直接关系，供 1–2 跳检索 |
| `EVIDENCE` | `Fact` → `Fact` | — | 事实更正/合并时的溯源 |

`validTo` 为空表示当前有效。同一 `(subject, predicate)` 出现新宾语时，把旧边的 `validTo` 置为新事实时间，而不是删除，以保留历史演变。

## 谓词词表

`REL.predicate` 不允许自由生成。LLM 只能从词表中选择，无法归类的一律落到 `其他`，避免「结婚 / 配偶 / 是夫妻」各建一条边导致 1–2 跳检索失效。词表按分组维护，初始规模约 50 条：

| 分组 | 谓词 |
| --- | --- |
| 工作 | 负责、参与、汇报给、管理、协作、交付、评审、阻塞 |
| 生活 | 居住于、出生于、拥有、属于、喜欢、习惯 |
| 事务 | 计划、承诺、完成、取消、推迟、约定时间 |
| 社交 | 认识、同事、朋友、亲属、配偶、所属组织 |

新增谓词的流程：先记录归类失败的原始 `predicate`，同类样本累计超过 20 条再评审入表，避免词表无节制膨胀。

词表落地为 `:Predicate` 节点（`name`、`group`），服务端校验三元组时查库比对，不在代码里另存一份。初始化脚本见 [002_predicates.cypher](../../infra/neo4j/002_predicates.cypher)。

## 约束与索引

```cypher
CREATE CONSTRAINT user_id_unique IF NOT EXISTS
FOR (u:User) REQUIRE u.userId IS UNIQUE;

CREATE CONSTRAINT noun_normalized_unique IF NOT EXISTS
FOR (n:Noun) REQUIRE (n.userId, n.normalizedName) IS UNIQUE;

CREATE CONSTRAINT fact_id_unique IF NOT EXISTS
FOR (f:Fact) REQUIRE f.factId IS UNIQUE;

CREATE INDEX fact_stt IF NOT EXISTS FOR (f:Fact) ON (f.sttId);
CREATE INDEX fact_time IF NOT EXISTS FOR (f:Fact) ON (f.absoluteDateTime);
CREATE INDEX noun_name IF NOT EXISTS FOR (n:Noun) ON (n.name);
```

## 写入

1. LLM 输出三元组 JSON：`subject`、`predicate`、`object`、`validFrom`、`confidence`、`sourceText`。其中 `predicate` 必须取自 [谓词词表](#谓词词表)，词表外的取值归入 `其他`
2. 名词归并：`normalizedName` 精确匹配 → 向量库 `noun` 相似度匹配（阈值 0.9）→ 都没有则新建
3. `MERGE` 节点，按 `factId` 决定关系新增还是更新
4. 同一事实被重复抽取时按 `confidence` 取高者，不产生重复边

## 查询

给定一组名词，取其 1–2 跳事实，返回结构化条目供智能体使用：

```cypher
MATCH (n:Noun)
WHERE n.userId = $userId AND n.normalizedName IN $names
MATCH (n)-[r:REL]-(m:Noun)
WHERE r.validTo IS NULL
MATCH (f:Fact {factId: r.factId})
RETURN n.name AS subject,
       r.predicate AS predicate,
       m.name AS object,
       r.validFrom AS validFrom,
       r.confidence AS confidence,
       f.sttId AS sttId
ORDER BY r.validFrom DESC
LIMIT $limit
```

## 已定

- 关系谓词：统一由 [谓词词表](#谓词词表) 归一，LLM 不得自由生成

## 待定

- 是否需要独立的 `Event` 节点承载多主体事件（会议、行程）
