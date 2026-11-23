# 数据库设计

## PostgreSql

因PGSql扩展性较强，为便于日后迁移扩展，选择PGSql。

关系型数据库。负责存储用户信息。

## Qdrant

向量数据库。负责存储embedding向量。

因数据量和成品的关系，可考虑使用PGSql存储vec。

## Neo4j

图数据库。负责存储事实关联。

## 关联约定

三库以 `STT-Text.Id` 关联：

- 正文只在 PostgreSQL 存一份
- Qdrant 只存 embedding + payload（用于过滤），不重复存文本
- Neo4j 只存事实结构与 `sttId` 指针

删除以 `STTId` 为单位级联清理，见 [隐私与合规](../privacy.md)。
