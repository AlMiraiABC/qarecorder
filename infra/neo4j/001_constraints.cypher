// 001_constraints.cypher
// 节点与关系定义见 docs/database/graph.md。

CREATE CONSTRAINT user_id_unique IF NOT EXISTS
FOR (u:User) REQUIRE u.userId IS UNIQUE;

CREATE CONSTRAINT noun_normalized_unique IF NOT EXISTS
FOR (n:Noun) REQUIRE (n.userId, n.normalizedName) IS UNIQUE;

CREATE CONSTRAINT fact_id_unique IF NOT EXISTS
FOR (f:Fact) REQUIRE f.factId IS UNIQUE;

CREATE CONSTRAINT predicate_name_unique IF NOT EXISTS
FOR (p:Predicate) REQUIRE p.name IS UNIQUE;

CREATE INDEX fact_stt IF NOT EXISTS FOR (f:Fact) ON (f.sttId);
CREATE INDEX fact_time IF NOT EXISTS FOR (f:Fact) ON (f.absoluteDateTime);
CREATE INDEX noun_name IF NOT EXISTS FOR (n:Noun) ON (n.name);
