// 002_predicates.cypher
// 谓词词表见 docs/database/graph.md#谓词词表。
// 落地为 :Predicate 节点，服务端校验三元组时直接查库，避免代码与文档各存一份。

UNWIND [
    {name: '负责',     group: '工作'},
    {name: '参与',     group: '工作'},
    {name: '汇报给',   group: '工作'},
    {name: '管理',     group: '工作'},
    {name: '协作',     group: '工作'},
    {name: '交付',     group: '工作'},
    {name: '评审',     group: '工作'},
    {name: '阻塞',     group: '工作'},
    {name: '居住于',   group: '生活'},
    {name: '出生于',   group: '生活'},
    {name: '拥有',     group: '生活'},
    {name: '属于',     group: '生活'},
    {name: '喜欢',     group: '生活'},
    {name: '习惯',     group: '生活'},
    {name: '计划',     group: '事务'},
    {name: '承诺',     group: '事务'},
    {name: '完成',     group: '事务'},
    {name: '取消',     group: '事务'},
    {name: '推迟',     group: '事务'},
    {name: '约定时间', group: '事务'},
    {name: '认识',     group: '社交'},
    {name: '同事',     group: '社交'},
    {name: '朋友',     group: '社交'},
    {name: '亲属',     group: '社交'},
    {name: '配偶',     group: '社交'},
    {name: '所属组织', group: '社交'},
    {name: '其他',     group: '兜底'}
] AS p
MERGE (n:Predicate {name: p.name})
SET n.group = p.group;
