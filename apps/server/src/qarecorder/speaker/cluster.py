"""声纹聚类。

M2 的算法核心，先于声纹提取落地：只要拿到向量就能跑，用假向量也能验证「同一个人
的段聚在一起、不同人分开」这件事是否成立。

算法选型：**平均连接（average linkage）的层次聚类**，用余弦距离阈值切分。

为什么不用 k-means：说话人数量事先不知道，而 k-means 要指定 k。层次聚类只需一个
距离阈值，且能自然给出「这个人只有一段」的情况（单点簇）。

为什么不用 DBSCAN：中文短句的声纹向量噪声大，密度参数在一个只有单条样本的人身上
直接失效，而「只说了一句话的人」在真实录音里很常见。

复杂度 O(n²)，对单次录音的段数（几十到几百）完全够用；不引入 sklearn。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# 余弦距离阈值：1 - 余弦相似度 > 该值即认为不是同一个人。
# 0.35 对应余弦相似度 0.65，是常见中文声纹模型的保守起点；
# 真实数值必须用标注数据标定（见 docs/plan/M2.md 的 T2.8）。
DEFAULT_DISTANCE_THRESHOLD = 0.35


@dataclass(frozen=True)
class Cluster:
    """一个说话人簇。`centroid` 是成员向量的归一化均值，供后续人员库比对使用。"""

    member_ids: list[int]
    centroid: list[float]
    # 簇内成员之间的最大距离，越大说明这一簇越不可靠
    spread: float


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        return vector
    normalized: np.ndarray = vector / norm
    return normalized


def _distance_matrix(vectors: np.ndarray) -> np.ndarray:
    """返回两两余弦距离。向量先归一化，点积即余弦相似度。"""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = vectors / norms
    similarity = unit @ unit.T
    distances: np.ndarray = 1.0 - np.clip(similarity, -1.0, 1.0)
    return distances


def cluster_vectors(
    items: list[tuple[int, list[float]]],
    *,
    threshold: float = DEFAULT_DISTANCE_THRESHOLD,
) -> list[Cluster]:
    """把 (stt_id, 向量) 聚成若干说话人簇。

    返回顺序按簇内最小成员 id 升序，保证同一输入得到同一输出（便于对比与测试）。
    """
    if not items:
        return []
    if not 0.0 < threshold < 2.0:
        raise ValueError(f"阈值必须在 (0, 2) 之间：{threshold}")

    ids = [i for i, _ in items]
    dim = len(items[0][1])
    if any(len(v) != dim for _, v in items):
        raise ValueError("所有向量维度必须一致")

    vectors = np.asarray([v for _, v in items], dtype=np.float64)
    distances = _distance_matrix(vectors)
    n = len(ids)

    # 平均连接：每次合并「簇间平均距离最小」的两簇，直到最小距离超过阈值
    groups: list[list[int]] = [[i] for i in range(n)]
    while len(groups) > 1:
        best_distance = float("inf")
        best_pair = (-1, -1)
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                mean = float(distances[np.ix_(groups[a], groups[b])].mean())
                if mean < best_distance:
                    best_distance = mean
                    best_pair = (a, b)
        if best_distance > threshold:
            break
        a, b = best_pair
        groups[a] = groups[a] + groups[b]
        del groups[b]

    clusters: list[Cluster] = []
    for group in groups:
        centroid = _normalize(vectors[group].mean(axis=0))
        spread = float(distances[np.ix_(group, group)].max()) if len(group) > 1 else 0.0
        clusters.append(
            Cluster(
                member_ids=sorted(ids[i] for i in group),
                centroid=[float(x) for x in centroid],
                spread=round(spread, 6),
            )
        )

    clusters.sort(key=lambda c: c.member_ids[0])
    return clusters
