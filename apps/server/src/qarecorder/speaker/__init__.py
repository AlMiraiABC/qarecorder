"""声纹与说话人聚类的算法层。

M2 的模型（ECAPA）与向量库还没接，但聚类逻辑不依赖它们：只要给一组向量就能算出
「谁和谁是同一个人」。所以先把这段做成可测试的纯函数。
"""

from .cluster import DEFAULT_DISTANCE_THRESHOLD, Cluster, cluster_vectors

__all__ = ["DEFAULT_DISTANCE_THRESHOLD", "Cluster", "cluster_vectors"]
