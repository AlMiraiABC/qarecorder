"""声纹聚类的用例。

用「合成向量」验证算法性质，不用真模型：真模型要下载、要真实录音，而这里要确认的是
「同一人的多条向量聚在一起、不同人分开」这个结构是否成立。向量是按已知簇构造的，
所以正确答案是确定的。
"""

from __future__ import annotations

import math

import pytest

from qarecorder.speaker import cluster_vectors


def _unit(angle_deg: float) -> list[float]:
    rad = math.radians(angle_deg)
    return [math.cos(rad), math.sin(rad)]


def test_empty_input_returns_empty() -> None:
    assert cluster_vectors([]) == []


def test_single_item_is_its_own_cluster() -> None:
    clusters = cluster_vectors([(7, _unit(0))])

    assert len(clusters) == 1
    assert clusters[0].member_ids == [7]
    assert clusters[0].spread == 0.0


def test_same_speaker_vectors_merge() -> None:
    # 同一人的三条：角度相差 3°，余弦距离约 0.001
    items = [(1, _unit(0)), (2, _unit(3)), (3, _unit(-3))]

    clusters = cluster_vectors(items)

    assert len(clusters) == 1
    assert clusters[0].member_ids == [1, 2, 3]


def test_different_speakers_stay_apart() -> None:
    # 两个方向相反的向量：余弦距离 2.0
    items = [(1, _unit(0)), (2, _unit(180))]

    clusters = cluster_vectors(items)

    assert len(clusters) == 2
    assert [c.member_ids for c in clusters] == [[1], [2]]


def test_two_speakers_alternating() -> None:
    # A 说话在 0° 附近，B 在 90° 附近，交错出现
    items = [
        (1, _unit(0)),
        (2, _unit(90)),
        (3, _unit(5)),
        (4, _unit(95)),
        (5, _unit(-5)),
        (6, _unit(85)),
    ]

    clusters = cluster_vectors(items)

    assert [c.member_ids for c in clusters] == [[1, 3, 5], [2, 4, 6]]


def test_threshold_controls_granularity() -> None:
    # 相差 45°：余弦距离约 0.293
    items = [(1, _unit(0)), (2, _unit(45))]

    loose = cluster_vectors(items, threshold=0.4)
    tight = cluster_vectors(items, threshold=0.2)

    assert len(loose) == 1
    assert len(tight) == 2


def test_average_linkage_does_not_chain() -> None:
    """单连接会把 0°/30°/60°/90° 连成一条链，平均连接不会。

    这是选平均连接而不是「连通分量」的实际原因：真实录音里说话人的向量是连续漂移的，
    单连接会把整段录音并成一个人。
    """
    items = [(1, _unit(0)), (2, _unit(30)), (3, _unit(60)), (4, _unit(90))]

    clusters = cluster_vectors(items, threshold=0.35)

    # 相邻两两距离约 0.13 都在阈值内，但平均连接只能合成 2 簇而不是 1 簇
    assert len(clusters) >= 2
    assert [c.member_ids for c in clusters] == [[1, 2], [3, 4]]


def test_centroid_points_at_cluster_mean() -> None:
    clusters = cluster_vectors([(1, _unit(0)), (2, _unit(0))])

    centroid = clusters[0].centroid
    assert centroid[0] == pytest.approx(1.0, abs=1e-6)
    assert centroid[1] == pytest.approx(0.0, abs=1e-6)


def test_spread_reports_worst_pair_in_cluster() -> None:
    clusters = cluster_vectors([(1, _unit(0)), (2, _unit(20))], threshold=0.5)

    # 簇内最大距离 = 两个向量之间的夹角距离，应当接近但不超过阈值
    assert 0.0 < clusters[0].spread <= 0.5


def test_dimension_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="维度"):
        cluster_vectors([(1, [1.0, 0.0]), (2, [1.0, 0.0, 0.0])])


def test_invalid_threshold_is_rejected() -> None:
    with pytest.raises(ValueError):
        cluster_vectors([(1, _unit(0))], threshold=0.0)


def test_output_order_is_deterministic() -> None:
    items = [(5, _unit(90)), (1, _unit(0)), (3, _unit(2))]

    first = cluster_vectors(items)
    second = cluster_vectors(items)

    assert [c.member_ids for c in first] == [c.member_ids for c in second]
    assert first[0].member_ids[0] < first[-1].member_ids[0]


def test_zero_vector_does_not_crash() -> None:
    clusters = cluster_vectors([(1, [0.0, 0.0]), (2, _unit(0))])

    assert len(clusters) == 2
