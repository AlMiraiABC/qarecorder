"""初始化 Qdrant 集合与 payload 索引。

定义见 docs/database/vec.md。幂等：集合已存在时跳过创建，索引重复创建不报错。
"""

import os
import sys

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

DEFAULT_TEXT_VECTOR_SIZE = 1024
DEFAULT_VOICEPRINT_SIZE = 192

# collection -> (向量维度, {payload 字段: 索引类型})
COLLECTIONS = {
    "stt-text": (
        int(os.getenv("QDRANT_VECTOR_SIZE", DEFAULT_TEXT_VECTOR_SIZE)),
        {
            "User": PayloadSchemaType.INTEGER,
            "STTId": PayloadSchemaType.INTEGER,
            "Speaker": PayloadSchemaType.INTEGER,
            "AbsoluteStartDateTime": PayloadSchemaType.INTEGER,
            "VoicePrint": PayloadSchemaType.KEYWORD,
            "ModelId": PayloadSchemaType.KEYWORD,
        },
    ),
    "terminology": (
        int(os.getenv("QDRANT_VECTOR_SIZE", DEFAULT_TEXT_VECTOR_SIZE)),
        {
            "User": PayloadSchemaType.INTEGER,
            "Vocab": PayloadSchemaType.KEYWORD,
        },
    ),
    "noun": (
        int(os.getenv("QDRANT_VECTOR_SIZE", DEFAULT_TEXT_VECTOR_SIZE)),
        {
            "User": PayloadSchemaType.INTEGER,
            "Noun": PayloadSchemaType.KEYWORD,
        },
    ),
    # 说话人声纹，维度由 ECAPA-TDNN 输出决定，默认 192
    "voiceprint": (
        int(os.getenv("QDRANT_VOICEPRINT_SIZE", DEFAULT_VOICEPRINT_SIZE)),
        {
            "User": PayloadSchemaType.INTEGER,
            "SpeakerId": PayloadSchemaType.INTEGER,
            "SttId": PayloadSchemaType.INTEGER,
        },
    ),
}


def main() -> int:
    url = os.getenv("QDRANT_URL", "http://localhost:6333")
    client = QdrantClient(url=url)

    for name, (size, payload_indexes) in COLLECTIONS.items():
        if client.collection_exists(name):
            info = client.get_collection(name)
            current = info.config.params.vectors.size
            if current != size:
                print(
                    f"[skip] {name} 已存在且维度为 {current}，与期望 {size} 不一致；"
                    "如需变更请先删除集合",
                    file=sys.stderr,
                )
                continue
            print(f"[ok] {name} 已存在（维度 {size}）")
        else:
            client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=size, distance=Distance.COSINE),
            )
            print(f"[create] {name}（维度 {size}, cosine）")

        for field, schema in payload_indexes.items():
            client.create_payload_index(
                collection_name=name, field_name=field, field_schema=schema
            )
        print(f"[index] {name}: {', '.join(payload_indexes)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
