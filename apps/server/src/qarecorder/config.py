"""服务端配置。全部来自环境变量，与 infra/.env.example 的命名保持一致。"""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    # M0 阶段只做单 token 校验，M6 之前替换为真实鉴权
    api_token: str = "dev-token"

    pg_host: str = "localhost"
    pg_port: int = 5432
    pg_user: str = "qarecorder"
    pg_password: str = "qarecorder"
    pg_db: str = "qarecorder"

    qdrant_url: str = "http://localhost:6333"
    neo4j_url: str = "http://localhost:7474"
    minio_url: str = "http://localhost:9000"

    # 对象存储（S3 兼容）
    s3_endpoint: str = "http://localhost:9000"
    s3_access_key: str = "qarecorder"
    s3_secret_key: str = "qarecorder123"
    s3_bucket: str = "audio"
    s3_region: str = "us-east-1"

    # 分片上传
    upload_part_size: int = 1024 * 1024
    upload_part_max_size: int = 8 * 1024 * 1024
    upload_max_parts: int = 10000

    health_timeout_seconds: float = 2.0
    timezone: str = "UTC"

    # 转写
    asr_backend: Literal["pytorch", "onnx"] = "pytorch"
    asr_onnx_dir: str = ""
    asr_onnx_download: bool = False
    asr_onnx_quantization: Literal["fp32", "int4"] = "fp32"
    asr_onnx_providers: list[str] = ["CPUExecutionProvider"]
    asr_onnx_provider_options: dict[str, dict[str, str]] = {}
    asr_onnx_max_new_tokens: int = Field(default=1024, ge=1)
    asr_model: str = "Qwen/Qwen3-ASR-1.7B"
    asr_aligner_model: str = "Qwen/Qwen3-ForcedAligner-0.6B"
    asr_aligner_backend: Literal["pytorch", "onnx"] = "pytorch"
    asr_aligner_onnx_model: str = "valoomba/Qwen3-ForcedAligner-0.6B-ONNX"
    asr_aligner_onnx_dir: str = ""
    asr_aligner_onnx_download: bool = False
    asr_aligner_onnx_quantization: Literal["fp32", "q4"] = "fp32"
    asr_aligner_onnx_providers: list[str] = ["CPUExecutionProvider"]
    asr_aligner_onnx_provider_options: dict[str, dict[str, str]] = {}
    asr_device: str = "cpu"
    asr_compute_type: str = "float32"
    vad_min_silence_ms: int = 500
    vad_onnx_path: str = ""
    transcription_max_attempts: int = 3
    worker_enabled: bool = True
    worker_poll_interval: float = 2.0

    # 导出。产物 7 天过期后由清理任务删除（M6），单次上限 20 GB
    export_ttl_hours: int = 24 * 7
    export_max_bytes: int = 20 * 1024**3
    export_sweep_interval_seconds: float = 600.0

    # 开发控制台跨域用；生产保持为空
    cors_origins: list[str] = []

    # 检索。embedding_model 置空即关闭 /v1/search（返回 501）
    embedding_model: str = ""
    embedding_onnx_path: str = ""
    embedding_tokenizer_path: str = ""
    embedding_dim: int | None = Field(default=None, gt=0)
    embedding_output_name: str = ""
    embedding_pooling: Literal["cls", "mean", "pooled"] | None = None
    embedding_normalize: bool | None = None
    embedding_max_length: int | None = Field(default=None, gt=0)
    embedding_pad_id: int | None = Field(default=None, ge=0)
    embedding_pad_token: str = ""
    embedding_add_special_tokens: bool | None = None
    embedding_query_prefix: str = ""
    embedding_batch_size: int = Field(default=32, gt=0)
    search_decay_alpha: float = 0.3
    search_decay_tau_days: float = 30.0
    search_vector_store: str = "memory"

    # 答案生成。llm_base_url 与 llm_api_key 都填了才启用真实模型，
    # 否则用抽取式（给原话 + 引用），不会因为没配 key 就不可用
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 60.0
