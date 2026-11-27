from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from qarecorder.transcribe import Qwen3Asr


def test_punctuation_is_restored_without_estimating_timestamps():
    asr = Qwen3Asr()
    asr._model = Mock()
    asr._model.transcribe.return_value = [SimpleNamespace(
        text="你好。再见！", time_stamps=SimpleNamespace(items=[
            SimpleNamespace(text="你好", start_time=0.1, end_time=0.5),
            SimpleNamespace(text="再见", start_time=0.6, end_time=1.0),
        ])
    )]
    result = asr.transcribe(np.zeros(16000), 16000)
    assert [u.text for u in result] == ["你好。", "再见！"]
    assert [(u.start_ms, u.end_ms) for u in result] == [(100, 500), (600, 1000)]


def test_qwen_uses_forced_alignment_and_converts_seconds_to_ms():
    asr = Qwen3Asr()
    model = Mock()
    model.transcribe.return_value = [SimpleNamespace(
        text="你好。", time_stamps=SimpleNamespace(items=[
            SimpleNamespace(text="你好。", start_time=0.125, end_time=0.875)
        ])
    )]
    asr._model = model
    result = asr.transcribe(np.zeros(16000), 16000)
    assert result[0].text == "你好。"
    assert (result[0].start_ms, result[0].end_ms) == (125, 875)
    assert model.transcribe.call_args.kwargs["return_time_stamps"] is True
    assert model.transcribe.call_args.kwargs["language"] == "Chinese"


@pytest.mark.parametrize("timestamps", [None, SimpleNamespace(items=[])])
def test_text_without_alignment_fails_visibly(timestamps):
    asr = Qwen3Asr()
    asr._model = Mock()
    asr._model.transcribe.return_value = [SimpleNamespace(text="有文字", time_stamps=timestamps)]
    with pytest.raises(RuntimeError, match="缺少"):
        asr.transcribe(np.zeros(16000), 16000)


@pytest.mark.parametrize("start,end", [(float('nan'), 1), (-1, 1), (2, 1)])
def test_invalid_alignment_is_rejected(start, end):
    asr = Qwen3Asr()
    asr._model = Mock()
    asr._model.transcribe.return_value = [SimpleNamespace(
        text="测试", time_stamps=SimpleNamespace(items=[
            SimpleNamespace(text="测试", start_time=start, end_time=end)
        ])
    )]
    with pytest.raises(RuntimeError, match="无效"):
        asr.transcribe(np.zeros(16000), 16000)
