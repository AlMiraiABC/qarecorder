"""Local, bounded VAD/YAMNet/context ASR experiment; never uploads audio."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import time
import urllib.request
import wave
from pathlib import Path

from evaluate import evaluate_transcript_text, transcript_from_segments

MODEL_URL = "https://tfhub.dev/google/yamnet/1?tf-hub-format=compressed"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def make_context(events: list[dict]) -> str:
    labels = [e["label"] for e in events if e["score"] >= 0.2]
    if not labels:
        return ""
    return (
        "Acoustic context (automatic estimates, may be inaccurate): "
        + ", ".join(labels)
        + ". Transcribe the audible speech faithfully; do not include sound event descriptions."
    )


def make_context_v2(events: list[dict]) -> str:
    labels = {e["label"] for e in events if e["score"] >= 0.2}
    descriptions = []
    if "Speech" in labels:
        descriptions.append("有人说话")
    if "Music" in labels:
        descriptions.append("可能有背景音乐")
    if not descriptions:
        return ""
    return "音频背景：" + "，".join(descriptions) + "。"


def reference_text(data: dict) -> str:
    rows = [
        r
        for r in data["rows"]
        if r.get("originalAudio") == "segmented_2.wav"
        and r.get("clipStartOffsetMs") == 0
        and r.get("clipEndOffsetMs") == 300000
    ]
    if not rows or any(
        not r.get("reviewed") or not isinstance(r.get("correctedText"), str)
        for r in rows
    ):
        raise ValueError("Expected reviewed first-five-minute correctedText rows")
    rows.sort(key=lambda r: (r["localStartMs"], r["localEndMs"]))
    return "".join(r["correctedText"] for r in rows)


def prepare(args) -> None:
    import numpy as np
    from qarecorder.audio.segment import normalize_spans
    from qarecorder.audio.vad import SileroVad

    with wave.open(str(args.audio)) as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (
            16000,
            1,
            2,
        ):
            raise ValueError("This experiment requires 16kHz mono PCM16 WAV")
        pcm = (
            np.frombuffer(audio.readframes(300 * 16000), dtype="<i2").astype(np.float32)
            / 32768
        )
    if len(pcm) != 300 * 16000:
        raise ValueError("Audio shorter than five minutes")
    spans = normalize_spans(SileroVad().detect(pcm, 16000), total_ms=300000)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "pcm.npy", pcm)
    write_json(
        args.out / "windows.json",
        {
            "audio": args.audio.name,
            "sourceRangeMs": {"start": 0, "end": 300000},
            "inputPcmSha256": hashlib.sha256(pcm.tobytes()).hexdigest(),
            "vad": {"threshold": 0.5, "minSilenceMs": 500, "padMs": 200},
            "windows": [{"startMs": s.start_ms, "endMs": s.end_ms} for s in spans],
        },
    )
    print(f"Prepared {len(spans)} windows", flush=True)


def classify(args) -> None:
    import numpy as np
    import tensorflow as tf

    model_dir = args.out / "yamnet-model"
    if not (model_dir / "saved_model.pb").exists():
        archive = args.out / "yamnet.tar.gz"
        urllib.request.urlretrieve(MODEL_URL, archive)
        model_dir.mkdir(exist_ok=True)
        with tarfile.open(archive) as tar:
            # Only ordinary files/directories inside the destination are permitted.
            for member in tar.getmembers():
                dest = (model_dir / member.name).resolve()
                if not dest.is_relative_to(model_dir.resolve()) or not (
                    member.isfile() or member.isdir()
                ):
                    raise ValueError("Unsafe model archive entry")
            tar.extractall(model_dir, filter="data")
        archive.unlink()
    model = tf.saved_model.load(str(model_dir))
    import csv

    class_path = model.class_map_path().numpy().decode()
    with open(class_path, encoding="utf-8", newline="") as handle:
        names = [r["display_name"] for r in csv.DictReader(handle)]
    pcm = np.load(args.out / "pcm.npy")
    data = read_json(args.out / "windows.json")
    for window in data["windows"]:
        piece = pcm[window["startMs"] * 16 : window["endMs"] * 16]
        scores, _, _ = model(piece)
        mean = scores.numpy().mean(axis=0)
        events = [
            {"label": names[i], "score": float(mean[i])}
            for i in np.argsort(mean)[-5:][::-1]
        ]
        window["events"] = events
        window["context"] = make_context(events)
    data["yamnet"] = {
        "url": MODEL_URL,
        "aggregation": "mean of frame scores; top5 >= 0.2",
    }
    write_json(args.out / "contexts.json", data)
    print("Classified", len(data["windows"]), "windows", flush=True)


def recognize(args) -> None:
    import numpy as np
    import torch
    from qwen_asr import Qwen3ASRModel

    data = read_json(args.out / "contexts.json")
    pcm = np.load(args.out / "pcm.npy")
    if hashlib.sha256(pcm.tobytes()).hexdigest() != data["inputPcmSha256"]:
        raise ValueError("PCM hash does not match saved contexts")
    arms = [args.arm] if args.arm else ["control", "yamnet"]
    for arm in arms:
        target = args.out / f"{arm}-prediction.json"
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite {target}")
    torch.manual_seed(0)
    model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-1.7B",
        dtype=torch.float16,
        device_map="cuda:0",
        max_inference_batch_size=1,
        max_new_tokens=1024,
        forced_aligner="Qwen/Qwen3-ForcedAligner-0.6B",
        forced_aligner_kwargs={"dtype": torch.float32, "device_map": "cpu"},
    )
    for arm in arms:
        target = args.out / f"{arm}-prediction.json"
        started = time.perf_counter()
        segments = []
        windows = []
        for i, window in enumerate(data["windows"]):
            a, b = window["startMs"], window["endMs"]
            context = (
                make_context_v2(window["events"])
                if arm == "yamnet-v2"
                else window["context"]
                if arm == "yamnet"
                else ""
            )
            result = model.transcribe(
                audio=(pcm[a * 16 : b * 16], 16000),
                context=context,
                language="Chinese",
                return_time_stamps=True,
            )[0]
            # Preserve model text verbatim; timestamps here are VAD window boundaries,
            # not sentence/word alignment estimates. CER uses concatenated text.
            segments.append({"startMs": a, "endMs": b, "text": result.text})
            windows.append({**window, "usedContext": context})
            print(arm, i + 1, "/", len(data["windows"]), flush=True)
        write_json(
            target,
            {
                **{k: v for k, v in data.items() if k != "windows"},
                "arm": arm,
                "model": "Qwen/Qwen3-ASR-1.7B",
                "elapsedSeconds": time.perf_counter() - started,
                "timestampKind": "vad-window",
                "segments": segments,
                "windows": windows,
            },
        )


def compare(args) -> None:
    reference = reference_text(read_json(args.reference))
    results = {}
    predictions = [
        ("historical", args.baseline),
        ("control", args.out / "control-prediction.json"),
        ("yamnet", args.out / "yamnet-prediction.json"),
    ]
    if args.arm == "yamnet-v2":
        predictions.append(("yamnet-v2", args.out / "yamnet-v2-prediction.json"))
    for arm, path in predictions:
        pred = read_json(path)
        text = transcript_from_segments(pred["segments"], (0, 300000))
        results[arm] = {
            **evaluate_transcript_text(reference, text),
            "inputPcmSha256": pred.get("inputPcmSha256"),
        }
    report = {
        "rangeMs": [0, 300000],
        "referenceSha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "metrics": results,
        "historicalInputHashMatches": results["historical"]["inputPcmSha256"]
        == results["control"]["inputPcmSha256"],
        "contextCerDelta": results["yamnet"]["cer"] - results["control"]["cer"],
    }
    if args.arm == "yamnet-v2":
        report["contextV2CerDelta"] = (
            results["yamnet-v2"]["cer"] - results["control"]["cer"]
        )
    filename = "comparison-v2.json" if args.arm == "yamnet-v2" else "comparison.json"
    write_json(args.out / filename, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=["prepare", "classify", "recognize", "compare"]
    )
    parser.add_argument("--arm", choices=["control", "yamnet", "yamnet-v2"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.phase == "prepare" and args.audio is None:
        parser.error("prepare requires --audio")
    if args.phase == "compare" and (args.reference is None or args.baseline is None):
        parser.error("compare requires --reference and --baseline")
    {
        "prepare": prepare,
        "classify": classify,
        "recognize": recognize,
        "compare": compare,
    }[args.phase](args)


if __name__ == "__main__":
    main()
