"""Speaker diarization offline (sherpa-onnx). Model publik dari GitHub, tanpa token Hugging Face."""
from __future__ import annotations

import hashlib
import os
import tarfile
import urllib.request
from pathlib import Path
from typing import NamedTuple

import soundfile as sf

from .common import PipelineError, log

_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
_SEG_URL = f"{_BASE}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
_SEG_SHA = "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488"
_EMB_URL = f"{_BASE}/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
_EMB_SHA = "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b"

# Makin tinggi makin sedikit pembicara. 0.6 benar pada audio uji 2 dan 4 pembicara.
CLUSTER_THRESHOLD = 0.6


class Turn(NamedTuple):
    start: float
    end: float
    speaker: int


def _download(url: str, sha256: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"  Mengunduh model {dest.name}")
    tmp = dest.with_name(dest.name + ".part")
    try:
        digest = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:
            while chunk := resp.read(1 << 20):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != sha256:
            raise PipelineError(f"Checksum {dest.name} tidak cocok; unduhan rusak atau file berubah.")
        tmp.replace(dest)
    except OSError as exc:
        raise PipelineError(
            f"Gagal mengunduh model diarization: {exc}", "Periksa koneksi, atau jalankan dengan `--no-diarize`."
        ) from exc
    finally:
        tmp.unlink(missing_ok=True)


def ensure_models(models_dir: Path) -> tuple[Path, Path]:
    seg = models_dir / "pyannote-segmentation-3-0.onnx"
    emb = models_dir / "3dspeaker-campplus-zh-en.onnx"
    if not seg.exists():
        archive = models_dir / "pyannote-segmentation-3-0.tar.bz2"
        _download(_SEG_URL, _SEG_SHA, archive)
        with tarfile.open(archive) as tar:
            member = tar.extractfile("sherpa-onnx-pyannote-segmentation-3-0/model.onnx")
            assert member is not None
            seg.write_bytes(member.read())
        archive.unlink()
    if not emb.exists():
        _download(_EMB_URL, _EMB_SHA, emb)
    return seg, emb


def diarize(audio_wav: Path, models_dir: Path, num_speakers: int | None = None) -> list[Turn]:
    import sherpa_onnx as so

    seg, emb = ensure_models(models_dir)
    threads = min(4, os.cpu_count() or 1)
    config = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg)), num_threads=threads
        ),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=str(emb), num_threads=threads),
        clustering=so.FastClusteringConfig(num_clusters=num_speakers or -1, threshold=CLUSTER_THRESHOLD),
    )
    samples, rate = sf.read(audio_wav, dtype="float32")
    engine = so.OfflineSpeakerDiarization(config)
    if rate != engine.sample_rate:
        raise PipelineError(f"Diarization butuh {engine.sample_rate} Hz, dapat {rate} Hz.")

    shown = 0

    def progress(done: int, total: int) -> int:
        nonlocal shown
        if done * 4 // total > shown:
            shown = done * 4 // total
            log(f"  Diarization {shown * 25}%")
        return 0

    result = engine.process(samples, callback=progress).sort_by_start_time()
    return [Turn(r.start, r.end, r.speaker) for r in result]
