from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from pipeline.models import (
    ClipScores, LLMClip, MiningRequest, SourceInfo, Transcript, Word,
)
from pipeline.transcribe import build_utterances

RATE = 16000


def make_speech(path: Path, spans: list[tuple[float, float]], total: float, noise: float = 0.001) -> Path:
    """Audio berisi 'ucapan' (derau termodulasi) pada spans, sisanya derau ruangan."""
    rng = np.random.default_rng(0)
    x = rng.normal(0, noise, int(total * RATE))
    for a, b in spans:
        i, j = int(a * RATE), int(b * RATE)
        t = np.arange(j - i) / RATE
        x[i:j] += rng.normal(0, 0.15, j - i) * (0.7 + 0.3 * np.sin(2 * np.pi * 4 * t))
    sf.write(path, x.astype(np.float32), RATE, subtype="PCM_16")
    return path


def sentence(start: float, end: float, text: str, speaker: str | None = "S1") -> list[Word]:
    tokens = text.split()
    step = (end - start) / len(tokens)
    return [Word(start=round(start + i * step, 3), end=round(start + (i + 1) * step, 3), text=t, prob=0.9,
                 speaker=speaker) for i, t in enumerate(tokens)]


def llm_clip(start="u0001", end="u0010", hook=None, punch=None, vibe="funny", score=8, title="Clip") -> LLMClip:
    return LLMClip(title=title, vibe=vibe, start_utterance=start, end_utterance=end, hook_utterance=hook or start,
                   punchline_utterance=punch or end, hook="h", setup="s", punchline="p", reason="r",
                   scores=ClipScores(hook=score, payoff=score, standalone=score, visual=score))


@pytest.fixture
def talk(tmp_path):
    """40 kalimat x 4 dtk, jeda 1 dtk, dua pembicara bergantian. Kalimat ke-i mulai di detik 5i + 1."""
    spans = [(5 * i + 1.0, 5 * i + 5.0) for i in range(40)]
    audio = make_speech(tmp_path / "audio.wav", spans, 201)
    words = [w for i, (a, b) in enumerate(spans)
             for w in sentence(a, b, f"Ini kalimat nomor {i + 1} ya.", f"S{i % 2 + 1}")]
    utterances = build_utterances(words)
    assert len(utterances) == 40
    source = SourceInfo(video_id="local-talk", title="Talk", duration_sec=201, rights="own",
                        media_path=str(audio), audio_path=str(audio))
    transcript = Transcript(video_id="local-talk", language="id", language_prob=1, asr_model="test", diarized=True,
                            speakers=["S1", "S2"], duration_sec=201, speech_ratio=0.8, mean_word_prob=0.9,
                            utterances=utterances)
    return source, transcript


@pytest.fixture
def request_30_60():
    return MiningRequest(vibe="auto", min_sec=30, max_sec=60, count=2, style_preset="vector_podcast")
