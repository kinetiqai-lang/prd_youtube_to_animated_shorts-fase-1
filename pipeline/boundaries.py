"""FR-1: geser batas potong ke jeda nyata di audio supaya kata pertama dan punchline tidak terpotong.

Timestamp kata dari Whisper bisa meleset ratusan milidetik, jadi batas dicari pada energi audio.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import soundfile as sf

HOP_SEC = 0.01
LEAD_SEC = 0.15  # ruang sebelum kata pertama
TAIL_SEC = 0.35  # ruang setelah kata terakhir
MIN_PAUSE_SEC = 0.12  # lebih pendek dari ini bisa jadi hanya konsonan letup
ASR_SLACK_SEC = 0.3  # toleransi galat timestamp ASR


class Cut(NamedTuple):
    sec: float
    clean: bool  # True bila jatuh di jeda yang nyata


class Loudness:
    """Kurva RMS (dB) per 10 ms, dihitung bertahap agar hemat memori untuk video 3 jam."""

    def __init__(self, audio_wav: Path):
        levels = []
        with sf.SoundFile(audio_wav) as f:
            hop = int(f.samplerate * HOP_SEC)
            for block in f.blocks(blocksize=hop * 6000, dtype="float32"):
                usable = block[: len(block) // hop * hop].reshape(-1, hop)
                levels.append(np.sqrt(np.mean(usable**2, axis=1)))
        rms = np.concatenate(levels) if levels else np.zeros(0)
        smooth = np.convolve(rms, np.ones(3) / 3, mode="same") if len(rms) >= 3 else rms
        self.db = 20 * np.log10(np.maximum(smooth, 1e-6))
        self.duration = len(rms) * HOP_SEC

    def _index(self, sec: float) -> int:
        return int(np.clip(round(sec / HOP_SEC), 0, len(self.db)))

    def pauses(self, start: float, end: float) -> list[tuple[float, float]]:
        """Jeda >= MIN_PAUSE_SEC di [start, end]. Ambang mengikuti derau di sekitar (BGM, ruangan)."""
        around = self.db[self._index(start - 15): self._index(end + 15)]
        if not len(around):
            return []
        floor, speech = np.percentile(around, [5, 90])
        if speech - floor < 10:  # musik/derau setara vokal: tidak ada jeda yang bisa dipercaya
            return []
        floor = max(floor, speech - 50)  # audio ber-noise-gate: jangan sampai ambangnya terlalu rendah
        lo, hi = self._index(start), self._index(end)
        quiet = np.concatenate([[False], self.db[lo:hi] < floor + 0.35 * (speech - floor), [False]])
        edges = np.flatnonzero(quiet[1:] != quiet[:-1])
        runs = ((lo + a, lo + b) for a, b in zip(edges[::2], edges[1::2]))
        return [(a * HOP_SEC, b * HOP_SEC) for a, b in runs if (b - a) * HOP_SEC >= MIN_PAUSE_SEC - 1e-9]

    def quietest(self, start: float, end: float) -> float:
        lo, hi = self._index(start), self._index(end)
        return (lo + int(np.argmin(self.db[lo:hi]))) * HOP_SEC if hi > lo else start


def snap_start(loud: Loudness, first_word: float, prev_word_end: float | None) -> Cut:
    """Titik mulai: akhir jeda yang paling dekat dengan kata pertama, mundur LEAD_SEC."""
    floor = 0.0 if prev_word_end is None else max(0.0, prev_word_end - ASR_SLACK_SEC)
    lo, hi = max(floor, first_word - 2.0), first_word + ASR_SLACK_SEC
    pauses = loud.pauses(lo, hi)
    if pauses:
        start, end = min(pauses, key=lambda p: abs(p[1] - first_word))
        return Cut(max(start, end - LEAD_SEC), True)
    if prev_word_end is None:
        return Cut(max(0.0, first_word - LEAD_SEC), True)
    return Cut(loud.quietest(min(prev_word_end, first_word) - 0.05, max(prev_word_end, first_word) + 0.05), False)


def snap_end(loud: Loudness, last_word_end: float, next_word: float | None) -> Cut:
    """Titik akhir: awal jeda yang paling dekat dengan akhir kata terakhir, ditambah TAIL_SEC selama hening."""
    ceiling = loud.duration if next_word is None else min(loud.duration, next_word + ASR_SLACK_SEC)
    lo, hi = last_word_end - ASR_SLACK_SEC / 2, min(ceiling, last_word_end + 2.0)
    pauses = loud.pauses(lo, hi)
    if pauses:
        start, end = min(pauses, key=lambda p: abs(p[0] - last_word_end))
        return Cut(min(start + TAIL_SEC, end), True)
    if next_word is None:
        return Cut(min(loud.duration, last_word_end + TAIL_SEC), True)
    return Cut(loud.quietest(min(last_word_end, next_word) - 0.05, max(last_word_end, next_word) + 0.05), False)
