import numpy as np
import pytest
import soundfile as sf

from pipeline.boundaries import Loudness, snap_end, snap_start
from tests.conftest import RATE, make_speech

SPANS = [(1.0, 4.0), (4.6, 8.0), (9.0, 12.0)]


@pytest.fixture
def loud(tmp_path):
    return Loudness(make_speech(tmp_path / "a.wav", SPANS, 13))


@pytest.mark.parametrize("error", [-0.25, -0.1, 0, 0.1, 0.25])
def test_cuts_survive_asr_timestamp_errors(loud, error):
    """Timestamp ASR meleset sampai 250 ms: ucapan target utuh, ucapan tetangga tidak ikut."""
    start = snap_start(loud, 4.6 + error, 4.0 + error)
    end = snap_end(loud, 8.0 + error, 9.0 + error)
    assert start.clean and 4.0 <= start.sec <= 4.6
    assert end.clean and 8.0 <= end.sec <= 9.0


def test_short_first_word_is_not_skipped(tmp_path):
    # "Oke," 0.25 dtk lalu jeda: jeda sesudahnya tidak boleh dikira awal clip.
    loud = Loudness(make_speech(tmp_path / "a.wav", [(1, 3), (4, 4.25), (4.6, 7)], 8))
    assert snap_start(loud, 4.0, 3.0).sec < 4.0


def test_continuous_speech_is_flagged(tmp_path):
    loud = Loudness(make_speech(tmp_path / "a.wav", [(0.5, 9.5)], 10))
    assert not snap_start(loud, 5.0, 4.98).clean
    assert not snap_end(loud, 5.0, 5.02).clean


def test_loud_music_bed_is_not_a_pause(tmp_path):
    loud = Loudness(make_speech(tmp_path / "a.wav", SPANS, 13, noise=0.1))
    assert not snap_end(loud, 8.0, 9.0).clean


def test_noise_gated_audio(tmp_path):
    """Jeda digital-hening dengan ekor gema -55 dB tetap dikenali sebagai jeda."""
    path = make_speech(tmp_path / "a.wav", SPANS, 13, noise=0)
    x, _ = sf.read(path)
    x[int(8.0 * RATE): int(8.6 * RATE)] += np.random.default_rng(1).normal(0, 0.0015, int(0.6 * RATE))
    sf.write(path, x, RATE)
    end = snap_end(Loudness(path), 8.0, 9.0)
    assert end.clean and end.sec == pytest.approx(8.35, abs=0.05)


def test_edges_of_file(loud):
    assert snap_start(loud, 1.0, None).sec >= 0
    assert snap_end(loud, 12.0, None).sec <= 13.0
