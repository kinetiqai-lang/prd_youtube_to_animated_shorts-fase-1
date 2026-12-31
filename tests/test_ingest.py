import functools
import http.server
import subprocess
import threading

import numpy as np
import pytest
import soundfile as sf

from pipeline import ingest as mod
from pipeline.common import PipelineError
from pipeline.ingest import friendly_ytdlp_error, ingest, parse_youtube_id
from tests.conftest import make_speech

VID = "dQw4w9WgXcQ"


@pytest.mark.parametrize("url", [
    f"https://www.youtube.com/watch?v={VID}", f"https://youtube.com/watch?list=PL1&v={VID}&t=42s",
    f"https://youtu.be/{VID}?si=abc", f"https://m.youtube.com/shorts/{VID}", f"https://www.youtube.com/live/{VID}",
    f"youtube.com/watch?v={VID}",
])
def test_parse_valid_urls(url):
    assert parse_youtube_id(url) == VID


@pytest.mark.parametrize("url", [
    "https://vimeo.com/12345", f"https://evil.com/watch?v={VID}", "https://youtube.com/watch?v=short",
    "https://youtube.com/playlist?list=PL1", "https://youtube.com/@channel", "tidakada.mp4", "https://youtube.com/",
    f"https://youtube.com.evil.com/watch?v={VID}", "https://youtube.com/watch?v=../../etc/pw",
])
def test_parse_rejects_non_videos(url):
    with pytest.raises(PipelineError):
        parse_youtube_id(url)


@pytest.mark.parametrize("raw, expected", [
    ("ERROR: [youtube] x: Sign in to confirm you’re not a bot. Use --cookies", "verifikasi bot"),
    ("Sign in to confirm your age. This video may be inappropriate", "dibatasi umur"),
    ("HTTP Error 429: Too Many Requests", "rate limit"),
    ("Private video. Sign in if you've been granted access", "privat"),
    ("sesuatu yang baru", "sesuatu yang baru"),
])
def test_friendly_errors(raw, expected):
    err = friendly_ytdlp_error(Exception(raw))
    assert expected in str(err) and err.hint


def test_local_file_is_ingested_and_cached(tmp_path, monkeypatch):
    clip = make_speech(tmp_path / "Podcast Ku!.wav", [(1, 5)], 20)
    first = ingest(str(clip), tmp_path / "cache", "own")
    audio = sf.info(first.audio_path)
    assert (audio.samplerate, audio.channels) == (16000, 1)
    assert audio.duration == pytest.approx(20, abs=0.05)
    assert first.video_id.startswith("local-podcast-ku-")

    monkeypatch.setattr(mod, "extract_audio", lambda *a: pytest.fail("cache tidak dipakai"))
    moved = clip.rename(tmp_path / "Podcast Ku!.moved.wav")
    # Nama berubah berarti slug berubah, tetapi file yang sama di nama yang sama memakai cache.
    moved = moved.rename(clip)
    assert ingest(str(moved), tmp_path / "cache", "licensed").rights == "licensed"


def test_audio_timeline_matches_video_when_audio_starts_late(tmp_path):
    """Audio yang mulai 2 dtk setelah video harus diberi hening, bukan bergeser."""
    beep = make_speech(tmp_path / "a.wav", [(0, 1)], 18)
    video = tmp_path / "late.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=10:d=20", "-itsoffset", "2",
                    "-i", str(beep), "-map", "0:v", "-map", "1:a", "-c:a", "flac", str(video)], check=True)
    x, rate = sf.read(ingest(str(video), tmp_path / "cache", "own").audio_path)
    onset = np.flatnonzero(np.abs(x) > 0.05)[0] / rate
    assert onset == pytest.approx(2.0, abs=0.05)


def test_duration_limits(tmp_path):
    with pytest.raises(PipelineError, match="minimal 15"):
        ingest(str(make_speech(tmp_path / "s.wav", [(0, 1)], 5)), tmp_path / "cache", "own")
    with pytest.raises(PipelineError, match="melebihi batas"):
        ingest(str(make_speech(tmp_path / "l.wav", [(0, 1)], 90)), tmp_path / "cache", "own", max_source_min=1)


def test_video_without_audio(tmp_path):
    video = tmp_path / "mute.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=5:d=20", str(video)], check=True)
    with pytest.raises(PipelineError, match="tidak punya stream audio"):
        ingest(str(video), tmp_path / "cache", "own")


@pytest.fixture
def media_server(tmp_path):
    root = tmp_path / "www"
    root.mkdir()
    make_speech(root / "talk.wav", [(1, 5)], 20)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    handler.log_message = lambda *a: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.handle_error = lambda *a: None  # yt-dlp memutus koneksi lebih awal saat hanya membaca metadata
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/talk.wav"
    server.shutdown()


def test_real_ytdlp_download_with_our_options(media_server, tmp_path):
    """yt-dlp sungguhan dengan opsi kita; hanya situsnya yang diganti server lokal."""
    folder = tmp_path / "dl"
    folder.mkdir()
    info, media = mod._fetch(media_server, folder, "own", 180, None)
    assert media.name == "media.wav" and sf.info(media).duration == pytest.approx(20, abs=0.05)


def test_cc_claim_is_checked_against_metadata(media_server, tmp_path):
    with pytest.raises(PipelineError, match="tidak berlabel Creative Commons"):
        mod._fetch(media_server, tmp_path, "cc", 180, None)
