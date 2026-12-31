import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import soundfile as sf

from pipeline.boundaries import Loudness
from pipeline.common import PipelineError
from pipeline.models import CandidatesFile, LLMSelection
from pipeline.select_clips import (
    Resolver, ask_claude, build_prompt, rank_candidates, render_transcript, select_clips,
)
from tests.conftest import llm_clip


@pytest.fixture
def resolver(talk, request_30_60):
    source, transcript = talk
    return Resolver(transcript, Loudness(Path(source.audio_path)), request_30_60)


def test_valid_clip_keeps_first_and_last_sentence_whole(resolver):
    c = resolver.resolve(llm_clip("u0003", "u0010"))  # 11.0 - 50.0
    assert 10.0 <= c.clip_range.start_sec <= 11.0 and 50.0 <= c.clip_range.end_sec <= 51.0
    assert c.boundary.start_clean and c.boundary.end_clean and c.warnings == []
    assert c.duration_sec == pytest.approx(c.clip_range.end_sec - c.clip_range.start_sec, abs=0.011)


def test_long_tail_is_trimmed_but_punchline_kept(resolver):
    c = resolver.resolve(llm_clip("u0001", "u0016", punch="u0010"))  # 80 dtk, batas 60
    assert c.duration_sec <= 60 and c.last_utterance >= "u0010"


def test_short_clip_gets_context_before_it(resolver):
    c = resolver.resolve(llm_clip("u0010", "u0013"))  # 19 dtk, target 30
    assert c.duration_sec >= 30 and c.last_utterance == "u0013" and c.first_utterance < "u0010"


def test_punchline_after_end_extends_the_clip(resolver):
    assert resolver.resolve(llm_clip("u0001", "u0007", punch="u0008")).last_utterance == "u0008"


@pytest.mark.parametrize("clip, reason", [
    (llm_clip("u0001", "u9999"), "tidak ada"),
    (llm_clip("u0001", "u0030"), "melebihi"),
    (llm_clip("u0005", "u0012", hook="u0002"), "urutan"),
    (llm_clip("u0001", "u0002"), "di bawah batas"),
])
def test_invalid_clips_are_rejected_with_reason(resolver, clip, reason):
    assert reason in resolver.resolve(clip)


def test_vibe_mismatch_is_rejected(resolver):
    resolver.request = resolver.request.model_copy(update={"vibe": "scary"})
    assert "vibe" in resolver.resolve(llm_clip("u0001", "u0008"))


def test_ranking_drops_overlaps_and_uses_spares(resolver):
    kept, rejected = rank_candidates(LLMSelection(clips=[
        llm_clip("u0001", "u0008", score=6, title="tumpang"), llm_clip("u0005", "u0012", score=9, title="terbaik"),
        llm_clip("u0001", "u9999", score=10, title="rusak"), llm_clip("u0020", "u0027", score=7, title="cadangan"),
    ]), resolver, 2)
    assert [(c.id, c.title) for c in kept] == [("c1", "terbaik"), ("c2", "cadangan")]
    assert {r.title for r in rejected} == {"tumpang", "rusak"}


def test_prompt_marks_pauses_and_limits(talk, request_30_60):
    source, transcript = talk
    utts = transcript.utterances[:2]
    utts[1].start += 2
    assert "(jeda 3.0 dtk)" in render_transcript(utts)
    prompt = build_prompt(source, transcript, request_30_60)
    assert "antara 30 dan 60 detik" in prompt and "paling banyak 4 clip" in prompt


def test_manual_flow_writes_request_then_cuts_previews(talk, request_30_60, tmp_path):
    source, transcript = talk
    args = (source, transcript, tmp_path / "t.json", request_30_60, tmp_path / "cache", tmp_path / "out")
    with pytest.raises(PipelineError, match="Menunggu pilihan manual"):
        select_clips(*args, selector="manual")
    folder = tmp_path / "out" / source.video_id
    [asked] = folder.glob("selection_request.*.md")
    answer = folder / asked.name.replace("selection_request.", "selection.").replace(".md", ".json")
    answer.write_text(LLMSelection(clips=[llm_clip("u0003", "u0010"), llm_clip("u0020", "u0027")]).model_dump_json())

    _, path = select_clips(*args, selector="manual")
    saved = CandidatesFile.model_validate_json(path.read_text())
    assert [c.id for c in saved.candidates] == ["c1", "c2"]
    for c in saved.candidates:
        wav = sf.info(folder / c.preview_audio)
        assert wav.duration == pytest.approx(c.duration_sec, abs=0.03)
        assert (wav.samplerate, wav.channels) == (48000, 2)


# --- Kontrak dengan Claude API: SDK asli, server tiruan ---------------------
@pytest.fixture
def fake_api(monkeypatch):
    state = {"replies": [], "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            state["requests"].append((self.path, dict(self.headers), body))
            status, stop, text = state["replies"].pop(0)
            if status != 200:
                payload = json.dumps({"type": "error", "error": {"type": "x", "message": text}}).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
            else:
                events = [
                    {"type": "message_start", "message": {
                        "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"], "content": [],
                        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 9, "output_tokens": 1}}},
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
                    {"type": "content_block_stop", "index": 0},
                    {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                     "usage": {"output_tokens": 5}},
                    {"type": "message_stop"},
                ]
                payload = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args): ...

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    yield state
    server.shutdown()


GOOD = LLMSelection(clips=[llm_clip("u0003", "u0010")]).model_dump_json()


def test_claude_request_shape_and_parsing(fake_api):
    fake_api["replies"] = [(200, "end_turn", GOOD)]
    assert ask_claude("halo", "claude-opus-5-6", "medium").clips[0].start_utterance == "u0003"
    _, headers, body = fake_api["requests"][0]
    assert body["stream"] is True and body["model"] == "claude-opus-5-6" and body["fallbacks"] == "default"
    assert body["output_config"]["effort"] == "medium"
    assert body["output_config"]["format"]["type"] == "json_schema"
    beta = {k.lower(): v for k, v in headers.items()}["anthropic-beta"]
    assert "server-side-fallback-2026-07-01" in beta


@pytest.mark.parametrize("bad", [(200, "schema_enforcement_failed", ""), (200, "end_turn", '{"clips": [{"title":')])
def test_bad_output_is_retried_once(fake_api, bad):
    fake_api["replies"] = [bad, (200, "end_turn", GOOD)]
    assert ask_claude("halo", "claude-opus-5-6", "low").clips
    fake_api["replies"] = [bad, bad]
    with pytest.raises(PipelineError, match="tidak menghasilkan pilihan yang valid"):
        ask_claude("halo", "claude-opus-5-6", "low")


@pytest.mark.parametrize("reply, message", [
    ((200, "refusal", ""), "menolak memproses"), ((200, "max_tokens", GOOD[:80]), "terpotong"),
    ((401, None, "invalid x-api-key"), "menolak kredensial"), ((404, None, "model: x"), "tidak ditemukan"),
])
def test_api_failures_are_explained(fake_api, reply, message):
    fake_api["replies"] = [reply]
    with pytest.raises(PipelineError, match=message):
        ask_claude("halo", "claude-opus-5-6", "low")
    assert len(fake_api["requests"]) == 1  # tidak diulang, jadi tidak ditagih dua kali


def test_missing_credentials(monkeypatch, tmp_path):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")
    with pytest.raises(PipelineError, match="Kredensial"):
        ask_claude("halo", "claude-opus-5-6", "low")
