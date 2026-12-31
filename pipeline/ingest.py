"""Tahap 1: URL YouTube / file lokal -> media asli + audio.wav 16 kHz mono."""
from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yt_dlp

from .common import PipelineError, ffmpeg, fmt_time, log, probe, write_model
from .models import MIN_CLIP_SEC, Rights, SourceInfo

_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "www.youtube-nocookie.com"}
_LOCAL_HINT = "Alternatif: unduh videonya sendiri lalu jalankan dengan path file lokal."

# (potongan pesan yt-dlp, penjelasan, saran). Urutan penting: yang spesifik lebih dulu.
_YTDLP_ERRORS = [
    ("not a bot", "YouTube meminta verifikasi bot untuk koneksi ini.",
     "Coba `--cookies-from-browser chrome` (atau firefox/edge). " + _LOCAL_HINT),
    ("confirm your age", "Video dibatasi umur.",
     "Coba `--cookies-from-browser chrome` dengan akun yang sudah terverifikasi umur. " + _LOCAL_HINT),
    ("age-restricted", "Video dibatasi umur.",
     "Coba `--cookies-from-browser chrome` dengan akun yang sudah terverifikasi umur. " + _LOCAL_HINT),
    ("429", "YouTube membatasi jumlah permintaan (rate limit).", "Tunggu beberapa menit lalu coba lagi. " + _LOCAL_HINT),
    ("rate-limited", "YouTube membatasi jumlah permintaan (rate limit).", "Tunggu sekitar satu jam lalu coba lagi. " + _LOCAL_HINT),
    ("private video", "Video ini privat.", _LOCAL_HINT),
    ("members-only", "Video ini khusus member channel.", _LOCAL_HINT),
    ("available in your country", "Video tidak tersedia di negara/koneksi ini.", _LOCAL_HINT),
    ("video unavailable", "Video tidak tersedia (dihapus atau diblokir).", None),
    ("requested format is not available", "yt-dlp tidak mendapat format audio.",
     "Perbarui yt-dlp (`uv lock --upgrade-package yt-dlp && uv sync`) dan pasang Deno atau Node.js 22+."),
    ("unable to download", "Tidak bisa menghubungi YouTube.", "Periksa koneksi internet/proxy. " + _LOCAL_HINT),
]


def parse_youtube_id(url: str) -> str:
    """Ambil video_id dari berbagai bentuk URL YouTube; tolak selain video tunggal."""
    parsed = urlparse(url if "://" in url else f"https://{url}")
    host = (parsed.hostname or "").lower()
    parts = [p for p in parsed.path.split("/") if p]
    video_id = None
    if host == "youtu.be" and parts:
        video_id = parts[0]
    elif host in _HOSTS:
        if parts[:1] == ["watch"]:
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        elif len(parts) >= 2 and parts[0] in {"shorts", "live", "embed", "v"}:
            video_id = parts[1]
        elif parts and (parts[0] in {"playlist", "channel", "c", "user"} or parts[0].startswith("@")):
            raise PipelineError("URL playlist/channel belum didukung di MVP.", "Pakai URL satu video.")
    if not video_id or not _ID.fullmatch(video_id):
        raise PipelineError(f"Bukan URL video YouTube atau file yang ada: {url}")
    return video_id


def friendly_ytdlp_error(exc: Exception) -> PipelineError:
    raw = re.sub(r"\x1b\[[0-9;]*m", "", str(exc)).strip()
    lowered = raw.lower()
    for needle, message, hint in _YTDLP_ERRORS:
        if needle in lowered:
            return PipelineError(f"{message}\n  yt-dlp: {raw.splitlines()[0][:200]}", hint)
    return PipelineError(f"yt-dlp gagal: {raw[:500]}", _LOCAL_HINT)


def _local_id(path: Path) -> str:
    """ID stabil berdasarkan isi (ukuran + 1 MB awal/akhir), bukan nama file saja."""
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    with path.open("rb") as f:
        digest.update(f.read(1 << 20))
        f.seek(max(0, size - (1 << 20)))
        digest.update(f.read(1 << 20))
    slug = re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")[:24] or "file"
    return f"local-{slug}-{digest.hexdigest()[:10]}"


def _check_duration(duration: float, max_source_min: float) -> None:
    if duration < MIN_CLIP_SEC:
        raise PipelineError(f"Durasi sumber hanya {duration:.0f} dtk; minimal {MIN_CLIP_SEC:.0f} dtk.")
    if duration > max_source_min * 60:
        raise PipelineError(
            f"Durasi sumber {fmt_time(duration)} melebihi batas {max_source_min:.0f} menit.",
            "Naikkan dengan `--max-source-min` bila memang diinginkan.",
        )


def _check_rights(rights: Rights, license_label: str | None) -> None:
    if rights == "cc" and "creative commons" not in (license_label or "").lower():
        raise PipelineError(
            "Video ini tidak berlabel Creative Commons di YouTube.",
            "Pakai `--rights licensed` hanya bila kamu memang punya izin dari pemiliknya.",
        )


class _YtLogger:
    def debug(self, msg: str) -> None: ...
    def info(self, msg: str) -> None: ...
    def error(self, msg: str) -> None: ...  # sudah diangkat sebagai exception

    def warning(self, msg: str) -> None:
        log(f"  yt-dlp: {msg.splitlines()[0][:160]}")


def _ytdlp_options(folder: Path, cookies_from_browser: str | None) -> dict:
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(folder / "media.%(ext)s"),
        "noplaylist": True,
        "noprogress": True,
        "logger": _YtLogger(),
        "retries": 5,
        "fragment_retries": 5,
        "socket_timeout": 30,
        # YouTube butuh runtime JavaScript; pakai yang mana pun yang terpasang.
        "js_runtimes": {"deno": {}, "node": {}, "bun": {}, "quickjs": {}},
    }
    if cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser,)
    return opts


def _fetch(url: str, folder: Path, rights: Rights, max_source_min: float, cookies: str | None) -> tuple[dict, Path]:
    """Periksa metadata dulu (durasi, live, lisensi), baru unduh audionya."""
    try:
        with yt_dlp.YoutubeDL(_ytdlp_options(folder, cookies)) as ydl:
            info = ydl.extract_info(url, download=False)
            if info.get("live_status") in {"is_live", "is_upcoming", "post_live"}:
                raise PipelineError("Video masih live atau belum selesai diproses.", "Coba lagi setelah rekaman tersedia.")
            if info.get("duration"):
                _check_duration(info["duration"], max_source_min)
            _check_rights(rights, info.get("license"))
            log(f"  Mengunduh audio: {info.get('title')}")
            ydl.process_ie_result(info, download=True)
    except yt_dlp.utils.YoutubeDLError as exc:
        raise friendly_ytdlp_error(exc) from exc
    files = [p for p in folder.glob("media.*") if p.suffix not in {".part", ".ytdl"}]
    if not files:
        raise PipelineError("yt-dlp selesai tetapi file audio tidak ditemukan.")
    return info, files[0]


def extract_audio(media: Path, out: Path) -> None:
    # first_pts=0: bila audio mulai terlambat dari video, isi hening agar timeline tetap sama dengan media asli.
    tmp = out.with_name("audio.partial.wav")
    ffmpeg(
        ["-i", str(media), "-vn", "-map", "0:a:0", "-af", "aresample=16000:async=1:first_pts=0",
         "-ac", "1", "-c:a", "pcm_s16le", str(tmp)],
        "Ekstraksi audio",
    )
    tmp.replace(out)


def ingest(
    source: str,
    cache_root: Path,
    rights: Rights,
    *,
    max_source_min: float = 180,
    cookies_from_browser: str | None = None,
    force: bool = False,
) -> SourceInfo:
    local = Path(source).expanduser()
    is_local = local.is_file()
    video_id = _local_id(local) if is_local else parse_youtube_id(source)
    folder = cache_root / video_id
    meta_path, audio = folder / "source.json", folder / "audio.wav"

    if meta_path.exists() and not force:
        cached = SourceInfo.model_validate_json(meta_path.read_text(encoding="utf-8"))
        # Media lokal bisa saja dipindah; id berbasis isi menjamin file yang diberikan sekarang sama.
        cached.media_path = str(local.resolve()) if is_local else cached.media_path
        if audio.exists() and Path(cached.media_path).exists():
            if not is_local:
                _check_rights(rights, cached.license)
            cached.rights = rights
            _check_duration(cached.duration_sec, max_source_min)
            write_model(meta_path, cached)
            log(f"  Cache: {folder}")
            return cached

    folder.mkdir(parents=True, exist_ok=True)
    if is_local:
        media = local.resolve()
        info = {"title": local.stem}
    else:
        if shutil.which("ffmpeg") is None:
            raise PipelineError("`ffmpeg` tidak ditemukan.", "Pasang FFmpeg dan pastikan ada di PATH.")
        for old in folder.glob("media.*"):
            old.unlink()
        info, media = _fetch(
            f"https://www.youtube.com/watch?v={video_id}", folder, rights, max_source_min, cookies_from_browser
        )

    facts = probe(media)
    if not facts["has_audio"]:
        raise PipelineError(f"{media.name} tidak punya stream audio.")
    _check_duration(facts["duration"], max_source_min)
    extract_audio(media, audio)

    result = SourceInfo(
        video_id=video_id,
        source_url=None if is_local else f"https://www.youtube.com/watch?v={video_id}",
        title=info.get("title") or video_id,
        uploader=info.get("uploader"),
        duration_sec=round(facts["duration"], 3),
        license=info.get("license"),
        rights=rights,
        media_path=str(media.resolve()),
        audio_path=str(audio.resolve()),
    )
    write_model(meta_path, result)
    return result
