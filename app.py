#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LyricSync Studio — Giao diện Web tối giản + CLI.
Chỉ gồm 3 phần cốt lõi: Input nhạc + Input lời (tùy chọn) -> Verification -> Xuất file lời từng từ.
"""

import argparse
import json
import sys
import threading
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.aligner import build_lines_structure, format_word_lrc
from core.audio import check_ffmpeg, read_wav_float32
from core.hardware import detect_hardware
from core.pipeline import build_word_sync_payload, realign_with_edited_lyrics, run_sync_pipeline
from core.verifier import verify_alignment

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
OUTPUTS_DIR = APP_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

JOBS: Dict[str, Dict[str, Any]] = {}


def _safe_filename(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in " -_.") else "_" for ch in name).strip()
    return cleaned or "lyric_sync"


def create_app():
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="LyricSync Studio")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/hardware")
    def get_hardware():
        hw = detect_hardware()
        return hw.to_dict()

    @app.post("/api/sync")
    async def start_sync(
        audio: UploadFile = File(...),
        lyrics_text: str = Form(""),
        lyric_mode: str = Form("auto"),
        lyrics_file: Optional[UploadFile] = File(None),
    ):
        raw_audio = await audio.read()
        if not raw_audio:
            raise HTTPException(status_code=400, detail="File nhạc bị rỗng.")

        combined_lyrics = (lyrics_text or "").strip()
        if lyrics_file is not None and lyrics_file.filename:
            raw_lrc = await lyrics_file.read()
            if raw_lrc:
                combined_lyrics = raw_lrc.decode("utf-8-sig", errors="replace").strip()

        safe_lyric_mode = lyric_mode if lyric_mode in ("auto", "exact", "smart_mix") else "auto"

        orig_name = Path(audio.filename or "song.mp3").name
        stem = _safe_filename(Path(orig_name).stem)
        ext = Path(orig_name).suffix.lower() or ".mp3"

        job_id = uuid.uuid4().hex[:10]
        job_dir = OUTPUTS_DIR / f"{stem}_{job_id}"
        job_dir.mkdir(parents=True, exist_ok=True)
        media_path = job_dir / f"{stem}{ext}"
        media_path.write_bytes(raw_audio)

        JOBS[job_id] = {
            "state": "processing",
            "progress": 0.04,
            "message": "Đang khởi tạo tiến trình...",
            "dir": str(job_dir),
            "song": stem,
            "result": None,
        }

        def worker():
            try:
                def on_prog(pct: float, msg: str) -> None:
                    JOBS[job_id]["progress"] = round(pct, 4)
                    JOBS[job_id]["message"] = msg

                res = run_sync_pipeline(
                    media_path=media_path,
                    out_dir=job_dir,
                    lyrics_text=combined_lyrics,
                    model_key="vi",
                    use_demucs=True,
                    lead_offset_ms=-30.0,
                    lyric_mode=safe_lyric_mode,
                    progress_cb=on_prog,
                )
                JOBS[job_id]["result"] = res
                JOBS[job_id]["state"] = "ready"
                JOBS[job_id]["progress"] = 1.0
            except Exception as exc:
                JOBS[job_id]["state"] = "error"
                JOBS[job_id]["message"] = str(exc)

        threading.Thread(target=worker, daemon=True).start()
        return {"job_id": job_id}

    @app.get("/api/status/{job_id}")
    def job_status(job_id: str):
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên xử lý.")
        out: Dict[str, Any] = {
            "state": job["state"],
            "progress": job["progress"],
            "message": job["message"],
        }
        if job["state"] == "ready" and job["result"]:
            out["payload"] = job["result"]["payload"]
            out["peaks"] = job["result"]["peaks"]
            out["audio_url"] = f"/api/audio/{job_id}"
        return JSONResponse(out)

    @app.get("/api/audio/{job_id}")
    def get_audio(job_id: str):
        job = JOBS.get(job_id)
        if not job or not job.get("result"):
            raise HTTPException(status_code=404, detail="Chưa có file âm thanh nghe thử.")
        p = Path(job["result"]["preview_audio"])
        if not p.exists():
            raise HTTPException(status_code=404, detail="File âm thanh không tồn tại.")
        mt = "audio/mp4" if p.suffix.lower() == ".m4a" else "audio/mpeg"
        return FileResponse(str(p), media_type=mt)

    @app.post("/api/reverify/{job_id}")
    async def reverify_job(job_id: str, body: Dict[str, Any]):
        """Chạy lại Verification ngay khi người dùng chỉnh offset hoặc sửa từ trước khi tải."""
        job = JOBS.get(job_id)
        if not job or not job.get("result"):
            raise HTTPException(status_code=404, detail="Không tìm thấy kết quả để kiểm định lại.")

        res = job["result"]
        prev_payload = res["payload"]
        words: List[Dict[str, Any]] = body.get("words") or prev_payload["words"]
        offset_ms = float(body.get("offset_ms", 0.0))
        duration = float(prev_payload["duration"])

        adjusted: List[Dict[str, Any]] = []
        shift = offset_ms / 1000.0
        for w in words:
            s = max(0.0, min(duration, float(w["start"]) + shift))
            e = max(s + 0.04, min(duration, float(w["end"]) + shift))
            entry: Dict[str, Any] = {
                "id": int(w["id"]),
                "line": int(w.get("line", 1)),
                "track": int(w.get("track", 1)),
                "text": str(w["text"]).strip(),
                "start": round(s, 3),
                "end": round(e, 3),
                "confidence": round(float(w.get("confidence", 0.5)), 3),
                "vocal_rms": round(float(w.get("vocal_rms", 0.5)), 3),
            }
            if w.get("source"):
                entry["source"] = str(w["source"])
            adjusted.append(entry)

        vocal_samples = None
        sr = 16000
        vw = Path(res["vocals_wav"])
        if vw.exists():
            vocal_samples, sr, _ = read_wav_float32(vw)

        verification = verify_alignment(adjusted, duration=duration, vocal_samples=vocal_samples, sr=sr)
        hw = detect_hardware()
        meta = dict(prev_payload.get("meta", {}))
        meta["manual_offset_ms"] = offset_ms

        new_payload = build_word_sync_payload(
            song_name=prev_payload["song"],
            duration=duration,
            mode=prev_payload["mode"],
            words=adjusted,
            verification=verification,
            hw=hw,
            extra_meta=meta,
        )

        json_path = Path(res["json_path"])
        lrc_path = Path(res["lrc_path"])
        json_path.write_text(json.dumps(new_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        lrc_path.write_text(format_word_lrc(new_payload["song"], adjusted), encoding="utf-8")
        res["payload"] = new_payload
        return JSONResponse({"payload": new_payload})

    @app.post("/api/realign/{job_id}")
    async def realign_job(job_id: str, body: Dict[str, Any]):
        """Nhận lời người dùng sửa trực tiếp, căn lại CTC 20ms trên track giọng sạch & kiểm định lại (~2-3s)."""
        job = JOBS.get(job_id)
        if not job or not job.get("result"):
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên xử lý để căn lại lời.")

        lyrics_text = str(body.get("lyrics_text") or "").strip()
        if not lyrics_text:
            raise HTTPException(status_code=400, detail="Lời bài hát không được để trống.")

        res = job["result"]
        prev_payload = res["payload"]
        vocals_wav = Path(res["vocals_wav"])
        if not vocals_wav.exists():
            raise HTTPException(status_code=404, detail="Không tìm thấy file giọng hát đã tách để căn lại.")

        try:
            new_payload = realign_with_edited_lyrics(
                vocals_wav=vocals_wav,
                lyrics_text=lyrics_text,
                song_name=prev_payload["song"],
                duration=float(prev_payload["duration"]),
                out_json=Path(res["json_path"]),
                out_lrc=Path(res["lrc_path"]),
                model_key="vi",
                lead_offset_ms=float(prev_payload.get("meta", {}).get("lead_offset_ms", -30.0)),
                prev_meta=prev_payload.get("meta", {}),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Lỗi khi căn lại lời: {exc}")

        res["payload"] = new_payload
        return JSONResponse({"payload": new_payload})

    @app.get("/api/download/{job_id}")
    def download_output(job_id: str, fmt: str = "json", force: bool = False):
        job = JOBS.get(job_id)
        if not job or not job.get("result"):
            raise HTTPException(status_code=404, detail="Chưa có file kết quả.")

        payload = job["result"]["payload"]
        ver = payload.get("verification", {})
        if ver.get("status") == "FAIL" and not force:
            raise HTTPException(
                status_code=409,
                detail="File chưa đạt cổng kiểm định Verification. Hãy sửa hoặc xác nhận tải cưỡng bức.",
            )

        song = _safe_filename(payload["song"])
        if fmt == "lrc":
            p = Path(job["result"]["lrc_path"])
            return FileResponse(str(p), media_type="text/plain; charset=utf-8", filename=f"{song}_word_sync.lrc")
        p = Path(job["result"]["json_path"])
        return FileResponse(str(p), media_type="application/json; charset=utf-8", filename=f"{song}_word_sync.json")

    return app


def run_cli(args: argparse.Namespace) -> None:
    media = Path(args.cli).resolve()
    lyrics_text = Path(args.lyrics).resolve().read_text(encoding="utf-8-sig") if args.lyrics else ""
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (OUTPUTS_DIR / _safe_filename(media.stem))
    res = run_sync_pipeline(
        media_path=media,
        out_dir=out_dir,
        lyrics_text=lyrics_text,
        model_key=args.model,
        use_demucs=not args.no_demucs,
        lyric_mode=args.lyric_mode,
        progress_cb=lambda p, m: print(f"[{int(p*100):3d}%] {m}", flush=True),
    )
    ver = res["payload"]["verification"]
    print(f"\nVerification: {ver['status']} ({ver['score']}/100) — {ver['summary']}")
    for chk in ver["checks"]:
        print(f"  [{chk['status']:4s}] {chk['label']}: {chk['detail']}")
    print(f"Output JSON: {res['json_path']}")


def main() -> None:
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(encoding="utf-8", errors="replace")
                except Exception:
                    pass

    parser = argparse.ArgumentParser(description="LyricSync Studio — Đồng bộ lời từng từ tối giản + Verification")
    parser.add_argument("--cli", metavar="AUDIO_FILE", help="Chạy trực tiếp qua dòng lệnh thay vì mở Web UI")
    parser.add_argument("--lyrics", help="File lời bài hát (.txt hoặc .lrc, bỏ trống = tự nghe lời)")
    parser.add_argument("-o", "--output-dir", help="Thư mục lưu file kết quả")
    parser.add_argument("--model", default="vi", choices=["vi", "mms"])
    parser.add_argument("--lyric-mode", default="auto", choices=["auto", "exact", "smart_mix"])
    parser.add_argument("--no-demucs", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    check_ffmpeg()
    if args.cli:
        run_cli(args)
        return

    import uvicorn

    hw = detect_hardware()
    app = create_app()
    url = f"http://{args.host}:{args.port}"
    print("=" * 64)
    print(f"  LyricSync Studio  |  {hw.device_label}  |  {url}")
    print(f"  {hw.note}")
    print("  Nhấn Ctrl + C để dừng.")
    print("=" * 64)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
