#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LyricSync Showcase Studio — Tool Web tối giản chạy cục bộ:
  1. Thả / chọn file video (.mp4, .mov, .mkv, .webm)
  2. Chọn phong cách & màu sắc (xem trước khung hình thật ngay lập tức)
  3. Bấm "Xuất Video" -> xem trực tiếp, tải file hoặc mở thư mục chứa video.
"""

import argparse
import socket
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Dict, Optional

APP_DIR = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path(__file__).resolve().parent
UI_DIR = TOOLS_DIR / "showcase_ui"
OUTPUTS_DIR = APP_DIR / "outputs"
TMP_UPLOADS_DIR = OUTPUTS_DIR / "_studio_uploads"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
TMP_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(TOOLS_DIR))

from polish_showcase import (
    DEFAULT_STYLE_THEME,
    THEMES,
    parse_hex_rgb,
    prepare_video_meta,
    render_preview_clip,
    render_preview_jpeg,
    render_showcase_style,
)
from video_accel import detect_video_hardware

VIDEOS: Dict[str, Dict[str, Any]] = {}
JOBS: Dict[str, Dict[str, Any]] = {}
PRELOADED_VIDEO_ID: Optional[str] = None

STYLES_META = [
    {"id": "apple3d", "name": "Apple 3D", "desc": "Nghiêng 3D thật · 3 góc máy · vệt sáng kính"},
    {"id": "neonbass", "name": "Neon Bass", "desc": "44 cột sóng nhạc FFT · giật nhịp trống · tia lửa"},
    {"id": "cinemafocus", "name": "Cinema Glass", "desc": "Nền mờ điện ảnh · phản chiếu mặt kính · spotlight"},
    {"id": "prismstage", "name": "Prism Stage", "desc": "Đèn sân khấu quét chéo · 3 vòng sóng âm lan tỏa"},
]

THEMES_META = [
    {"id": "arctic", "name": "Arctic Ice", "c1": "#38bdf8", "c2": "#3b82f6"},
    {"id": "cyber", "name": "Cyber Neon", "c1": "#ec4899", "c2": "#06b6d4"},
    {"id": "aurora", "name": "Aurora", "c1": "#10b981", "c2": "#8b5cf6"},
    {"id": "sakura", "name": "Sakura Gold", "c1": "#f472b6", "c2": "#fbbf24"},
    {"id": "sunset", "name": "Sunset Coral", "c1": "#fb7185", "c2": "#f97316"},
    {"id": "prism", "name": "Đổi màu nhạc", "c1": "#22d3ee", "c2": "#ec4899", "prism": True},
]

STYLE_SUFFIX = {
    "apple3d": "Apple3D",
    "neonbass": "NeonBass",
    "cinemafocus": "CinemaGlass",
    "prismstage": "PrismStage",
}


def _safe_stem(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in " -_") else "_" for ch in name).strip()
    return cleaned or "video"


def _register_video(path: Path, display_name: str) -> Dict[str, Any]:
    meta = prepare_video_meta(path)
    vid_id = uuid.uuid4().hex[:10]
    info = {
        "video_id": vid_id,
        "filename": display_name,
        "path": str(path),
        "width": meta["src_w"],
        "height": meta["src_h"],
        "duration": round(float(meta["dur"]), 2),
        "fps": round(float(meta["src_fps"]), 2),
        "meta": meta,
    }
    VIDEOS[vid_id] = info
    return {k: v for k, v in info.items() if k != "meta" and k != "path"}


def create_app():
    from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
    from fastapi.responses import FileResponse, HTMLResponse, Response
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="Showcase Video Studio")
    app.mount("/ui", StaticFiles(directory=str(UI_DIR)), name="ui")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTMLResponse((UI_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/config")
    def get_config():
        preloaded = None
        if PRELOADED_VIDEO_ID and PRELOADED_VIDEO_ID in VIDEOS:
            v = VIDEOS[PRELOADED_VIDEO_ID]
            preloaded = {k: val for k, val in v.items() if k not in ("meta", "path")}
        return {
            "styles": STYLES_META,
            "themes": THEMES_META,
            "defaults": DEFAULT_STYLE_THEME,
            "preloaded": preloaded,
            "outputs_dir": str(OUTPUTS_DIR),
            "hardware": detect_video_hardware().to_dict(),
        }

    @app.post("/api/upload")
    async def upload_video(video: UploadFile = File(...)):
        orig = Path(video.filename or "clip.mp4").name
        ext = Path(orig).suffix.lower()
        if ext not in (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"):
            raise HTTPException(status_code=400, detail="Chỉ hỗ trợ file video (.mp4, .mov, .mkv, .webm).")
        stem = _safe_stem(Path(orig).stem)
        dest = TMP_UPLOADS_DIR / f"{stem}_{uuid.uuid4().hex[:6]}{ext}"
        with dest.open("wb") as fp:
            while True:
                chunk = await video.read(1024 * 1024)
                if not chunk:
                    break
                fp.write(chunk)
        if dest.stat().st_size < 1024:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="File video bị rỗng hoặc hỏng.")
        try:
            return _register_video(dest, orig)
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Không đọc được video: {exc}")

    @app.get("/api/preview/{video_id}")
    def get_preview(
        video_id: str,
        style: str = Query("apple3d"),
        theme: str = Query("arctic"),
        t: float = Query(2.0),
        c1: str = Query("#38bdf8"),
        c2: str = Query("#ec4899"),
    ):
        v = VIDEOS.get(video_id)
        if not v:
            raise HTTPException(status_code=404, detail="Không tìm thấy video.")
        safe_style = style if style in STYLE_SUFFIX else "apple3d"
        safe_theme = theme if (theme == "custom" or theme in THEMES) else DEFAULT_STYLE_THEME[safe_style]
        custom_cols = (parse_hex_rgb(c1), parse_hex_rgb(c2)) if safe_theme == "custom" else None
        try:
            jpeg = render_preview_jpeg(
                input_path=Path(v["path"]),
                style=safe_style,
                theme=safe_theme,
                time_sec=t,
                custom_colors=custom_cols,
                meta=v["meta"],
                out_w=960,
                out_h=540,
            )
            return Response(content=jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Lỗi dựng ảnh xem trước: {exc}")

    @app.get("/api/preview-video/{video_id}")
    def get_preview_video(
        video_id: str,
        style: str = Query("apple3d"),
        theme: str = Query("arctic"),
        t: float = Query(0.0),
        dur: float = Query(4.0),
        c1: str = Query("#38bdf8"),
        c2: str = Query("#ec4899"),
    ):
        v = VIDEOS.get(video_id)
        if not v:
            raise HTTPException(status_code=404, detail="Không tìm thấy video.")
        safe_style = style if style in STYLE_SUFFIX else "apple3d"
        safe_theme = theme if (theme == "custom" or theme in THEMES) else DEFAULT_STYLE_THEME[safe_style]
        custom_cols = (parse_hex_rgb(c1), parse_hex_rgb(c2)) if safe_theme == "custom" else None
        clip_dur = max(2.0, min(6.0, float(dur)))
        preview_mp4 = TMP_UPLOADS_DIR / f"prev_{video_id}_{uuid.uuid4().hex[:6]}.mp4"
        try:
            render_preview_clip(
                input_path=Path(v["path"]),
                output_path=preview_mp4,
                style=safe_style,
                theme=safe_theme,
                start_sec=t,
                clip_dur=clip_dur,
                custom_colors=custom_cols,
                meta=v["meta"],
                out_w=854,
                out_h=480,
                out_fps=24,
            )
            data = preview_mp4.read_bytes()
            preview_mp4.unlink(missing_ok=True)
            return Response(content=data, media_type="video/mp4", headers={"Cache-Control": "no-store"})
        except Exception as exc:
            preview_mp4.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail=f"Lỗi tạo video xem trước: {exc}")

    @app.post("/api/render")
    def start_render(req: Dict[str, Any] = Body(...)):
        video_id = str(req.get("video_id") or "")
        style = str(req.get("style") or "apple3d")
        theme = str(req.get("theme") or "arctic")
        c1 = str(req.get("c1") or "#38bdf8")
        c2 = str(req.get("c2") or "#ec4899")
        fps_req = int(req.get("fps") or 60)
        height_req = int(req.get("height") or 1080)

        v = VIDEOS.get(video_id)
        if not v:
            raise HTTPException(status_code=404, detail="Vui lòng chọn video trước.")
        safe_style = style if style in STYLE_SUFFIX else "apple3d"
        safe_theme = theme if (theme == "custom" or theme in THEMES) else DEFAULT_STYLE_THEME[safe_style]
        out_fps = 30 if fps_req <= 30 else 60
        out_h = 720 if height_req <= 720 else 1080
        out_w = 1280 if out_h == 720 else 1920
        custom_cols = (parse_hex_rgb(c1), parse_hex_rgb(c2)) if safe_theme == "custom" else None

        stem = _safe_stem(Path(v["filename"]).stem)
        th_label = "Custom" if safe_theme == "custom" else THEMES[safe_theme]["label"]
        job_id = uuid.uuid4().hex[:10]
        out_name = f"{stem}_{STYLE_SUFFIX[safe_style]}_{th_label}_{out_h}p{out_fps}.mp4"
        out_path = OUTPUTS_DIR / out_name
        if out_path.exists():
            out_name = f"{stem}_{STYLE_SUFFIX[safe_style]}_{th_label}_{out_h}p{out_fps}_{job_id[:4]}.mp4"
            out_path = OUTPUTS_DIR / out_name

        t_start = time.perf_counter()
        JOBS[job_id] = {
            "state": "processing",
            "progress": 0.02,
            "done_frames": 0,
            "total_frames": max(1, int(round(v["duration"] * out_fps))),
            "eta_sec": None,
            "message": "Đang phân tích âm thanh & khởi tạo...",
            "output_name": out_name,
            "output_path": str(out_path),
            "size_mb": 0.0,
        }

        def worker():
            try:
                def on_prog(done: int, total: int) -> None:
                    elapsed = max(0.1, time.perf_counter() - t_start)
                    pct = min(0.99, done / float(max(1, total)))
                    fps_now = done / elapsed
                    eta = max(0, int((total - done) / max(0.5, fps_now)))
                    JOBS[job_id]["done_frames"] = done
                    JOBS[job_id]["total_frames"] = total
                    JOBS[job_id]["progress"] = round(pct, 4)
                    JOBS[job_id]["eta_sec"] = eta
                    JOBS[job_id]["message"] = f"Đang xuất khung hình {done}/{total} ({fps_now:.1f} fps)..."

                render_showcase_style(
                    input_path=Path(v["path"]),
                    output_path=out_path,
                    style=safe_style,
                    theme=safe_theme,
                    out_w=out_w,
                    out_h=out_h,
                    out_fps=out_fps,
                    custom_colors=custom_cols,
                    progress_cb=on_prog,
                )
                JOBS[job_id]["size_mb"] = round(out_path.stat().st_size / (1024 * 1024), 2)
                JOBS[job_id]["progress"] = 1.0
                JOBS[job_id]["eta_sec"] = 0
                JOBS[job_id]["state"] = "ready"
                JOBS[job_id]["message"] = f"Hoàn tất trong {time.perf_counter() - t_start:.1f}s!"
            except Exception as exc:
                JOBS[job_id]["state"] = "error"
                JOBS[job_id]["message"] = f"Lỗi xuất video: {exc}"

        threading.Thread(target=worker, daemon=True).start()
        return {"job_id": job_id}

    @app.get("/api/render/{job_id}")
    def render_status(job_id: str):
        j = JOBS.get(job_id)
        if not j:
            raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình.")
        return {
            **j,
            "stream_url": f"/api/file/{job_id}",
            "download_url": f"/api/file/{job_id}?download=1",
        }

    @app.get("/api/file/{job_id}")
    def serve_output(job_id: str, download: int = Query(0)):
        j = JOBS.get(job_id)
        if not j or j["state"] != "ready":
            raise HTTPException(status_code=404, detail="Video chưa sẵn sàng.")
        p = Path(j["output_path"])
        if not p.exists():
            raise HTTPException(status_code=404, detail="Không tìm thấy file trên đĩa.")
        if download:
            return FileResponse(str(p), media_type="video/mp4", filename=j["output_name"])
        return FileResponse(str(p), media_type="video/mp4")

    @app.post("/api/open-folder/{job_id}")
    def open_folder(job_id: str):
        j = JOBS.get(job_id)
        if not j or j["state"] != "ready":
            raise HTTPException(status_code=404, detail="Video chưa sẵn sàng.")
        p = Path(j["output_path"])
        if p.exists() and sys.platform == "win32":
            subprocess.Popen(["explorer", f"/select,{p}"])
        return {"ok": True, "path": str(p)}

    return app


def _pick_port(preferred: int = 8766) -> int:
    for p in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return preferred


def main() -> None:
    global PRELOADED_VIDEO_ID
    parser = argparse.ArgumentParser(description="LyricSync Showcase Studio — Web UI")
    parser.add_argument("video", nargs="?", help="File video nạp sẵn (tùy chọn)")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if args.video:
        vp = Path(args.video).resolve()
        if vp.exists():
            print(f"[Showcase Studio] Đang nạp sẵn video: {vp.name}...", flush=True)
            PRELOADED_VIDEO_ID = _register_video(vp, vp.name)["video_id"]

    hw = detect_video_hardware()
    port = _pick_port(args.port)
    url = f"http://127.0.0.1:{port}"
    print(f"[Showcase Studio] Phần cứng: {hw.label}", flush=True)
    print(f"[Showcase Studio] Đang chạy tại {url}", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    import uvicorn
    uvicorn.run(create_app(), host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
