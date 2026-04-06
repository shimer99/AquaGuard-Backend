from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime, timedelta
import os, uuid, tempfile, threading, time
import requests

# ---------- ML + Video ----------
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# ---------- Supabase ----------
from supabase import create_client

# -----------------------------
# ENV (Supabase)
# -----------------------------
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
SUPABASE_BUCKET = os.getenv("SUPABASE_BUCKET", "fish-videos")

supabase = None
if SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY:
    supabase = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)

def generate_video_path(user_id: int, ext: str = "mp4") -> str:
    ext = (ext or "mp4").lower().replace(".", "")
    return f"user_{user_id}/raw/{uuid.uuid4()}.{ext}"

def download_to_tempfile(url: str) -> str:
    """
    Downloads a URL to a temp file and returns local path.
    """
    fd, temp_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)

    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(temp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return temp_path

# -----------------------------
# Cleanup: delete videos older than 2 days (48h)
# NOTE: We list/delete by folder prefixes we created (user_{id}/raw/)
# -----------------------------
def cleanup_old_videos(days: int = 2):
    if not supabase:
        print("Supabase not configured. Skipping cleanup.")
        return {"ok": False, "error": "Supabase not configured"}

    try:
        now = datetime.utcnow()
        cutoff = now - timedelta(days=days)

        deleted = 0
        checked = 0

        # We don't know all user folders; but Supabase list() can be called by prefix.
        # If you store under user_{id}/raw/, you can periodically list root and then list each folder.
        # Here we do a two-level scan: root -> user_* -> raw -> files
        root_items = supabase.storage.from_(SUPABASE_BUCKET).list(path="")
        for item in (root_items or []):
            name = item.get("name", "")
            if not name.startswith("user_"):
                continue

            raw_path = f"{name}/raw"
            raw_items = supabase.storage.from_(SUPABASE_BUCKET).list(path=raw_path)

            for f in (raw_items or []):
                checked += 1
                f_name = f.get("name")
                created_at = f.get("created_at")  # iso string with Z
                if not f_name or not created_at:
                    continue

                # created_at format example: "2026-03-04T19:25:39.123Z"
                created = datetime.fromisoformat(created_at.replace("Z", "+00:00")).replace(tzinfo=None)

                if created < cutoff:
                    full_path = f"{raw_path}/{f_name}"
                    supabase.storage.from_(SUPABASE_BUCKET).remove([full_path])
                    deleted += 1
                    print("🧹 Deleted old video:", full_path)

        return {"ok": True, "checked": checked, "deleted": deleted, "cutoff": cutoff.isoformat() + "Z"}

    except Exception as e:
        print("Cleanup error:", e)
        return {"ok": False, "error": str(e)}

def auto_cleanup_loop():
    # run once at start
    cleanup_old_videos(days=2)

    # then every 6 hours
    while True:
        time.sleep(21600)  # 6 hours
        cleanup_old_videos(days=2)

app = FastAPI()

# start cleanup background thread
threading.Thread(target=auto_cleanup_loop, daemon=True).start()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# WATER
# -----------------------------
class WaterInput(BaseModel):
    temperature: float
    phLevel: float

LATEST_WATER = {
    "temperature": None,
    "phLevel": None,
    "status": None,
    "suggestion": None,
    "updatedAt": None,
}

def water_predict(temp: float, ph: float):
    status = "Safe"
    suggestion = "Water quality is optimal"

    if temp < 24 or temp > 28 or ph < 6.8 or ph > 7.5:
        status = "Warning"
        suggestion = "Water quality dropping, consider partial change"

    if temp < 22 or temp > 30 or ph < 6.5 or ph > 8.0:
        status = "Dangerous"
        suggestion = "Immediate water change needed!"

    return status, suggestion

@app.post("/water/ingest")
def water_ingest(data: WaterInput):
    status, suggestion = water_predict(data.temperature, data.phLevel)

    LATEST_WATER.update({
        "temperature": round(data.temperature, 1),
        "phLevel": round(data.phLevel, 2),
        "status": status,
        "suggestion": suggestion,
        "updatedAt": datetime.utcnow().isoformat() + "Z",
    })

    return {"ok": True, **LATEST_WATER}

@app.get("/water/latest")
def water_latest():
    return LATEST_WATER

@app.post("/predict_water")
def predict_water_alias(data: WaterInput):
    return water_ingest(data)

# -----------------------------
# FISH MODEL (Normal vs Abnormal)
# -----------------------------
FISH_MODEL_PATH = "cnn_model.h5"
IMG_SIZE = (224, 224)

fish_model = tf.keras.models.load_model(FISH_MODEL_PATH)

LABEL_0 = "abnormal"
LABEL_1 = "normal"

def predict_frame_rgb(frame_rgb: np.ndarray):
    img = cv2.resize(frame_rgb, IMG_SIZE)
    x = img.astype(np.float32) / 255.0
    x = np.expand_dims(x, axis=0)

    pred = fish_model.predict(x, verbose=0)
    pred = np.array(pred)

    if pred.shape[-1] == 1:
        p1 = float(pred[0][0])
    else:
        p1 = float(pred[0][1])

    label = LABEL_1 if p1 >= 0.5 else LABEL_0
    conf = p1 if label == LABEL_1 else (1.0 - p1)
    return label, conf, p1

def analyze_video_file(video_path: str, sample_every_sec: float = 1.0):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"overall": "abnormal", "confidence": 0.0, "message": "Failed to read video"}

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1:
        fps = 25.0

    step = max(1, int(round(fps * sample_every_sec)))
    frame_idx = 0

    votes_normal = 0
    votes_abnormal = 0
    confs = []

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        if frame_idx % step == 0:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            label, conf, _ = predict_frame_rgb(frame_rgb)

            confs.append(conf)
            if label == "normal":
                votes_normal += 1
            else:
                votes_abnormal += 1

        frame_idx += 1

    cap.release()

    total = votes_normal + votes_abnormal
    if total == 0:
        return {"overall": "abnormal", "confidence": 0.0, "message": "No frames extracted"}

    overall = "normal" if votes_normal >= votes_abnormal else "abnormal"
    confidence = float(np.mean(confs)) if confs else 0.0

    msg = "✅ Normal behavior overall." if overall == "normal" else "⚠️ Abnormal behavior detected."
    return {
        "overall": overall,
        "confidence": round(confidence, 4),
        "frames_analyzed": total,
        "normal_votes": votes_normal,
        "abnormal_votes": votes_abnormal,
        "message": msg,
        "cause_pending": (overall == "abnormal"),
    }

# -----------------------------
# CLOUD: signed upload + signed download (Supabase)
# -----------------------------
class UploadRequest(BaseModel):
    userId: int
    ext: str = "mp4"

@app.post("/cloud/request-upload")
def cloud_request_upload(data: UploadRequest):
    if not supabase:
        raise HTTPException(status_code=500, detail="Supabase not configured. Check SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in .env")

    path = generate_video_path(data.userId, data.ext)
    res = supabase.storage.from_(SUPABASE_BUCKET).create_signed_upload_url(path)

    if not res or "token" not in res:
        raise HTTPException(status_code=500, detail=f"Failed to create signed upload url: {res}")

    return {"bucket": SUPABASE_BUCKET, "path": path, "token": res["token"], "signedUrl": res.get("signedUrl")}

@app.get("/cloud/signed-download")
def cloud_signed_download(path: str, expires_in: int = 3600):
    if not supabase:
        raise HTTPException(status_code=500, detail="Supabase not configured. Check SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in .env")

    res = supabase.storage.from_(SUPABASE_BUCKET).create_signed_url(path, expires_in)
    if not res or "signedURL" not in res:
        raise HTTPException(status_code=500, detail=f"Failed to create signed download url: {res}")

    return {"url": res["signedURL"]}

@app.get("/cloud/cleanup")
def cloud_cleanup():
    """
    Manual cleanup trigger (optional). Auto cleanup already runs every 6 hours.
    """
    return cleanup_old_videos(days=2)

# -----------------------------
# FISH: upload + analyze (job system)
# -----------------------------
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

JOBS = {}  # job_id -> {"status": "...", "result": {...}, "saved_as": "...", "cloud_path": "..."}

def _run_analysis(job_id: str, video_path: str, cleanup: bool = False):
    try:
        JOBS[job_id]["status"] = "processing"
        result = analyze_video_file(video_path, sample_every_sec=1.0)
        JOBS[job_id]["status"] = "done"
        JOBS[job_id]["result"] = result
    except Exception as e:
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["result"] = {"message": str(e)}
    finally:
        if cleanup:
            try:
                os.remove(video_path)
            except:
                pass

@app.post("/fish/upload_video")
async def fish_upload_video(file: UploadFile = File(...), bg: BackgroundTasks = None):
    """
    OLD METHOD (still supported): App uploads the file to backend directly.
    """
    ext = os.path.splitext(file.filename)[1] or ".mp4"
    job_id = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_DIR, f"{job_id}{ext}")

    content = await file.read()
    with open(save_path, "wb") as f:
        f.write(content)

    JOBS[job_id] = {
        "status": "uploaded",
        "saved_as": save_path,
        "cloud_path": None,
        "result": None,
        "uploadedAt": datetime.utcnow().isoformat() + "Z",
    }

    if bg is not None:
        bg.add_task(_run_analysis, job_id, save_path, False)
    else:
        _run_analysis(job_id, save_path, False)

    return {
        "ok": True,
        "job_id": job_id,
        "status": JOBS[job_id]["status"],
        "saved_as": save_path,
        "note": "Use GET /fish/status/{job_id} to read result."
    }

class AnalyzeByPathRequest(BaseModel):
    userId: int
    path: str

@app.post("/fish/analyze_by_path")
def fish_analyze_by_path(data: AnalyzeByPathRequest, bg: BackgroundTasks = None):
    """
    NEW CLOUD METHOD:
    App uploads to Supabase first, then calls this endpoint with the storage path.
    Backend downloads using signed URL and runs analysis as a job.
    """
    if not supabase:
        raise HTTPException(status_code=500, detail="Supabase not configured. Check SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in .env")

    job_id = str(uuid.uuid4())

    signed = supabase.storage.from_(SUPABASE_BUCKET).create_signed_url(data.path, 3600)
    if not signed or "signedURL" not in signed:
        raise HTTPException(status_code=500, detail=f"Failed to create signed URL for path: {data.path}")

    signed_url = signed["signedURL"]

    local_path = download_to_tempfile(signed_url)

    JOBS[job_id] = {
        "status": "uploaded",
        "saved_as": local_path,
        "cloud_path": data.path,
        "result": None,
        "uploadedAt": datetime.utcnow().isoformat() + "Z",
    }

    if bg is not None:
        bg.add_task(_run_analysis, job_id, local_path, True)
    else:
        _run_analysis(job_id, local_path, True)

    return {
        "ok": True,
        "job_id": job_id,
        "status": JOBS[job_id]["status"],
        "cloud_path": data.path,
        "note": "Use GET /fish/status/{job_id} to read result."
    }

@app.get("/fish/status/{job_id}")
def fish_status(job_id: str):
    if job_id not in JOBS:
        return {"ok": False, "error": "Unknown job_id"}
    return {"ok": True, "job_id": job_id, **JOBS[job_id]}

@app.get("/health")
def health():
    return {"status": "running"}