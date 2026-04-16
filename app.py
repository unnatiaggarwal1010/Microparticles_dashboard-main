import os
import io
import base64
import time
import uuid
from pathlib import Path

import torch
import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# ──────────────────────────────────────────────
# PyTorch 2.6+ compatibility fix
# In PyTorch 2.6, torch.load changed its default from
# weights_only=False to weights_only=True, which breaks
# loading of Ultralytics .pt checkpoints that contain
# many custom nn classes (Conv2d, DetectionModel, etc.).
# We monkey-patch torch.load BEFORE importing YOLO so
# that every downstream call defaults to weights_only=False.
# This is safe because we own and trust the checkpoint.
# ──────────────────────────────────────────────
_orig_torch_load = torch.load

def _patched_torch_load(f, *args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(f, *args, **kwargs)

torch.load = _patched_torch_load

# Import YOLO AFTER the patch so the fix is in effect
from ultralytics import YOLO  # noqa: E402

# ──────────────────────────────────────────────
# App setup
# ──────────────────────────────────────────────
app = FastAPI(
    title="AquaScan – Microparticle Detection Platform",
    description="Upload microscopic water images to detect microparticle contamination.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────
MODEL_PATH = Path("runs/detect/weights/best.pt")
if not MODEL_PATH.exists():
    raise RuntimeError(f"Model weights not found at {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))
print(f"✅ Model loaded from {MODEL_PATH}")

# ──────────────────────────────────────────────
# Water quality assessment helper
# ──────────────────────────────────────────────
def assess_water_quality(count: int) -> dict:
    if count == 0:
        return {
            "level": "Excellent",
            "grade": "A",
            "color": "#22c55e",
            "icon": "💧",
            "message": "No microparticle traces detected. Water appears pristine.",
            "recommendation": "Water meets the highest purity standards. Safe for all uses.",
            "score": 100,
        }
    elif count < 7:
        return {
            "level": "Contaminated",
            "grade": "C",
            "color": "#f59e0b",
            "icon": "⚠️",
            "message": f"{count} microparticle trace{'s' if count > 1 else ''} detected. Water is contaminated.",
            "recommendation": "Filtration and treatment required before use. Not safe for direct consumption.",
            "score": 40,
        }
    else:
        return {
            "level": "Critical",
            "grade": "F",
            "color": "#ef4444",
            "icon": "☠️",
            "message": f"{count} microparticle traces detected. Severely contaminated.",
            "recommendation": "Unsafe for any use. Immediate remediation and expert intervention required.",
            "score": 10,
        }


# ──────────────────────────────────────────────
# Detection endpoint
# ──────────────────────────────────────────────
@app.post("/detect")
async def detect_microparticles(file: UploadFile = File(...)):
    # Validate file type
    allowed = {"image/jpeg", "image/png", "image/jpg", "image/tiff", "image/bmp"}
    if file.content_type not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. Please upload a JPEG or PNG image.",
        )

    # Read image bytes
    contents = await file.read()
    if len(contents) > 20 * 1024 * 1024:  # 20 MB limit
        raise HTTPException(status_code=400, detail="File size exceeds 20 MB limit.")

    # Decode image
    nparr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image. Please upload a valid image file.")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Run YOLOv8 inference
    start_time = time.time()
    results = model(img_rgb, conf=0.25, iou=0.45, verbose=False)[0]
    inference_ms = round((time.time() - start_time) * 1000, 1)

    # Count detections
    boxes = results.boxes
    count = len(boxes) if boxes is not None else 0

    # Build annotated image
    annotated_bgr = results.plot(
        line_width=2,
        font_size=0.5,
    )
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(annotated_rgb)

    # Encode to base64
    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=92)
    img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    # Build per-detection list
    detections = []
    if boxes is not None:
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = model.names.get(cls_id, f"class_{cls_id}")
            detections.append(
                {
                    "id": i + 1,
                    "label": cls_name,
                    "confidence": round(conf * 100, 1),
                    "bbox": {
                        "x1": round(x1),
                        "y1": round(y1),
                        "x2": round(x2),
                        "y2": round(y2),
                    },
                }
            )

    quality = assess_water_quality(count)

    return JSONResponse(
        content={
            "success": True,
            "filename": file.filename,
            "image_width": img_rgb.shape[1],
            "image_height": img_rgb.shape[0],
            "count": count,
            "inference_ms": inference_ms,
            "detections": detections,
            "quality": quality,
            "annotated_image": f"data:image/jpeg;base64,{img_b64}",
        }
    )


# ──────────────────────────────────────────────
# Serve static frontend
# ──────────────────────────────────────────────
static_dir = Path("static")
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def root():
    index_path = static_dir / "index.html"
    if index_path.exists():
        return HTMLResponse(content=index_path.read_text(), status_code=200)
    return HTMLResponse("<h1>AquaScan — static/index.html not found</h1>", status_code=404)


@app.get("/health")
async def health():
    return {"status": "ok", "model": str(MODEL_PATH)}
