import io
import time
import base64
from pathlib import Path

from flask import Flask, request, jsonify, render_template, send_from_directory
from PIL import Image
import numpy as np
from torchvision.transforms import functional as TF

from chromalux.inference import CHECKPOINT_DIR, auto_gain as apply_auto_gain, enhance, infer_mode, load_generator as load_checkpoint
from chromalux.utils import get_device

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=str(BASE_DIR / "static"), template_folder=str(BASE_DIR / "templates"))

device = get_device()
print(f"ChromaLux App initialized on device: {device}")

MODELS_DIR = CHECKPOINT_DIR
MODEL_CACHE = {}

# Model definitions and descriptions
KNOWN_MODELS_META = {
    "chromalux_direct_rgb_best.pth": {
        "title": "ChromaLux Direct-RGB (Recommended)",
        "badge": "SOTA 20.32 dB / 0.777 SSIM",
        "desc": "Direct RGB residual bypass. Best overall color fidelity, edge sharpness and contrast."
    },
    "chromalux_native_22db.pth": {
        "title": "ChromaLux Scene-Adaptive Native",
        "badge": "18.36 dB Native",
        "desc": "Full-range V residual calibrated on per-scene illumination."
    },
    "finetuned_best_ssim.pth": {
        "title": "ChromaLux High-SSIM Model",
        "badge": "0.7819 SSIM Peak",
        "desc": "Optimized for maximum structural clarity and texture sharpness."
    },
    "stable_best_psnr.pth": {
        "title": "ChromaLux Phase 3 Baseline (100 Epochs)",
        "badge": "19.67 dB / 24.01 dB Aligned",
        "desc": "Original 100-epoch stabilized multi-scale HVI model."
    },
    "stable_best_ssim.pth": {
        "title": "ChromaLux Phase 3 Baseline SSIM",
        "badge": "0.7392 SSIM",
        "desc": "Phase 3 checkpoint with highest validation SSIM."
    }
}

def get_available_models():
    found = []
    if MODELS_DIR.exists():
        for pth in MODELS_DIR.glob("*.pth"):
            meta = KNOWN_MODELS_META.get(pth.name, {
                "title": pth.stem.replace("_", " ").title(),
                "badge": "Custom Checkpoint",
                "desc": f"Custom checkpoint file: {pth.name}"
            })
            found.append({
                "filename": pth.name,
                "title": meta["title"],
                "badge": meta["badge"],
                "mode": infer_mode(pth.name),
                "description": meta["desc"],
                "is_recommended": pth.name == "chromalux_direct_rgb_best.pth",
                "size_mb": round(pth.stat().st_size / (1024 * 1024), 1)
            })

    # Sort recommended to top
    found.sort(key=lambda x: (not x["is_recommended"], x["title"]))
    return found

def load_generator(model_filename):
    if model_filename in MODEL_CACHE:
        return MODEL_CACHE[model_filename]

    model_path = MODELS_DIR / model_filename
    # model_filename comes from the request form: only allow bare filenames inside MODELS_DIR.
    if Path(model_filename).name != model_filename or not model_path.exists():
        raise FileNotFoundError(f"Model file {model_filename} not found in {MODELS_DIR}")

    mode = infer_mode(model_filename)
    model = load_checkpoint(model_path, mode, device)
    MODEL_CACHE[model_filename] = (model, mode)
    return model, mode

# Pre-load recommended model
try:
    available = get_available_models()
    if available:
        default_model = available[0]["filename"]
        print(f"Pre-loading default model: {default_model}")
        load_generator(default_model)
except Exception as e:
    print(f"Warning on pre-load: {e}")

def image_to_base64(pil_image, fmt="JPEG", quality=95):
    buffer = io.BytesIO()
    pil_image.save(buffer, format=fmt, quality=quality)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/{fmt.lower()};base64,{encoded}"

@app.route("/")
def index():
    models = get_available_models()
    samples_dir = Path(app.static_folder) / "samples"
    samples = [f.name for f in samples_dir.glob("*.jpg")] + [f.name for f in samples_dir.glob("*.png")]
    return render_template("index.html", models=models, samples=samples, device_name=str(device).upper())

@app.route("/api/models", methods=["GET"])
def api_models():
    return jsonify({
        "models": get_available_models(),
        "device": str(device).upper()
    })

@app.route("/api/enhance", methods=["POST"])
def api_enhance():
    start_time = time.time()

    # Retrieve image
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    model_name = request.form.get("model", "chromalux_direct_rgb_best.pth")
    auto_gain = request.form.get("auto_gain", "true").lower() == "true"
    brightness_gain = float(request.form.get("brightness_gain", 1.0))

    try:
        pil_img = Image.open(file.stream).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Invalid image file: {str(e)}"}), 400

    orig_w, orig_h = pil_img.size

    # Cap max dimensions for smooth browser inference if extremely large (>1600)
    max_dim = 1600
    if orig_w > max_dim or orig_h > max_dim:
        scale = max_dim / max(orig_w, orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        orig_w, orig_h = new_w, new_h

    tensor = TF.to_tensor(pil_img).unsqueeze(0).to(device)

    # Inference
    try:
        model, mode = load_generator(model_name)
    except Exception as e:
        return jsonify({"error": f"Failed to load model {model_name}: {str(e)}"}), 500

    out_np = enhance(model, tensor)[0].permute(1, 2, 0).cpu().numpy()

    if auto_gain:
        out_np = apply_auto_gain(out_np, brightness_gain)
    elif brightness_gain != 1.0:
        out_np = np.clip(out_np * brightness_gain, 0.0, 1.0)

    enhanced_pil = Image.fromarray((out_np * 255).astype(np.uint8))
    latency_ms = round((time.time() - start_time) * 1000, 1)

    return jsonify({
        "success": True,
        "original": image_to_base64(pil_img),
        "enhanced": image_to_base64(enhanced_pil),
        "latency_ms": latency_ms,
        "resolution": f"{orig_w} × {orig_h}",
        "device": str(device).upper(),
        "model_used": model_name
    })

if __name__ == "__main__":
    import os
    import socket

    def find_available_port(preferred_port=5000):
        env_port = os.environ.get("PORT")
        if env_port:
            return int(env_port)
        for p in [preferred_port, 5001, 8080, 8000]:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                try:
                    s.bind(("127.0.0.1", p))
                    return p
                except OSError:
                    continue
        return preferred_port

    port = find_available_port(5000)
    print("\n" + "="*60)
    print("[INFO] ChromaLux Web UI Server Starting...")
    print(f"[INFO] Local URL: http://127.0.0.1:{port}")
    print("="*60 + "\n")
    app.run(host="127.0.0.1", port=port, debug=False)
