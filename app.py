from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, render_template, request, session
from werkzeug.utils import secure_filename


ROOT = Path(__file__).resolve().parent
SAMPLE_IMAGE_DIR = ROOT / "data" / "sample_images"
UPLOAD_IMAGE_DIR = ROOT / "data" / "uploaded_images"
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

app = Flask(__name__)
app.secret_key = "flipkart-support-assistant-dev-secret"


def sample_images() -> list[dict]:
    if not SAMPLE_IMAGE_DIR.exists():
        return []
    images = []
    for path in sorted(SAMPLE_IMAGE_DIR.glob("*.png")):
        images.append({"name": path.name, "path": str(path)})
    return images


@app.get("/")
def index():
    return render_template("index.html", sample_images=sample_images())


@app.post("/api/chat")
def chat():
    from src.part3.agent_graph import run_agent

    payload = request.get_json(force=True)
    query = str(payload.get("query", "")).strip()
    if not query:
        return jsonify({"error": "Please enter a question."}), 400

    history = session.get("history", [])
    result = run_agent(query, history=history)
    answer = result["answer"]
    history.extend([f"user: {query}", f"assistant: {json.dumps(answer)}"])
    session["history"] = history[-12:]
    return jsonify({"intent": result.get("intent"), "answer": answer, "retrieved_chunks": result.get("retrieved_chunks", [])})


@app.post("/api/reset")
def reset():
    session["history"] = []
    return jsonify({"ok": True})


@app.post("/api/return-risk")
def return_risk():
    from src.part3.tools import check_return_risk

    payload = request.get_json(force=True)
    features = {
        "product_category": payload.get("product_category", "Apparel"),
        "price_inr": float(payload.get("price_inr", 1200)),
        "discount_pct": float(payload.get("discount_pct", 18)),
        "payment_method": payload.get("payment_method", "COD"),
        "customer_tenure_days": int(payload.get("customer_tenure_days", 500)),
        "num_previous_orders": int(payload.get("num_previous_orders", 8)),
        "num_previous_returns": int(payload.get("num_previous_returns", 2)),
        "delivery_distance_km": float(payload.get("delivery_distance_km", 120)),
        "delivery_days": int(payload.get("delivery_days", 5)),
        "is_weekend_order": int(payload.get("is_weekend_order", 0)),
    }
    return jsonify(check_return_risk(features))


@app.post("/api/classify-image")
def classify_image():
    from src.part3.tools import classify_product_image

    selected = ""
    uploaded = request.files.get("image")
    if uploaded and uploaded.filename:
        suffix = Path(uploaded.filename).suffix.lower()
        if suffix not in ALLOWED_IMAGE_EXTENSIONS:
            return jsonify({"error": "Upload a PNG, JPG, JPEG, BMP, or WEBP image."}), 400
        UPLOAD_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = secure_filename(uploaded.filename)
        image_path = UPLOAD_IMAGE_DIR / safe_name
        uploaded.save(image_path)
    else:
        payload = request.get_json(silent=True) or {}
        selected = str(payload.get("image_path", "")).strip()
        if not selected:
            return jsonify({"error": "Choose a sample image or upload one from your PC first."}), 400
        image_path = Path(selected)

    try:
        image_path = image_path.resolve()
        allowed_root = SAMPLE_IMAGE_DIR.resolve()
        upload_root = UPLOAD_IMAGE_DIR.resolve()
        is_sample = allowed_root in image_path.parents
        is_upload = upload_root in image_path.parents
        if not is_sample and not is_upload:
            return jsonify({"error": "Only sample images or uploaded images are allowed."}), 400
        result = classify_product_image(str(image_path))
        result["image_name"] = image_path.name
        result["source"] = "uploaded_pc_image" if is_upload else "sample_image"
        return jsonify(result)
    except FileNotFoundError as exc:
        return jsonify({"error": f"Required artifact is missing: {exc}"}), 503
    except RuntimeError as exc:
        return jsonify({"error": f"Could not load the image classifier: {exc}"}), 503


if __name__ == "__main__":
    app.run(debug=True)
