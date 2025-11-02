from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import os

app = Flask(__name__)
CORS(app)  # allow all origins (simple for dev)

MODEL_PATH = r"train/model2.joblib"

# load model
model = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print(f"[OK] Loaded model from {MODEL_PATH}")
else:
    print(f"[WARN] Model not found at {MODEL_PATH}")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")

    if not text:
        return jsonify({"error": "No text provided"}), 400

    if model:
        try:
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba([text])[0]
                label = model.classes_[probs.argmax()]
                confidence = float(probs.max())
            else:
                label = model.predict([text])[0]
                confidence = 0.5
            return jsonify({"label": str(label), "confidence": confidence})
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    else:
        # fallback if model not loaded
        return jsonify({"label": "Unknown", "confidence": 0.0})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


if __name__ == "__main__":
    app.run(debug=True)
