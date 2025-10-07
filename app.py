from flask import Flask, render_template, request
import pandas as pd
from joblib import load
from pathlib import Path

from src.utils import make_single_input_dict

app = Flask(__name__)

MODEL_PATH = Path("models/liver_knn_pipeline.joblib")

@app.route("/", methods=["GET"])
def index():
    return render_template("liver.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        form = request.form
        payload = make_single_input_dict(
            Age=int(form.get("Age")),
            Gender=form.get("Gender"),
            Total_Bilirubin=float(form.get("Total_Bilirubin")),
            Direct_Bilirubin=float(form.get("Direct_Bilirubin")),
            Alkaline_Phosphotase=float(form.get("Alkaline_Phosphotase")),
            Alamine_Aminotransferase=float(form.get("Alamine_Aminotransferase")),
            Aspartate_Aminotransferase=float(form.get("Aspartate_Aminotransferase")),
            Total_Proteins=float(form.get("Total_Proteins")),
            Albumin=float(form.get("Albumin")),
            Albumin_and_Globulin_Ratio=float(form.get("Albumin_and_Globulin_Ratio")),
        )
        df = pd.DataFrame([payload])

        if not MODEL_PATH.exists():
            return render_template("result.html", error="Model not found. Please train the model first.")

        pipe = load(MODEL_PATH)
        proba = pipe.predict_proba(df)[0,1]
        label = "Liver Disease Detected" if proba >= 0.5 else "Likely Healthy"
        return render_template("result.html", proba=f"{proba:.3f}", label=label, details=payload)
    except Exception as e:
        return render_template("result.html", error=str(e))

if __name__ == "__main__":
    app.run(debug=True)
