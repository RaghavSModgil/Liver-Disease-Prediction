# Liver Disease Detection (KNN) — Rebuilt & Improved

This project rebuilds your lost liver disease detection app with a stronger pipeline, cleaner code, and a better UI.

## What’s inside
- **Notebook**: Exploratory Data Analysis + Model training with KNN and hyperparameter tuning.
- **Training script**: Reproducible pipeline using `ColumnTransformer` (scaling + one-hot) → `KNeighborsClassifier`.
- **Web app (Flask)**: Form inputs → model prediction with probability and explanations.
- **Templates & Static**: Clean UI with responsive design.
- **Saved model**: Pipeline persisted via `joblib` (saved after you run training).

## Quickstart

### 1) Create & activate environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 2) Install requirements
```bash
pip install -r requirements.txt
```

### 3) Get the dataset
Download the **Indian Liver Patient Dataset (ILPD)** CSV from the UCI ML Repository or Kaggle and place it in `data/` as **`ilpd.csv`**.

> UCI page name: *ILPD (Indian Liver Patient Dataset)*

### 4) Train the model
```bash
python src/train_knn.py --data data/ilpd.csv --out models/liver_knn_pipeline.joblib
```

### 5) Run the web app
```bash
python app.py
# Visit http://127.0.0.1:5000
```

---

## Notes
- Target is mapped as: `1 → Liver Disease (positive)`, `2 → Healthy (negative)`.
- The pipeline automatically handles: missing values (median), scaling (numeric), and one-hot encoding (Gender).
- You can tweak thresholds and neighbors in `src/train_knn.py` CLI args.
