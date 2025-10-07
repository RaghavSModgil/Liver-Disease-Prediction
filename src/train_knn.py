import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve,
                             precision_recall_curve, average_precision_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils import load_ilpd_csv, map_target

def build_pipeline():
    num_features = [
        'Age','Total_Bilirubin','Direct_Bilirubin','Alkaline_Phosphotase',
        'Alamine_Aminotransferase','Aspartate_Aminotransferase','Total_Proteins',
        'Albumin','Albumin_and_Globulin_Ratio'
    ]
    cat_features = ['Gender']

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', drop='if_binary'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, num_features),
            ('cat', categorical_transformer, cat_features),
        ]
    )

    knn = KNeighborsClassifier()

    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('knn', knn)])
    return pipeline

def main(args):
    df = load_ilpd_csv(args.data)
    X = df.drop(columns=['Dataset'])
    y = map_target(df['Dataset'])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    pipe = build_pipeline()
    param_grid = {
        'knn__n_neighbors': [3,5,7,9,11,13,15],
        'knn__weights': ['uniform','distance'],
        'knn__metric': ['minkowski','euclidean','manhattan']
    }
    cv = StratifiedKFold(n_splits=20, shuffle=True, random_state=args.seed)
    grid = GridSearchCV(pipe, param_grid, scoring='roc_auc', cv=cv, n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)

    best = grid.best_estimator_
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    dump(best, args.out)
    proba = best.predict_proba(X_test)[:,1]
    preds = (proba >= args.threshold).astype(int)

    metrics = {
        "best_params": grid.best_params_,
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "accuracy": float(accuracy_score(y_test, preds)),
        "classification_report": classification_report(y_test, preds, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        "average_precision": float(average_precision_score(y_test, proba))
    }
    with open(Path(args.out).with_suffix('.metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    fpr, tpr, _ = roc_curve(y_test, proba)
    pr_prec, pr_rec, _ = precision_recall_curve(y_test, proba)
    curves = {
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr": {"precision": pr_prec.tolist(), "recall": pr_rec.tolist()}
    }
    with open(Path(args.out).with_suffix('.curves.json'), 'w') as f:
        json.dump(curves, f, indent=2)

    print("Saved model to:", args.out)
    print("Metrics:", json.dumps(metrics, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train KNN for ILPD with robust preprocessing.")
    parser.add_argument("--data", type=str, required=True, help="Path to ilpd.csv")
    parser.add_argument("--out", type=str, default="models/liver_knn_pipeline.joblib", help="Path to save pipeline")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    main(args)
