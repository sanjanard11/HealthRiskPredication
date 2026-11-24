from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, make_scorer,
                             recall_score, precision_score, f1_score,
                             accuracy_score)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["heart_rate", "spo2", "temperature", "age"]
NAMES = ["Normal", "Caution", "High-Risk"]
VALID = {"heart_rate": (30, 220), "spo2": (70, 100),
         "temperature": (34, 42), "age": (0, 110)}


def load_and_clean():
    df = pd.read_csv(ROOT / "data" / "raw" / "vitals.csv")
    print(f"Raw rows: {len(df)}")
    print(f"Missing values per column:\n{df.isna().sum()}")
    print(f"Duplicates: {df.duplicated().sum()}")
    df = df.drop_duplicates()

    n_bad = 0
    for col, (lo, hi) in VALID.items():
        bad = df[col].notna() & ~df[col].between(lo, hi)
        n_bad += int(bad.sum())
        df.loc[bad, col] = np.nan          # impossible -> treated as missing
    print(f"Impossible values removed: {n_bad}")

    df = df.dropna(subset=["risk_label"])
    df["risk_label"] = df["risk_label"].astype(int)
    print(f"Class distribution:\n{df['risk_label'].map(dict(enumerate(NAMES))).value_counts()}")
    return df


def high_risk_rule(X):
    """Hard clinical limits. True where any limit is crossed."""
    return ((X["heart_rate"] < 50) | (X["heart_rate"] > 120) |
            (X["spo2"] < 90) | (X["temperature"] >= 38) |
            (X["temperature"] < 35)).to_numpy()


def threshold_baseline(X):
    """Plain clinical-threshold rules, to compare against the ML model."""
    hr, sp, tp = X["heart_rate"], X["spo2"], X["temperature"]
    high = high_risk_rule(X)
    caut = ((hr < 60) | (hr > 100) | (sp < 95) | (tp > 37.2) | (tp < 36.1)).to_numpy()
    return np.where(high, 2, np.where(caut, 1, 0))


def summary_row(name, y_true, y_pred):
    return {
        "system": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "highrisk_recall": recall_score(y_true, y_pred, labels=[2], average="macro"),
        "highrisk_precision": precision_score(
            y_true, y_pred, labels=[2], average="macro", zero_division=0),
    }


def save_confusion(cm, title, filename):
    ConfusionMatrixDisplay(cm, display_labels=NAMES).plot(cmap="Blues")
    plt.title(title)
    plt.savefig(ROOT / "reports" / "figures" / filename, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    (ROOT / "reports" / "figures").mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)

    df = load_and_clean()
    X, y = df[FEATURES], df["risk_label"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    # fill missing values with TRAIN medians only (no test leakage)
    medians = X_tr.median()
    X_tr, X_te = X_tr.fillna(medians), X_te.fillna(medians)

    models = {
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced")),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.1,
            eval_metric="mlogloss", random_state=42),
    }

    scoring = {
        "acc": "accuracy",
        "f1_macro": "f1_macro",
        "highrisk_recall": make_scorer(recall_score, labels=[2], average="macro"),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    print("\n=== 5-fold cross-validation (training set) ===")
    rows = []
    for name, m in models.items():
        r = cross_validate(m, X_tr, y_tr, cv=cv, scoring=scoring)
        rows.append({"model": name,
                     "accuracy": r["test_acc"].mean(),
                     "f1_macro": r["test_f1_macro"].mean(),
                     "f1_std": r["test_f1_macro"].std(),
                     "highrisk_recall": r["test_highrisk_recall"].mean()})
    cv_table = pd.DataFrame(rows).round(3)
    print(cv_table.to_string(index=False))
    cv_table.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)

    best_name = cv_table.sort_values(
        ["highrisk_recall", "f1_macro"], ascending=False).iloc[0]["model"]
    print(f"\nBest model (by High-Risk recall, then macro-F1): {best_name}")

    best = models[best_name].fit(X_tr, y_tr)
    pred = best.predict(X_te)

    print("\n=== Final test-set evaluation: ML model alone ===")
    print(classification_report(y_te, pred, target_names=NAMES, digits=3))
    cm = confusion_matrix(y_te, pred)
    print("Confusion matrix:\n", cm)
    save_confusion(cm, f"Confusion matrix: {best_name} (ML alone)", "confusion_matrix.png")

    # hybrid = ML prediction, raised to High-Risk whenever a hard clinical limit is crossed
    base = threshold_baseline(X_te)
    hybrid = np.maximum(pred, np.where(high_risk_rule(X_te), 2, 0))

    print("\n=== Final test-set evaluation: hybrid system (ML + safety rule) ===")
    print(classification_report(y_te, hybrid, target_names=NAMES, digits=3))
    cm_h = confusion_matrix(y_te, hybrid)
    print("Confusion matrix:\n", cm_h)
    save_confusion(cm_h, "Confusion matrix: hybrid (ML + safety rule)",
                   "confusion_matrix_hybrid.png")

    comp = pd.DataFrame([
        summary_row("Threshold rules only", y_te, base),
        summary_row(f"ML only ({best_name})", y_te, pred),
        summary_row("Hybrid (ML + safety rule)", y_te, hybrid),
    ]).round(3)
    print("\n=== Comparison on the test set ===")
    print(comp.to_string(index=False))
    comp.to_csv(ROOT / "reports" / "system_comparison.csv", index=False)

    clf = best[-1] if hasattr(best, "steps") else best
    imp = getattr(clf, "feature_importances_", None)
    if imp is not None:
        plt.barh(FEATURES, imp)
        plt.title("Feature importance")
        plt.savefig(ROOT / "reports" / "figures" / "feature_importance.png",
                    dpi=150, bbox_inches="tight")
        plt.close()

    joblib.dump({"model": best, "medians": medians, "features": FEATURES},
                ROOT / "models" / "risk_model.pkl")
    print("\nSaved model to models/risk_model.pkl")


if __name__ == "__main__":
    main()
