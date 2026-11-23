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
                             recall_score, f1_score)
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


def threshold_baseline(X):
    """Plain clinical-threshold rules, to compare against the ML model."""
    hr, sp, tp = X["heart_rate"], X["spo2"], X["temperature"]
    high = (hr < 50) | (hr > 120) | (sp < 90) | (tp >= 38) | (tp < 35)
    caut = (hr < 60) | (hr > 100) | (sp < 95) | (tp > 37.2) | (tp < 36.1)
    return np.where(high, 2, np.where(caut, 1, 0))


def main():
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

    print("\n=== Final test-set evaluation ===")
    print(classification_report(y_te, pred, target_names=NAMES, digits=3))
    cm = confusion_matrix(y_te, pred)
    print("Confusion matrix:\n", cm)

    ConfusionMatrixDisplay(cm, display_labels=NAMES).plot(cmap="Blues")
    plt.title(f"Confusion matrix: {best_name}")
    plt.savefig(ROOT / "reports" / "figures" / "confusion_matrix.png",
                dpi=150, bbox_inches="tight")
    plt.close()

    base = threshold_baseline(X_te)
    print("\n=== Threshold-rule baseline vs ML (test set) ===")
    print(f"Baseline: macro-F1 {f1_score(y_te, base, average='macro'):.3f}, "
          f"High-Risk recall {recall_score(y_te, base, labels=[2], average='macro'):.3f}")
    print(f"ML model: macro-F1 {f1_score(y_te, pred, average='macro'):.3f}, "
          f"High-Risk recall {recall_score(y_te, pred, labels=[2], average='macro'):.3f}")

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
