""""
Trains Random Forest and XGBoost classifiers on a CSV produced by the feature-extraction.

"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

try:
    import xgboost as xgb
except Exception as e:
    print("xgboost import failed. Install it with: pip install xgboost")
    raise e

# -----------------------------
# Global variables
# -----------------------------
INPUT_CSV = "../dataset_malwares.csv" 
OUTPUT_DIR = "models_and_reports"
RANDOM_STATE = 42
TEST_SIZE = 0.2

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Helper functions
# -----------------------------
def infer_labels_from_filename(df, filename_col="filename"):
    #
    if filename_col not in df.columns:
        return None

    low = df[filename_col].astype(str).str.lower()
    label = pd.Series(index=df.index, dtype="Int64")

    label[low.str.contains(r"malware|mal_|_mal|_maliza|mal\W|evil|bad|trojan|ransom|virus|worm")] = 1
    label[low.str.contains(r"benign|ben_|_ben|good|clean|legit|whitelisted")] = 0

    # If no. of labeled rows is low, return None
    labeled_fraction = label.notna().mean()
    if labeled_fraction < 0.30:
        return None

    # Fill any remaining NaN with 0
    label = label.fillna(0).astype(int)
    return label

def prepare_features(df, label_col="Malware"):
    # Attempt to find label
    if label_col in df.columns:
        y = df[label_col].astype(int)
        X = df.drop(columns=[label_col])
    else:
        # Try filename inference
        inferred = infer_labels_from_filename(df, filename_col="filename")
        if inferred is not None:
            print("[*] Label column not found. Using inferred labels from filename heuristics.")
            y = inferred
            X = df.drop(columns=["filename"]) if "filename" in df.columns else df.copy()
        else:
            print("\n[ERROR] No 'label' column detected and filename-based inference failed.")
            print("Please add a 'label' column to your CSV with 1=malware, 0=benign.")
            sys.exit(1)

    # Drop non-feature columns if exist
    non_feature_cols = [c for c in ["Name", "sha256", "filepath", "path"] if c in X.columns]
    if non_feature_cols:
        X = X.drop(columns=non_feature_cols)

    # Convert all columns to numeric where possible
    X = X.apply(pd.to_numeric, errors="coerce")

    # Impute missing values with median
    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)

    # Feature scaling
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=X_imputed.columns, index=X_imputed.index)

    return X_scaled, y, imputer, scaler

def save_plot_confusion_matrix(y_true, y_pred, outpath, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def save_feature_importances(feature_names, importances, outpath, top_n=30, title="Feature Importances"):
    fi = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    fi_top = fi.head(top_n)
    plt.figure(figsize=(8, max(3, 0.25*len(fi_top))))
    sns.barplot(x=fi_top.values, y=fi_top.index)
    plt.xlabel("Importance")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


# Main methos
def main():
    print("[*] Loading CSV:", INPUT_CSV)
    if not os.path.exists(INPUT_CSV):
        print(f"[ERROR] Input CSV '{INPUT_CSV}' not found in current directory.")
        sys.exit(1)

    df = pd.read_csv(INPUT_CSV)
    print(f"[*] Loaded {len(df)} samples, {len(df.columns)} columns")

    # Prepare features
    X, y, imputer, scaler = prepare_features(df, label_col="Malware")
    print(f"[*] Prepared feature matrix X: {X.shape}, labels y: {y.shape}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y if len(y.unique())>1 else None
    )

    
    # Random Forest
    print("\n[*] Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)[:,1] if hasattr(rf, "predict_proba") else None

    # Metrics fir RF modal
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_prec = precision_score(y_test, rf_pred, zero_division=0)
    rf_rec = recall_score(y_test, rf_pred, zero_division=0)
    rf_f1 = f1_score(y_test, rf_pred, zero_division=0)
    rf_auc = roc_auc_score(y_test, rf_proba) if rf_proba is not None else None

    print(f"Random Forest -> Acc: {rf_acc:.4f}, Prec: {rf_prec:.4f}, Rec: {rf_rec:.4f}, F1: {rf_f1:.4f}, AUC: {rf_auc:.4f}")

    # Save RF modal in pkl
    rf_path = os.path.join(OUTPUT_DIR, "rf_model.pkl")
    joblib.dump({
    "model": rf,
    "imputer": imputer,
    "scaler": scaler,
    "feature_names": list(X.columns)
}, rf_path)

    print(f"[*] Saved Random Forest model bundle to: {rf_path}")

    save_plot_confusion_matrix(y_test, rf_pred, os.path.join(OUTPUT_DIR, "rf_confusion.png"), title="RF Confusion Matrix")
    save_feature_importances(X.columns, rf.feature_importances_, os.path.join(OUTPUT_DIR, "rf_feature_importance.png"), title="RF Feature Importances")

    
    # XGBoost
    print("\n[*] Training XGBoost...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=RANDOM_STATE
    )
    xgb_model.fit(X_train, y_train)
    xgb_pred = xgb_model.predict(X_test)
    try:
        xgb_proba = xgb_model.predict_proba(X_test)[:,1]
    except:
        xgb_proba = None

    # metrics for XGB
    xgb_acc = accuracy_score(y_test, xgb_pred)
    xgb_prec = precision_score(y_test, xgb_pred, zero_division=0)
    xgb_rec = recall_score(y_test, xgb_pred, zero_division=0)
    xgb_f1 = f1_score(y_test, xgb_pred, zero_division=0)
    xgb_auc = roc_auc_score(y_test, xgb_proba) if xgb_proba is not None else None

    print(f"XGBoost -> Acc: {xgb_acc:.4f}, Prec: {xgb_prec:.4f}, Rec: {xgb_rec:.4f}, F1: {xgb_f1:.4f}, AUC: {xgb_auc:.4f}")

    # save XGB modal
    xgb_path = os.path.join(OUTPUT_DIR, "xgb_model.pkl")
    joblib.dump({"model": xgb_model, "imputer": imputer, "scaler": scaler,"feature_names": list(X.columns)}, xgb_path)
    # save XGBoost JSON model
    try:
        xgb_model.get_booster().save_model(os.path.join(OUTPUT_DIR, "xgb_model.json"))
    except Exception:
        pass

    print(f"[*] Saved XGBoost model bundle to: {xgb_path}")

    
    save_plot_confusion_matrix(y_test, xgb_pred, os.path.join(OUTPUT_DIR, "xgb_confusion.png"), title="XGBoost Confusion Matrix")
    try:
        importance_dict = xgb_model.get_booster().get_score(importance_type="weight")
        
        imp_series = pd.Series({k.replace("f", ""): v for k, v in importance_dict.items()})
        
    except Exception:
        imp_series = None

    
    try:
        xgb_importances = xgb_model.feature_importances_
        save_feature_importances(X.columns, xgb_importances, os.path.join(OUTPUT_DIR, "xgb_feature_importance.png"), title="XGBoost Feature Importances")
    except Exception:
        pass

    
    # Write report
    report_path = os.path.join(OUTPUT_DIR, "evaluation_report.txt")
    with open(report_path, "w") as f:
        f.write("Evaluation report\n")
        f.write("-------------------\n\n")
        f.write(f"Dataset: {INPUT_CSV}\n")
        f.write(f"Samples: {len(df)}\n\n")

        f.write("Random Forest:\n")
        f.write(f"Accuracy: {rf_acc:.4f}\nPrecision: {rf_prec:.4f}\nRecall: {rf_rec:.4f}\nF1: {rf_f1:.4f}\n")
        f.write(f"AUC: {rf_auc:.4f}\n\n" if rf_auc is not None else "\n")
        f.write("-------------------\n\n")
        f.write("XGBoost:\n")
        f.write(f"Accuracy: {xgb_acc:.4f}\nPrecision: {xgb_prec:.4f}\nRecall: {xgb_rec:.4f}\nF1: {xgb_f1:.4f}\n")
        f.write(f"AUC: {xgb_auc:.4f}\n\n" if xgb_auc is not None else "\n")

        f.write("Random Forest Classification Report:\n")
        f.write(classification_report(y_test, rf_pred, zero_division=0))
        f.write("\n\nXGBoost Classification Report:\n")
        f.write(classification_report(y_test, xgb_pred, zero_division=0))

    print(f"[*] Evaluation report saved to: {report_path}")


    test_out = X_test.copy()
    test_out["y_true"] = y_test
    test_out["rf_pred"] = rf_pred
    test_out["xgb_pred"] = xgb_pred
    if rf_proba is not None:
        test_out["rf_proba"] = rf_proba
    if xgb_proba is not None:
        test_out["xgb_proba"] = xgb_proba
    test_out.to_csv(os.path.join(OUTPUT_DIR, "test_predictions.csv"), index=False)
    print(f"[*] Test predictions saved to: {os.path.join(OUTPUT_DIR, 'test_predictions.csv')}")

if __name__ == "__main__":
    main()
