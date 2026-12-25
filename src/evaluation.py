"""
=====================================================================
Projet : Prédiction du défaut de crédit (TP Master 2 / ESATIC)
Fichier : src/evaluation.py
Rôle   : Évaluation finale sur le TEST (une seule fois), tableau
         comparatif, matrice de confusion, importance par permutation,
         valeurs SHAP, et export CSV des scores clients.

⚠️ Le test ne sert QU'À l'évaluation finale, après choix du modèle
    et du seuil sur le train (via CV).
=====================================================================
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)

# Seuils d'acceptation du cahier des charges (sur le TEST)
AUC_MIN = 0.76
RECALL_MIN = 0.60
PRECISION_MIN = 0.45


# ---------------------------------------------------------------------------
# 1. Évaluation finale sur le test
# ---------------------------------------------------------------------------
def evaluate_on_test(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
) -> dict:
    """Calcule toutes les métriques sur le test à un seuil donné."""
    y_true = np.asarray(y_true)
    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

    # Vérification des critères d'acceptation
    metrics["auc_ok"] = metrics["auc"] >= AUC_MIN
    metrics["recall_ok"] = metrics["recall"] >= RECALL_MIN
    metrics["precision_ok"] = metrics["precision"] >= PRECISION_MIN
    metrics["all_ok"] = all([metrics["auc_ok"], metrics["recall_ok"], metrics["precision_ok"]])
    return metrics


def print_test_report(name: str, metrics: dict) -> None:
    """Affiche un rapport lisible et signale les critères non atteints."""
    print(f"\n=== Évaluation sur le TEST — {name} ===")
    print(f"Seuil retenu (OOF train) : {metrics['threshold']:.3f}")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}  (cible >= {PRECISION_MIN})")
    print(f"Recall    : {metrics['recall']:.4f}  (cible >= {RECALL_MIN})")
    print(f"F1-Score  : {metrics['f1']:.4f}")
    print(f"AUC       : {metrics['auc']:.4f}  (cible >= {AUC_MIN})")
    print(f"PR-AUC    : {metrics['pr_auc']:.4f}")
    print(f"Matrice de confusion : TN={metrics['tn']} FP={metrics['fp']} "
          f"FN={metrics['fn']} TP={metrics['tp']}")

    if not metrics["all_ok"]:
        manquants = []
        if not metrics["auc_ok"]:
            manquants.append(f"AUC ({metrics['auc']:.4f} < {AUC_MIN})")
        if not metrics["recall_ok"]:
            manquants.append(f"Recall ({metrics['recall']:.4f} < {RECALL_MIN})")
        if not metrics["precision_ok"]:
            manquants.append(f"Precision ({metrics['precision']:.4f} < {PRECISION_MIN})")
        print("Critères non atteints : " + ", ".join(manquants))
    else:
        print("Tous les critères d'acceptation sont atteints.")


# ---------------------------------------------------------------------------
# 2. Tableau comparatif des modèles
# ---------------------------------------------------------------------------
def build_comparison_table(test_metrics: dict[str, dict]) -> pd.DataFrame:
    """Construit le tableau comparatif final (modèle × métrique)."""
    rows = []
    for name, m in test_metrics.items():
        rows.append({
            "Modèle": name,
            "Accuracy": round(m["accuracy"], 4),
            "Precision": round(m["precision"], 4),
            "Recall": round(m["recall"], 4),
            "F1-Score": round(m["f1"], 4),
            "AUC": round(m["auc"], 4),
            "PR-AUC": round(m["pr_auc"], 4),
            "Seuil": round(m["threshold"], 3),
        })
    return pd.DataFrame(rows).sort_values("AUC", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Importance par permutation
# ---------------------------------------------------------------------------
def compute_permutation_importance(
    pipe, X_test: pd.DataFrame, y_test: pd.Series, n_repeats: int = 5
) -> pd.DataFrame:
    """
    Importance par permutation sur le TEST.
    Renvoie un DataFrame trié (feature, importance moyenne, écart-type).
    """
    result = permutation_importance(
        pipe, X_test, y_test,
        n_repeats=n_repeats, random_state=42, n_jobs=-1, scoring="roc_auc",
    )
    df = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 4. Valeurs SHAP
# ---------------------------------------------------------------------------
def compute_shap_summary(pipe, X_sample: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule les valeurs SHAP moyennes (|SHAP|) sur un échantillon.
    Retourne un DataFrame (feature, mean_abs_shap) trié.
    """
    import shap

    pre = pipe.named_steps["preprocessor"]
    model = pipe.named_steps["model"]

    X_trans = pre.transform(X_sample)
    # Récupère les noms de colonnes transformées
    try:
        feature_names = pre.get_feature_names_out()
    except Exception:
        feature_names = [f"f{i}" for i in range(X_trans.shape[1])]

    explainer = shap.Explainer(model, X_trans)
    shap_values = explainer(X_trans)

    # Pour les modèles binaires, shap_values.values peut être 3D
    vals = shap_values.values
    if vals.ndim == 3:
        vals = vals[:, :, 1]
    mean_abs = np.abs(vals).mean(axis=0)

    return pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 5. Export CSV des scores clients (pour Power BI)
# ---------------------------------------------------------------------------
def export_scores_csv(
    df_scores: pd.DataFrame, out_path: str | Path
) -> Path:
    """Exporte le tableau de scores par client au format CSV."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_scores.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Scores exportés : %s (%d lignes)", out_path, len(df_scores))
    return out_path


# ---------------------------------------------------------------------------
# 6. Courbe ROC (données pour plotting)
# ---------------------------------------------------------------------------
def roc_curve_data(y_true: np.ndarray, y_proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Retourne (fpr, tpr) pour tracer la courbe ROC."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    return fpr, tpr