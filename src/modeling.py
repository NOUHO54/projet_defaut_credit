"""
=====================================================================
Projet : Prédiction du défaut de crédit (TP Master 2 / ESATIC)
Fichier : src/modeling.py
Rôle   : Définition des 5 modèles, gestion du déséquilibre,
         validation croisée stratifiée à 5 plis, recherche du seuil
         optimal sur le train (coût 5× d'un défaut manqué).

⚠️ Le test n'est JAMAIS utilisé ici : uniquement train + CV.
=====================================================================
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.data_processing import RANDOM_STATE, build_preprocessor

logger = logging.getLogger(__name__)

# Coût d'un défaut manqué / coût d'une fausse alerte (hypothèse du cahier des charges)
COST_FN = 5.0
COST_FP = 1.0

# Plage de seuils explorés
THRESHOLDS = np.linspace(0.05, 0.95, 91)


# ---------------------------------------------------------------------------
# 1. Définition des modèles
# ---------------------------------------------------------------------------
def get_models() -> dict[str, Any]:
    """
    Retourne un dict {nom_modele: estimateur} conforme au cahier des charges.

    Gestion du déséquilibre :
    - Logistic Regression : class_weight="balanced"
    - Random Forest       : class_weight="balanced"
    - Gradient Boosting   : PAS de class_weight natif → sample_weight passé au fit
    - SVM                 : class_weight="balanced"
    - XGBoost             : scale_pos_weight ≈ ratio négatifs/positifs ≈ 3.5
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "SVM": SVC(
            probability=True, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "XGBoost": XGBClassifier(
            eval_metric="logloss",
            scale_pos_weight=3.5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


# ---------------------------------------------------------------------------
# 2. Calcul des poids d'échantillon pour Gradient Boosting
# ---------------------------------------------------------------------------
def compute_sample_weights(y: pd.Series) -> np.ndarray:
    """
    Pondération binaire : les défauts (y=1) pèsent plus que les sains (y=0).
    Ratio = (n_0 / n_1) sur le train.
    """
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    weight_pos = n_neg / max(n_pos, 1)
    return np.where(y == 1, weight_pos, 1.0)


# ---------------------------------------------------------------------------
# 3. Évaluation d'un modèle à un seuil donné
# ---------------------------------------------------------------------------
def evaluate_at_threshold(
    y_true: np.ndarray, y_proba: np.ndarray, threshold: float
) -> dict[str, float]:
    """Calcule les métriques à un seuil de décision donné."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float((y_pred == y_true).mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }


# ---------------------------------------------------------------------------
# 4. Choix du seuil par coût métier (5× FN + 1× FP)
# ---------------------------------------------------------------------------
def choose_threshold_by_cost(
    y_true: np.ndarray, y_proba: np.ndarray
) -> tuple[float, float]:
    """
    Parcourt THRESHOLDS et retient celui qui minimise :
        coût = 5 × FN + 1 × FP
    Retourne (seuil_optimal, coût_minimal).
    """
    best_thr = 0.5
    best_cost = float("inf")
    for thr in THRESHOLDS:
        y_pred = (y_proba >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        cost = COST_FN * fn + COST_FP * fp
        if cost < best_cost:
            best_cost = cost
            best_thr = float(thr)
    return best_thr, best_cost


# ---------------------------------------------------------------------------
# 5. Validation croisée stratifiée à 5 plis
# ---------------------------------------------------------------------------
@dataclass
class CVResult:
    name: str
    fold_metrics: list[dict[str, float]]
    mean_metrics: dict[str, float]
    std_metrics: dict[str, float]
    best_threshold: float
    oof_proba: np.ndarray
    oof_true: np.ndarray
    total_cost: float


def run_cv(
    name: str,
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
) -> CVResult:
    """
    Validation croisée stratifiée à 5 plis sur le TRAIN uniquement.
    - Le preprocessor est ajusté DANS chaque pli (pas de fuite).
    - Gradient Boosting reçoit sample_weight au fit.
    - Calcule les probabilités out-of-fold (OOF) pour choisir le seuil.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof_proba = np.zeros(len(y_train))
    oof_true = np.asarray(y_train)
    fold_metrics: list[dict[str, float]] = []

    is_gb = name == "Gradient Boosting"

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train), start=1):
        X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
        y_tr, y_va = y_train.iloc[tr_idx], y_train.iloc[va_idx]

        pipe = Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ])

        if is_gb:
            sw = compute_sample_weights(y_tr)
            pipe.fit(X_tr, y_tr, model__sample_weight=sw)
        else:
            pipe.fit(X_tr, y_tr)

        proba = pipe.predict_proba(X_va)[:, 1]
        oof_proba[va_idx] = proba

        m = evaluate_at_threshold(np.asarray(y_va), proba, threshold=0.5)
        fold_metrics.append(m)
        logger.info(
            "[%s] pli %d/%d — AUC=%.4f Recall=%.4f Precision=%.4f",
            name, fold, n_splits, m["auc"], m["recall"], m["precision"],
        )

    # Choix du seuil sur les prédictions OOF (donc sur le train)
    best_thr, total_cost = choose_threshold_by_cost(oof_true, oof_proba)

    # Métriques au seuil optimal
    for fm in fold_metrics:
        pass  # on garde les métriques par pli à 0.5 pour info

    oof_at_thr = evaluate_at_threshold(oof_true, oof_proba, best_thr)

    mean_metrics = {
        k: float(np.mean([fm[k] for fm in fold_metrics]))
        for k in fold_metrics[0]
    }
    mean_metrics["threshold_oof"] = best_thr
    mean_metrics["auc_oof"] = oof_at_thr["auc"]
    mean_metrics["pr_auc_oof"] = oof_at_thr["pr_auc"]
    mean_metrics["recall_oof"] = oof_at_thr["recall"]
    mean_metrics["precision_oof"] = oof_at_thr["precision"]
    mean_metrics["f1_oof"] = oof_at_thr["f1"]

    std_metrics = {
        k: float(np.std([fm[k] for fm in fold_metrics]))
        for k in fold_metrics[0]
    }

    return CVResult(
        name=name,
        fold_metrics=fold_metrics,
        mean_metrics=mean_metrics,
        std_metrics=std_metrics,
        best_threshold=best_thr,
        oof_proba=oof_proba,
        oof_true=oof_true,
        total_cost=total_cost,
    )


# ---------------------------------------------------------------------------
# 6. Entraînement final sur tout le train
# ---------------------------------------------------------------------------
def fit_final_model(
    name: str, estimator: Any, X_train: pd.DataFrame, y_train: pd.Series
) -> Pipeline:
    """Réentraîne le pipeline complet sur tout le train avec le seuil OOF."""
    pipe = Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("model", estimator),
    ])
    if name == "Gradient Boosting":
        sw = compute_sample_weights(y_train)
        pipe.fit(X_train, y_train, model__sample_weight=sw)
    else:
        pipe.fit(X_train, y_train)
    return pipe


# ---------------------------------------------------------------------------
# 7. Sélection du meilleur modèle (sur la base du coût OOF)
# ---------------------------------------------------------------------------
def select_best_model(results: list[CVResult]) -> CVResult:
    """
    Critère : coût total OOF minimal (5×FN + FP).
    En cas d'égalité, on départage par AUC OOF.
    """
    return sorted(results, key=lambda r: (r.total_cost, -r.mean_metrics["auc_oof"]))[0]