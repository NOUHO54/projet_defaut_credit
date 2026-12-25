"""
=====================================================================
Projet : Prédiction du défaut de crédit (TP Master 2 / ESATIC)
Fichier : main.py
Rôle   : Orchestrateur de bout en bout :
         1) Préparation des données
         2) CV des 5 modèles sur le train
         3) Sélection du meilleur modèle (coût OOF minimal)
         4) Entraînement final sur tout le train
         5) Évaluation unique sur le test
         6) Importance par permutation + SHAP
         7) Score de risque (probabilité + score explicable)
         8) Segmentation et actions recommandées
         9) Export CSV des scores (pour Power BI)
        10) Suivi MLflow

⚠️ Horizon : la cible `default.payment.next.month` prédit un défaut
   à 1 mois, PAS à 3 mois. Aucune variable fictive n'est inventée.
=====================================================================
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd


from src.data_processing import prepare_data, RANDOM_STATE
from src.evaluation import (
    build_comparison_table,
    compute_permutation_importance,
    compute_shap_summary,
    evaluate_on_test,
    export_scores_csv,
    print_test_report,
)
from src.modeling import (
    fit_final_model,
    get_models,
    run_cv,
    select_best_model,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Chemins
DATA_RAW = Path("data/raw/UCI_Credit_Card.csv")
MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("outputs")


# ---------------------------------------------------------------------------
# Score de risque explicable (formule du cahier des charges)
# ---------------------------------------------------------------------------
def compute_explainable_score(df: pd.DataFrame) -> pd.Series:
    """
    Score explicable entre 0 et 1, formule du cahier des charges :
        0,35 * (RETARD_RECENT / 8)
      + 0,25 * (NB_MOIS_RETARD / 6)
      + 0,20 * TAUX_UTILISATION
      + 0,20 * (1 - RATIO_PAIEMENT)

    Les poids sont des hypothèses de départ à ajuster.
    """
    retard_norm = (df["RETARD_RECENT"].clip(0, 8)) / 8.0
    nb_retard_norm = (df["NB_MOIS_RETARD"].clip(0, 6)) / 6.0
    taux_util = df["TAUX_UTILISATION"].clip(0, 1)
    ratio_paiement = df["RATIO_PAIEMENT"].clip(0, 1)

    score = (
        0.35 * retard_norm
        + 0.25 * nb_retard_norm
        + 0.20 * taux_util
        + 0.20 * (1.0 - ratio_paiement)
    )
    return score.clip(0, 1)


# ---------------------------------------------------------------------------
# Segmentation par risque
# ---------------------------------------------------------------------------
def segment_from_score(score: pd.Series) -> pd.Series:
    """Segmente selon les seuils du cahier des charges."""
    def _seg(s: float) -> str:
        if s > 0.80:
            return "Très élevé"
        if s >= 0.60:
            return "Élevé"
        if s >= 0.40:
            return "Modéré"
        return "Faible"
    return score.apply(_seg)


def action_from_segment(segment: str) -> str:
    """Action recommandée selon le segment (cahier des charges)."""
    mapping = {
        "Très élevé": "Contact immédiat, conseiller dédié, rééchelonnement",
        "Élevé": "Appel de prévention, échéancier adapté",
        "Modéré": "Rappels automatiques par SMS ou courriel",
        "Faible": "Suivi normal",
    }
    return mapping.get(segment, "Suivi normal")


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------
def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # 1) Préparation des données
    # ------------------------------------------------------------------
    logger.info("=== 1) Préparation des données ===")
    data = prepare_data(DATA_RAW)
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    # ------------------------------------------------------------------
    # 2) CV des 5 modèles sur le train
    # ------------------------------------------------------------------
    logger.info("=== 2) Validation croisée (5 plis stratifiés) ===")
    results = []
    for name, est in get_models().items():
        logger.info(">>> CV pour %s", name)
        results.append(run_cv(name, est, X_train, y_train))

    # ------------------------------------------------------------------
    # 3) Sélection du meilleur modèle
    # ------------------------------------------------------------------
    best = select_best_model(results)
    logger.info(
        "=== 3) Meilleur modèle : %s | seuil OOF = %.3f | coût OOF = %.0f ===",
        best.name, best.best_threshold, best.total_cost,
    )

    # ------------------------------------------------------------------
    # 4) Entraînement final sur tout le train
    # ------------------------------------------------------------------
    logger.info("=== 4) Entraînement final sur tout le train ===")
    base_estimator = get_models()[best.name]
    pipe_raw = fit_final_model(best.name, base_estimator, X_train, y_train)

    final_model = pipe_raw

    joblib.dump(final_model, MODELS_DIR / "best_model.pkl")
    joblib.dump(best.name, MODELS_DIR / "best_model_name.pkl")
    joblib.dump(best.best_threshold, MODELS_DIR / "best_threshold.pkl")

    # ------------------------------------------------------------------
    # 5) Évaluation UNIQUE sur le test
    # ------------------------------------------------------------------
    logger.info("=== 5) Évaluation finale sur le TEST ===")
    proba_test = final_model.predict_proba(X_test)[:, 1]
    test_metrics = evaluate_on_test(y_test, proba_test, best.best_threshold)
    print_test_report(best.name, test_metrics)

    # Tableau comparatif complet (tous les modèles évalués sur le test,
    # avec leur seuil OOF respectif — aucun ajustement sur le test)
    all_test = {}
    for res in results:
        p = fit_final_model(res.name, get_models()[res.name], X_train, y_train)
        pr = p.predict_proba(X_test)[:, 1]
        all_test[res.name] = evaluate_on_test(y_test, pr, res.best_threshold)

    comparison = build_comparison_table(all_test)
    print("\n=== Tableau comparatif final ===")
    print(comparison.to_string(index=False))
    comparison.to_csv(OUTPUTS_DIR / "comparison_table.csv", index=False)

    # ------------------------------------------------------------------
    # 6) Importance par permutation + SHAP
    # ------------------------------------------------------------------
    logger.info("=== 6) Importance des variables ===")
    perm_imp = compute_permutation_importance(pipe_raw, X_test, y_test, n_repeats=5)
    perm_imp.to_csv(OUTPUTS_DIR / "permutation_importance.csv", index=False)
    print("\nTop 10 importance par permutation (AUC) :")
    print(perm_imp.head(10).to_string(index=False))

    shap_sample = X_test.sample(n=min(1000, len(X_test)), random_state=RANDOM_STATE)
    try:
        shap_df = compute_shap_summary(pipe_raw, shap_sample)
        shap_df.to_csv(OUTPUTS_DIR / "shap_importance.csv", index=False)
        print("\nTop 10 |SHAP| moyens :")
        print(shap_df.head(10).to_string(index=False))
    except Exception as e:
        logger.warning("SHAP échoué (%s) — étape ignorée.", e)

    # ------------------------------------------------------------------
    # 7) Score de risque et segmentation
    # ------------------------------------------------------------------
    logger.info("=== 7) Score de risque par client ===")
    df_scores = X_test.copy()
    df_scores["DEFAULT_REEL"] = y_test.values
    df_scores["PROBA_DEFAUT"] = proba_test
    df_scores["SCORE_EXPLICABLE"] = compute_explainable_score(X_test).values
    df_scores["SEGMENT"] = segment_from_score(df_scores["PROBA_DEFAUT"]).values
    df_scores["ACTION_RECOMMANDEE"] = df_scores["SEGMENT"].apply(action_from_segment)

    # ------------------------------------------------------------------
    # 8) Export CSV pour Power BI
    # ------------------------------------------------------------------
    logger.info("=== 8) Export CSV des scores ===")
    export_cols = [
        "PROBA_DEFAUT", "SCORE_EXPLICABLE", "SEGMENT", "ACTION_RECOMMANDEE",
        "DEFAULT_REEL", "RETARD_RECENT", "NB_MOIS_RETARD",
        "TAUX_UTILISATION", "RATIO_PAIEMENT", "TENDANCE_FACTURE",
        "LIMIT_BAL", "AGE",
    ]
    export_cols = [c for c in export_cols if c in df_scores.columns]
    export_scores_csv(
        df_scores[export_cols].reset_index(drop=True),
        OUTPUTS_DIR / "scores_clients_test.csv",
    )

    # ------------------------------------------------------------------
    # 9) MLflow — logging de l'expérience
    # ------------------------------------------------------------------
    logger.info("=== 9) Logging MLflow ===")
    try:
        mlflow.set_experiment("default_credit_prediction")
        with mlflow.start_run(run_name=f"best_{best.name.replace(' ', '_')}"):
            mlflow.log_param("best_model", best.name)
            mlflow.log_param("threshold_oof", best.best_threshold)
            mlflow.log_param("n_features", len(data["model_features"]))
            mlflow.log_param("horizon", "1 mois (cible UCI native)")
            for k, v in test_metrics.items():
                if isinstance(v, (int, float, bool)):
                    mlflow.log_metric(f"test_{k}", float(v))
            mlflow.log_artifact(str(OUTPUTS_DIR / "comparison_table.csv"))
            mlflow.log_artifact(str(OUTPUTS_DIR / "permutation_importance.csv"))
            mlflow.log_artifact(str(OUTPUTS_DIR / "scores_clients_test.csv"))
            mlflow.sklearn.log_model(final_model, "model")
            logger.info("Run MLflow loggé.")
    except Exception as e:
        logger.warning("MLflow échoué (%s) — étape ignorée.", e)

    logger.info("=== Pipeline terminé avec succès ===")
    logger.info("Artefacts dans : %s et %s", MODELS_DIR, OUTPUTS_DIR)


if __name__ == "__main__":
    main()
