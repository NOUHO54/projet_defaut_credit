"""
=====================================================================
Projet : Prédiction du défaut de crédit (TP Master 2 / ESATIC)
Fichier : app/api.py
Rôle   : API Flask exposant le modèle entraîné.
         POST /predict : reçoit les 21 features brutes d'un client,
         recalcule les 5 variables créées, renvoie probabilité,
         segment et action recommandée.
         GET  /health  : vérifie que l'API et le modèle sont chargés.

⚠️ Horizon : la cible UCI prédit un défaut à 1 mois, PAS à 3 mois.
=====================================================================
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_processing import clean_undocumented_codes, create_features

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Chemins
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "best_model.pkl"
NAME_PATH = MODELS_DIR / "best_model_name.pkl"
THRESHOLD_PATH = MODELS_DIR / "best_threshold.pkl"

# Features brutes attendues dans le JSON (21 colonnes)
RAW_FEATURES = [
    "LIMIT_BAL", "AGE", "EDUCATION",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]

# Colonnes finales attendues par le pipeline (après feature engineering)
MODEL_FEATURES = RAW_FEATURES + [
    "RETARD_RECENT", "NB_MOIS_RETARD", "TAUX_UTILISATION",
    "RATIO_PAIEMENT", "TENDANCE_FACTURE",
]

# Mapping segment → action (cahier des charges)
ACTIONS = {
    "Très élevé": "Contact immédiat, conseiller dédié, rééchelonnement",
    "Élevé": "Appel de prévention, échéancier adapté",
    "Modéré": "Rappels automatiques par SMS ou courriel",
    "Faible": "Suivi normal",
}


# ---------------------------------------------------------------------------
# Chargement du modèle au démarrage
# ---------------------------------------------------------------------------
def load_model():
    """Charge le modèle, son nom et son seuil depuis models/."""
    missing = [path for path in (MODEL_PATH, NAME_PATH, THRESHOLD_PATH) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Artefacts du modèle manquants : {missing}. "
            "Lance d'abord `python main.py`."
        )
    model = joblib.load(MODEL_PATH)
    name = joblib.load(NAME_PATH)
    threshold = float(joblib.load(THRESHOLD_PATH))
    if not 0 <= threshold <= 1 or not math.isfinite(threshold):
        raise ValueError(f"Seuil de décision invalide : {threshold}")
    logger.info("Modèle chargé : %s (seuil=%.3f)", name, threshold)
    return model, str(name), threshold


MODEL, MODEL_NAME, THRESHOLD = load_model()


# ---------------------------------------------------------------------------
# Score explicable et segmentation
# ---------------------------------------------------------------------------
def compute_explainable_score(df: pd.DataFrame) -> pd.Series:
    """Formule du cahier des charges (poids hypothétiques à ajuster)."""
    retard_norm = df["RETARD_RECENT"].clip(0, 8) / 8.0
    nb_retard_norm = df["NB_MOIS_RETARD"].clip(0, 6) / 6.0
    taux_util = df["TAUX_UTILISATION"].clip(0, 1)
    ratio_paiement = df["RATIO_PAIEMENT"].clip(0, 1)
    score = (
        0.35 * retard_norm
        + 0.25 * nb_retard_norm
        + 0.20 * taux_util
        + 0.20 * (1.0 - ratio_paiement)
    )
    return score.clip(0, 1)


def segment_from_score(score: float) -> str:
    """Segmente selon les seuils du cahier des charges."""
    if score > 0.80:
        return "Très élevé"
    if score >= 0.60:
        return "Élevé"
    if score >= 0.40:
        return "Modéré"
    return "Faible"


# ---------------------------------------------------------------------------
# Validation du payload
# ---------------------------------------------------------------------------
def validate_payload(payload: dict) -> tuple[bool, str]:
    """Vérifie que toutes les features brutes sont présentes et numériques."""
    if not isinstance(payload, dict):
        return False, "Le corps de la requête doit être un objet JSON."
    missing = [f for f in RAW_FEATURES if f not in payload]
    if missing:
        return False, f"Features manquantes : {missing}"
    for f in RAW_FEATURES:
        if isinstance(payload[f], bool):
            return False, f"Feature '{f}' doit être un nombre fini."
        try:
            value = float(payload[f])
        except (TypeError, ValueError):
            return False, f"Feature '{f}' non numérique : {payload[f]!r}"
        if not math.isfinite(value):
            return False, f"Feature '{f}' doit être un nombre fini."
    return True, ""


# ---------------------------------------------------------------------------
# Application Flask
# ---------------------------------------------------------------------------
app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    """Endpoint de santé : confirme que l'API et le modèle sont prêts."""
    return jsonify({
        "status": "ok",
        "model": MODEL_NAME,
        "threshold": THRESHOLD,
        "horizon": "1 mois (cible UCI native)",
        "n_features_raw": len(RAW_FEATURES),
        "n_features_model": len(MODEL_FEATURES),
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body JSON : les 21 features brutes d'un client.
    Retour :
        - probabilite_defaut : float [0,1]
        - score_explicable   : float [0,1]
        - segment            : "Faible" | "Modéré" | "Élevé" | "Très élevé"
        - action_recommandee : str
        - prediction         : 0 | 1 (au seuil OOF)
    """
    payload = request.get_json(silent=True)
    ok, err = validate_payload(payload)
    if not ok:
        return jsonify({"error": err}), 400

    # Applique les mêmes corrections et variables dérivées que l'entraînement.
    df = pd.DataFrame([{f: float(payload[f]) for f in RAW_FEATURES}])
    df = clean_undocumented_codes(df)
    df = create_features(df)

    # Réordonnancement des colonnes attendues par le pipeline
    X = df[MODEL_FEATURES]

    # Prédiction
    proba = float(MODEL.predict_proba(X)[:, 1][0])
    pred = int(proba >= THRESHOLD)
    score_expl = float(compute_explainable_score(df).iloc[0])
    segment = segment_from_score(proba)
    action = ACTIONS.get(segment, "Suivi normal")

    return jsonify({
        "probabilite_defaut": round(proba, 4),
        "score_explicable": round(score_expl, 4),
        "segment": segment,
        "action_recommandee": action,
        "prediction": pred,
        "seuil_utilise": THRESHOLD,
        "modele": MODEL_NAME,
    })


# ---------------------------------------------------------------------------
# Exécution directe
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)