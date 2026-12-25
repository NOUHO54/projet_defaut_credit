"""
=====================================================================
Projet : Prédiction du défaut de crédit (TP Master 2 / ESATIC)
Fichier : app/dashboard.py
Rôle   : Tableau de bord Streamlit pour l'équipe data.
         - Saisie manuelle d'un client → score, segment, action
         - Vue des scores exportés (outputs/scores_clients_test.csv)
         - Métriques du modèle (outputs/comparison_table.csv)
         - Importance des variables (permutation + SHAP)

Lancement : streamlit run app/dashboard.py
=====================================================================
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Permet d'importer src.* depuis app/
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.data_processing import clean_undocumented_codes, create_features  # noqa: E402

# Chemins
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

MODEL_PATH = MODELS_DIR / "best_model.pkl"
NAME_PATH = MODELS_DIR / "best_model_name.pkl"
THRESHOLD_PATH = MODELS_DIR / "best_threshold.pkl"

# Features brutes attendues
RAW_FEATURES = [
    "LIMIT_BAL", "AGE", "EDUCATION",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]

MODEL_FEATURES = RAW_FEATURES + [
    "RETARD_RECENT", "NB_MOIS_RETARD", "TAUX_UTILISATION",
    "RATIO_PAIEMENT", "TENDANCE_FACTURE",
]

ACTIONS = {
    "Très élevé": "Contact immédiat, conseiller dédié, rééchelonnement",
    "Élevé": "Appel de prévention, échéancier adapté",
    "Modéré": "Rappels automatiques par SMS ou courriel",
    "Faible": "Suivi normal",
}


# ---------------------------------------------------------------------------
# Chargement (mis en cache)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    """Charge le modèle, son nom, son seuil."""
    missing = [path for path in (MODEL_PATH, NAME_PATH, THRESHOLD_PATH) if not path.exists()]
    if missing:
        st.error(
            f"Artefacts du modèle manquants : {missing}\n\n"
            "Lance d'abord `python main.py` pour l'entraîner."
        )
        st.stop()
    model = joblib.load(MODEL_PATH)
    name = joblib.load(NAME_PATH)
    threshold = float(joblib.load(THRESHOLD_PATH))
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        st.error(f"Seuil de décision invalide : {threshold}")
        st.stop()
    return model, str(name), threshold


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame | None:
    """Charge un CSV s'il existe, sinon retourne None."""
    if path.exists():
        return pd.read_csv(path)
    return None


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def segment_from_score(score: float) -> str:
    if score > 0.80:
        return "Très élevé"
    if score >= 0.60:
        return "Élevé"
    if score >= 0.40:
        return "Modéré"
    return "Faible"


def compute_explainable_score(df: pd.DataFrame) -> float:
    retard_norm = df["RETARD_RECENT"].clip(0, 8) / 8.0
    nb_retard_norm = df["NB_MOIS_RETARD"].clip(0, 6) / 6.0
    taux_util = df["TAUX_UTILISATION"].clip(0, 1)
    ratio_paiement = df["RATIO_PAIEMENT"].clip(0, 1)
    score = (
        0.35 * retard_norm
        + 0.25 * nb_retard_norm
        + 0.20 * taux_util
        + 0.20 * (1.0 - ratio_paiement)
    ).clip(0, 1)
    return float(score.iloc[0])


def predict_single(model, payload: dict) -> dict:
    """Prédit pour un client (dict des 21 features brutes)."""
    df = pd.DataFrame([{f: float(payload[f]) for f in RAW_FEATURES}])
    df = clean_undocumented_codes(df)
    df = create_features(df)
    X = df[MODEL_FEATURES]
    proba = float(model.predict_proba(X)[:, 1][0])
    score_expl = compute_explainable_score(df)
    segment = segment_from_score(proba)
    return {
        "probabilite_defaut": proba,
        "score_explicable": score_expl,
        "segment": segment,
        "action_recommandee": ACTIONS.get(segment, "Suivi normal"),
    }


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Défaut de crédit — Tableau de bord", layout="wide")
st.title("💳 Prédiction du défaut de crédit")
st.caption(
    "TP Master 2 / ESATIC — ⚠️ La cible UCI prédit un défaut **à 1 mois**, "
    "pas à 3 mois. Les scores sont des aides à la décision ; la décision reste humaine."
)

model, model_name, threshold = load_artifacts()

tab1, tab2, tab3, tab4 = st.tabs(
    ["🔮 Prédiction client", "📊 Scores exportés", "🏆 Performance modèle", "🧠 Importance variables"]
)

# ---------------------------------------------------------------------------
# Onglet 1 : prédiction manuelle
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Saisir les informations du client")

    col1, col2, col3 = st.columns(3)

    with col1:
        limit_bal = st.number_input("LIMIT_BAL (plafond)", min_value=0.0, value=200000.0, step=10000.0)
        age = st.number_input("AGE", min_value=18, max_value=100, value=35)
        education = st.selectbox(
            "EDUCATION", options=[1, 2, 3, 4],
            format_func=lambda x: {1: "1 — Graduate", 2: "2 — University", 3: "3 — High school", 4: "4 — Autre"}[x],
        )
        pay_0 = st.number_input("PAY_0 (retard dernier mois, -2 à 8)", min_value=-2, max_value=8, value=0)

    with col2:
        pay_2 = st.number_input("PAY_2", min_value=-2, max_value=8, value=0)
        pay_3 = st.number_input("PAY_3", min_value=-2, max_value=8, value=0)
        pay_4 = st.number_input("PAY_4", min_value=-2, max_value=8, value=0)
        pay_5 = st.number_input("PAY_5", min_value=-2, max_value=8, value=0)
        pay_6 = st.number_input("PAY_6", min_value=-2, max_value=8, value=0)

    with col3:
        st.markdown("**Factures (BILL_AMT1..6)**")
        bill_amt1 = st.number_input("BILL_AMT1", value=50000.0, step=1000.0)
        bill_amt2 = st.number_input("BILL_AMT2", value=48000.0, step=1000.0)
        bill_amt3 = st.number_input("BILL_AMT3", value=46000.0, step=1000.0)
        bill_amt4 = st.number_input("BILL_AMT4", value=44000.0, step=1000.0)
        bill_amt5 = st.number_input("BILL_AMT5", value=42000.0, step=1000.0)
        bill_amt6 = st.number_input("BILL_AMT6", value=40000.0, step=1000.0)

    with st.expander("Paiements (PAY_AMT1..6)"):
        c1, c2, c3 = st.columns(3)
        with c1:
            pay_amt1 = st.number_input("PAY_AMT1", value=5000.0, step=500.0)
            pay_amt2 = st.number_input("PAY_AMT2", value=5000.0, step=500.0)
        with c2:
            pay_amt3 = st.number_input("PAY_AMT3", value=5000.0, step=500.0)
            pay_amt4 = st.number_input("PAY_AMT4", value=5000.0, step=500.0)
        with c3:
            pay_amt5 = st.number_input("PAY_AMT5", value=5000.0, step=500.0)
            pay_amt6 = st.number_input("PAY_AMT6", value=5000.0, step=500.0)

    if st.button("🔮 Prédire", type="primary"):
        payload = {
            "LIMIT_BAL": limit_bal, "AGE": age, "EDUCATION": education,
            "PAY_0": pay_0, "PAY_2": pay_2, "PAY_3": pay_3,
            "PAY_4": pay_4, "PAY_5": pay_5, "PAY_6": pay_6,
            "BILL_AMT1": bill_amt1, "BILL_AMT2": bill_amt2, "BILL_AMT3": bill_amt3,
            "BILL_AMT4": bill_amt4, "BILL_AMT5": bill_amt5, "BILL_AMT6": bill_amt6,
            "PAY_AMT1": pay_amt1, "PAY_AMT2": pay_amt2, "PAY_AMT3": pay_amt3,
            "PAY_AMT4": pay_amt4, "PAY_AMT5": pay_amt5, "PAY_AMT6": pay_amt6,
        }
        res = predict_single(model, payload)

        c1, c2, c3 = st.columns(3)
        c1.metric("Probabilité de défaut", f"{res['probabilite_defaut']:.2%}")
        c2.metric("Score explicable", f"{res['score_explicable']:.3f}")
        c3.metric("Segment", res["segment"])

        st.info(f"**Action recommandée** : {res['action_recommandee']}")
        st.caption(f"Modèle : {model_name} | Seuil OOF : {threshold:.3f}")

# ---------------------------------------------------------------------------
# Onglet 2 : scores exportés
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Scores exportés par client (test)")
    df_scores = load_csv(OUTPUTS_DIR / "scores_clients_test.csv")
    if df_scores is None:
        st.warning("Aucun fichier scores_clients_test.csv. Lance `python main.py`.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Clients", len(df_scores))
        c2.metric("Taux de défaut réel", f"{df_scores['DEFAULT_REEL'].mean():.2%}")
        c3.metric("Probabilité moyenne", f"{df_scores['PROBA_DEFAUT'].mean():.2%}")
        c4.metric("Segments à risque (Élevé + Très élevé)",
                  f"{(df_scores['SEGMENT'].isin(['Élevé', 'Très élevé'])).mean():.2%}")

        st.dataframe(
            df_scores.sort_values("PROBA_DEFAUT", ascending=False).head(200),
            use_container_width=True,
        )

        # Répartition des segments
        st.bar_chart(df_scores["SEGMENT"].value_counts())

# ---------------------------------------------------------------------------
# Onglet 3 : performance du modèle
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Tableau comparatif des modèles (test)")
    comp = load_csv(OUTPUTS_DIR / "comparison_table.csv")
    if comp is None:
        st.warning("Aucun fichier comparison_table.csv. Lance `python main.py`.")
    else:
        st.dataframe(comp, use_container_width=True)

        st.markdown(
            "**Critères d'acceptation du cahier des charges (test)** : "
            "AUC ≥ 0,76 | Recall ≥ 0,60 | Precision ≥ 0,45"
        )
        st.caption(
            "Le seuil est choisi selon le coût 5×FN / 1×FP ; les résultats et le compromis "
            "entre rappel et précision dépendent des données et du modèle entraîné."
        )

# ---------------------------------------------------------------------------
# Onglet 4 : importance des variables
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Importance des variables")
    perm = load_csv(OUTPUTS_DIR / "permutation_importance.csv")
    shap = load_csv(OUTPUTS_DIR / "shap_importance.csv")

    if perm is not None:
        st.markdown("**Permutation importance (AUC)**")
        st.dataframe(perm.head(15), use_container_width=True)
        st.bar_chart(perm.head(15).set_index("feature")["importance_mean"])
    if shap is not None:
        st.markdown("**|SHAP| moyen**")
        st.dataframe(shap.head(15), use_container_width=True)
        st.bar_chart(shap.head(15).set_index("feature")["mean_abs_shap"])

st.caption("⚠️ Rappel : cible UCI = défaut à 1 mois. Ne pas appliquer tel quel à une banque ivoirienne.")