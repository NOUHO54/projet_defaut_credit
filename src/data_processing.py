"""
=====================================================================
Projet : Prédiction du défaut de crédit (TP Master 2 / ESATIC)
Fichier : src/data_processing.py
Rôle   : Chargement, nettoyage, création de variables, split stratifié,
         et construction du ColumnTransformer (One-Hot + StandardScaler).

⚠️ IMPORTANT — Horizon de la cible
---------------------------------------------------------------------
Ce module utilise le jeu "Default of Credit Card Clients" (UCI/Kaggle).
La cible `default.payment.next.month` prédit un défaut **à 1 mois**,
PAS à 3 mois. Le cahier des charges mentionne un horizon à 3 mois :
ce jeu sert donc à valider la chaîne de traitement, pas à mesurer la
performance réelle à 3 mois. Aucune variable fictive n'est inventée.
=====================================================================
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.30

# Colonnes exclues du modèle
ID_COL = "ID"
TARGET_RAW = "default.payment.next.month"
TARGET = "DEFAULT"

# Variables sensibles : EXCLUES du modèle, conservées pour l'audit de biais
SENSITIVE_COLS = ["SEX", "MARRIAGE"]

# Colonnes numériques (après feature engineering)
NUMERIC_COLS = [
    "LIMIT_BAL", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    "RETARD_RECENT", "NB_MOIS_RETARD", "TAUX_UTILISATION",
    "RATIO_PAIEMENT", "TENDANCE_FACTURE",
]

# Colonnes finales utilisées par le modèle (SEX et MARRIAGE exclus)
MODEL_FEATURES = NUMERIC_COLS + ["EDUCATION"]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Chargement
# ---------------------------------------------------------------------------
def load_raw_data(csv_path: str | Path) -> pd.DataFrame:
    """
    Charge le CSV brut Kaggle et renomme la cible en DEFAULT.

    Paramètres
    ----------
    csv_path : chemin vers data/raw/UCI_Credit_Card.csv

    Retourne
    --------
    DataFrame brut avec la colonne DEFAULT.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

    df = pd.read_csv(csv_path)
    logger.info("Données chargées : %s lignes × %s colonnes", *df.shape)

    # Renommage de la cible
    if TARGET_RAW not in df.columns:
        raise KeyError(f"Colonne cible '{TARGET_RAW}' absente du CSV.")
    df = df.rename(columns={TARGET_RAW: TARGET})

    # Suppression d'une éventuelle colonne 'Unnamed: 0' (versions Kaggle)
    unnamed = [c for c in df.columns if c.startswith("Unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed)
        logger.info("Colonnes 'Unnamed' supprimées : %s", unnamed)

    return df


# ---------------------------------------------------------------------------
# 2. Nettoyage des codes non documentés
# ---------------------------------------------------------------------------
def clean_undocumented_codes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Traite les codes non documentés du jeu UCI, avec justification :

    - EDUCATION : 0, 5, 6 ne sont pas définis dans la documentation UCI
      (1=graduate, 2=university, 3=high school, 4=other).
      → On les regroupe dans la catégorie 4 "other".
    - MARRIAGE : 0 n'est pas défini (1=married, 2=single, 3=other).
      → On le regroupe dans la catégorie 3 "other".
      (MARRIAGE est de toute façon exclu du modèle, mais on nettoie
      pour l'audit de biais.)
    - PAY_0..PAY_6 : la documentation UCI définit -1 comme un paiement à
      temps et 1..9 comme un retard de 1 à 9 mois ou plus. Les codes -2 et 0
      présents dans le CSV ne sont pas définis dans cette documentation.
      On conserve tous ces codes ; les variables de retard ne comptent que
      les valeurs strictement positives (> 0).
    """
    df = df.copy()

    # EDUCATION : 0, 5, 6 → 4 (other)
    if "EDUCATION" in df.columns:
        mask = df["EDUCATION"].isin([0, 5, 6])
        n = int(mask.sum())
        df.loc[mask, "EDUCATION"] = 4
        logger.info("EDUCATION : %d valeurs (0/5/6) -> 4 (other)", n)

    # MARRIAGE : 0 → 3 (other)
    if "MARRIAGE" in df.columns:
        mask = df["MARRIAGE"] == 0
        n = int(mask.sum())
        df.loc[mask, "MARRIAGE"] = 3
        logger.info("MARRIAGE : %d valeurs (0) -> 3 (other)", n)

    # PAY_* : rien à modifier, mais on documente
    pay_cols = [c for c in df.columns if c.startswith("PAY_")]
    for c in pay_cols:
        n_neg = int((df[c] < 0).sum())
        if n_neg:
            logger.info("%s : %d valeurs négatives (-2/-1) conservées", c, n_neg)

    return df


# ---------------------------------------------------------------------------
# 3. Feature engineering (5 variables du cahier des charges)
# ---------------------------------------------------------------------------
def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crée les 5 variables demandées dans le cahier des charges :

    - RETARD_RECENT     = max(PAY_0, 0)
    - NB_MOIS_RETARD    = nb de PAY_0, PAY_2..PAY_6 strictement > 0
    - TAUX_UTILISATION  = BILL_AMT1 / LIMIT_BAL, borné [0, 1]
    - RATIO_PAIEMENT    = somme(PAY_AMT1..5) / somme(BILL_AMT2..6),
                          borné [0, 1] ; 1 si somme factures <= 0
    - TENDANCE_FACTURE  = (BILL_AMT1 - BILL_AMT6) / LIMIT_BAL
    """
    df = df.copy()

    # 1) RETARD_RECENT
    df["RETARD_RECENT"] = df["PAY_0"].clip(lower=0)

    # 2) NB_MOIS_RETARD
    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    df["NB_MOIS_RETARD"] = (df[pay_cols] > 0).sum(axis=1)

    # 3) TAUX_UTILISATION
    # LIMIT_BAL peut être 0 dans de rares cas → on protège la division
    limit = df["LIMIT_BAL"].replace(0, np.nan)
    df["TAUX_UTILISATION"] = (df["BILL_AMT1"] / limit).clip(0, 1).fillna(0.0)

    # 4) RATIO_PAIEMENT
    num = df[["PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5"]].sum(axis=1)
    den = df[["BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]].sum(axis=1)
    ratio = np.where(den <= 0, 1.0, num / den.replace(0, np.nan))
    df["RATIO_PAIEMENT"] = np.clip(ratio, 0, 1)

    # 5) TENDANCE_FACTURE
    df["TENDANCE_FACTURE"] = (df["BILL_AMT1"] - df["BILL_AMT6"]) / limit
    df["TENDANCE_FACTURE"] = df["TENDANCE_FACTURE"].fillna(0.0)

    return df


# ---------------------------------------------------------------------------
# 4. Split stratifié 70/30
# ---------------------------------------------------------------------------
def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Sépare en train/test stratifié (70/30, random_state=42).
    Retourne X_train, X_test, y_train, y_test.
    """
    # On garde les colonnes sensibles à part (pour l'audit de biais)
    # et on exclut ID et la cible des features.
    drop_cols = [ID_COL, TARGET]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    logger.info(
        "Split : train=%d (%.1f%% défaut), test=%d (%.1f%% défaut)",
        len(X_train), y_train.mean() * 100,
        len(X_test), y_test.mean() * 100,
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 5. ColumnTransformer (ajusté sur le train uniquement)
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """
    Construit le ColumnTransformer :
    - Variables numériques : imputation médiane + StandardScaler
    - Variables catégorielles : imputation mode + One-Hot

    ⚠️ SEX et MARRIAGE ne sont PAS dans MODEL_FEATURES :
    ils sont exclus du modèle et réservés à l'audit de biais.
    """
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_COLS),
            ("cat", categorical_pipe, ["EDUCATION"]),
        ],
        remainder="drop",  # tout le reste (ID, SEX, MARRIAGE, cible) est ignoré
    )
    return preprocessor


# ---------------------------------------------------------------------------
# 6. Fonction utilitaire de bout en bout
# ---------------------------------------------------------------------------
def prepare_data(csv_path: str | Path) -> dict:
    """
    Pipeline complet de préparation :
        load → clean → features → split → preprocessor (non ajusté)

    Retourne un dict avec :
        - X_train, X_test, y_train, y_test
        - X_train_sensitive, X_test_sensitive (SEX, MARRIAGE pour audit)
        - preprocessor (non ajusté, à fit sur X_train)
        - model_features (liste des colonnes d'entrée du modèle)
    """
    df = load_raw_data(csv_path)
    df = clean_undocumented_codes(df)
    df = create_features(df)

    # Audit de biais : on extrait SEX et MARRIAGE avant le split
    sensitive = df[[c for c in SENSITIVE_COLS if c in df.columns]].copy()

    X_train, X_test, y_train, y_test = split_data(df)

    # Alignement des colonnes sensibles sur les index train/test
    X_train_sensitive = sensitive.loc[X_train.index]
    X_test_sensitive = sensitive.loc[X_test.index]

    preprocessor = build_preprocessor()

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_sensitive": X_train_sensitive,
        "X_test_sensitive": X_test_sensitive,
        "preprocessor": preprocessor,
        "model_features": MODEL_FEATURES,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": ["EDUCATION"],
        "sensitive_cols": SENSITIVE_COLS,
    }


# ---------------------------------------------------------------------------
# 7. Exécution directe (smoke test)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    data = prepare_data("data/raw/UCI_Credit_Card.csv")

    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    print("\n=== Vérifications ===")
    print(f"X_train : {X_train.shape}")
    print(f"X_test  : {X_test.shape}")
    print(f"y_train : {y_train.shape} | taux défaut = {y_train.mean()*100:.2f}%")
    print(f"y_test  : {y_test.shape} | taux défaut = {y_test.mean()*100:.2f}%")
    print(f"Colonnes sensibles train : {data['X_train_sensitive'].shape}")
    print(f"Colonnes du modèle : {len(data['model_features'])} features")

    # Ajustement du preprocessor sur le train uniquement
    pre = data["preprocessor"]
    Xt_train = pre.fit_transform(X_train)
    Xt_test = pre.transform(X_test)
    print(f"\nAprès ColumnTransformer : train={Xt_train.shape}, test={Xt_test.shape}")

    print("\n=== Vérification anti-fuite ===")
    print("SEX dans les features ? ", "SEX" in data["model_features"])
    print("MARRIAGE dans les features ? ", "MARRIAGE" in data["model_features"])
    print("ID dans les features ? ", "ID" in data["model_features"])
    print("Cible dans les features ? ", "DEFAULT" in data["model_features"])