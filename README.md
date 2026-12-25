# Prédiction du défaut de paiement par carte de crédit

Projet de machine learning qui explore le jeu **Default of Credit Card Clients**, prépare les données, compare plusieurs classifieurs et produit des scores de risque consultables dans un tableau de bord ou via une API.

## Contexte du projet

Ce projet pédagogique de Master 2 (ESATIC) porte sur l’analyse du risque de défaut de paiement par carte de crédit. L’objectif est de construire une chaîne de traitement complète, depuis l’exploration des historiques de paiement jusqu’à la présentation de résultats utilisables pour l’analyse : nettoyage des données, création de variables, entraînement et comparaison de modèles, puis production de scores.

Le cas d’usage étudié est d’identifier les clients susceptibles de ne pas régler leur paiement le mois suivant afin d’aider à prioriser l’analyse et les actions de prévention. Le projet compare cinq modèles et choisit le seuil de décision en donnant un coût cinq fois plus élevé à un défaut manqué qu’à une fausse alerte. Cette pondération est une hypothèse pédagogique, pas une règle universelle.

Le résultat est un prototype d’aide à la décision comprenant un pipeline reproductible, des fichiers de résultats, un tableau de bord et une API. Il ne constitue ni un système bancaire prêt pour la production, ni une recommandation de crédit individuelle. Une utilisation réelle nécessiterait notamment une validation sur des données représentatives, une revue métier et juridique, ainsi qu’un audit approfondi des performances et des biais.

> **Limite importante :** la cible native du jeu de données est `default.payment.next.month`. Elle porte sur le défaut **le mois suivant**, et non sur un horizon de trois mois. Le jeu décrit des clients à Taïwan en 2005 : ses résultats ne sont pas directement transposables à une banque, une population ou une période différente.

Les prédictions et recommandations sont des aides à l’analyse, pas des décisions automatiques de crédit.

## Sommaire

- [Contexte du projet](#contexte-du-projet)
- [Données](#données)
- [Environnement et installation](#environnement-et-installation)
- [Exécution pas à pas](#exécution-pas-à-pas)
- [Fonctionnement du pipeline](#fonctionnement-du-pipeline)
- [Résultats et artefacts](#résultats-et-artefacts)
- [Notebooks](#notebooks)
- [Applications](#applications)
- [Structure du projet](#structure-du-projet)
- [Précautions et limites](#précautions-et-limites)

## Données

Le projet attend le fichier CSV ici :

```text
data/raw/UCI_Credit_Card.csv
```

Le jeu comprend 30 000 observations et la cible `default.payment.next.month`. Le fichier utilisé dans ce projet provient de la page Kaggle [Default of Credit Card Clients Dataset](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset). La description officielle des variables est publiée dans le [dépôt UCI](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). Si le fichier est absent, téléchargez-le depuis Kaggle et placez `UCI_Credit_Card.csv` dans `data/raw/`.

Le pipeline vérifie la présence du fichier et de la colonne cible. Il renomme ensuite celle-ci en `DEFAULT`.

### Informations décrivant chaque client

Chaque ligne du CSV correspond à un client. Le fichier contient les colonnes d'identification, de profil, d'historique de paiement, de facturation et la cible :

| Colonne | Signification | Valeurs / unités |
|---|---|---|
| `ID` | Identifiant de la ligne/client dans le jeu de données. | Identifiant, pas une mesure de risque ; retiré avant l'entraînement. |
| `LIMIT_BAL` | Montant de crédit accordé au client (crédit individuel et complémentaire familial selon la documentation UCI). | Montant en nouveaux dollars taïwanais (NT$). |
| `SEX` | Sexe tel qu'encodé dans le jeu de données. | `1` = homme, `2` = femme. Conservé pour l'audit, exclu du modèle. |
| `EDUCATION` | Niveau d'études. | `1` = études supérieures, `2` = université, `3` = lycée, `4` = autre. Dans le fichier, les codes `0`, `5` et `6` sont regroupés avec `4` (« autre »). |
| `MARRIAGE` | Situation matrimoniale. | `1` = marié(e), `2` = célibataire, `3` = autre. Le code `0` est regroupé avec `3`. Conservé pour l'audit, exclu du modèle. |
| `AGE` | Âge du client. | Années. |
| `default.payment.next.month` | Cible à prédire : défaut de paiement le mois suivant la période observée (octobre 2005 dans ce jeu). | `1` = défaut, `0` = pas de défaut. Le code la renomme `DEFAULT`. |

Pour une prédiction, l'API demande **21 valeurs** : `LIMIT_BAL`, `AGE`, `EDUCATION`, les six statuts `PAY_*`, les six montants `BILL_AMT*` et les six montants `PAY_AMT*`. Elle ne demande pas `ID`, `SEX`, `MARRIAGE` ni la cible réelle.

#### Historique de remboursement : `PAY_*`

Les six colonnes décrivent le statut de remboursement mois par mois, de septembre à avril 2005. `PAY_0` correspond à septembre ; le nom passe ensuite à `PAY_2` pour août, puis `PAY_3`, ..., `PAY_6` pour avril.

| Colonne | Mois observé |
|---|---|
| `PAY_0` | Septembre 2005 |
| `PAY_2` | Août 2005 |
| `PAY_3` | Juillet 2005 |
| `PAY_4` | Juin 2005 |
| `PAY_5` | Mai 2005 |
| `PAY_6` | Avril 2005 |

La documentation UCI définit `-1` comme un paiement effectué à temps et les valeurs positives `1` à `9` comme un retard de 1 à 9 mois ou plus. Les codes `-2` et `0` existent dans le CSV, mais leur signification n'est pas précisée dans cette description officielle. Le projet les conserve sans les interpréter comme un retard : les variables de retard dérivées ne comptent que les statuts strictement supérieurs à zéro.

#### Montants mensuels : factures et paiements

Les deux familles de colonnes suivent le même ordre de mois : l'indice `1` désigne septembre 2005, `2` août, puis jusqu'à `6` pour avril 2005. Tous ces montants sont en NT$.

| Colonnes | Signification |
|---|---|
| `BILL_AMT1` à `BILL_AMT6` | Montant de la facture / du relevé mensuel, de septembre à avril. |
| `PAY_AMT1` à `PAY_AMT6` | Montant payé le mois correspondant, de septembre à avril. |

`BILL_AMT*` décrit les montants facturés ; `PAY_AMT*` décrit les sommes payées. Ce ne sont pas des probabilités ni des pourcentages.

## Environnement et installation

Le projet utilise **Python 3.11**. Dans VS Code, ouvrez le dossier du projet (`projet_defaut_credit`), puis ouvrez un terminal avec **Terminal > Nouveau terminal**. Les commandes ci-dessous sont prévues pour PowerShell, depuis la racine du projet.

Vérifiez que le terminal se trouve à la racine du projet :

```powershell
Get-Location
```

Si nécessaire, remplacez le chemin ci-dessous par celui de votre dossier :

```powershell
Set-Location "C:\chemin\vers\projet_defaut_credit"
```

Le dossier `.venv311` est l’environnement virtuel du projet. Les commandes du guide l’utilisent directement : il n’est pas obligatoire de l’activer dans le terminal.

Les versions des bibliothèques sont définies dans [`requirements.txt`](requirements.txt).

## Exécution pas à pas

### 1. Vérifier Python 3.11

```powershell
py -3.11 --version
```

La commande doit afficher une version `Python 3.11.x`. Si le lanceur `py` ne trouve pas Python 3.11, installez Python 3.11 avant de continuer.

### 2. Créer l’environnement du projet

Créez `.venv311` uniquement s’il n’existe pas déjà :

```powershell
if (-not (Test-Path ".\.venv311\Scripts\python.exe")) {
    py -3.11 -m venv .venv311
}
```

Confirmez la version de Python de cet environnement :

```powershell
& ".\.venv311\Scripts\python.exe" --version
```

### 3. Sélectionner l’interpréteur dans VS Code

Le workspace est configuré pour `.venv311`. Si VS Code utilise encore un autre interpréteur :

1. Ouvrez la palette de commandes avec `Ctrl+Shift+P`.
2. Lancez **Python: Select Interpreter**.
3. Sélectionnez `.venv311\Scripts\python.exe` (Python 3.11).
4. Pour un notebook, choisissez aussi le kernel `.venv311 (Python 3.11)` dans le sélecteur de kernel.

### 4. Installer les dépendances

Cette étape est nécessaire la première fois, ou après la modification de `requirements.txt` :

```powershell
& ".\.venv311\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv311\Scripts\python.exe" -m pip install -r requirements.txt
```

L’installation peut prendre quelques minutes. En cas d’erreur de paquet, vérifiez d’abord que la commande utilise bien `.venv311\Scripts\python.exe`.

### 5. Vérifier les données

Vérifiez que le CSV est à l’emplacement attendu :

```powershell
Test-Path ".\data\raw\UCI_Credit_Card.csv"
```

Le résultat doit être `True`. Si le fichier est absent, téléchargez `UCI_Credit_Card.csv` depuis la [page Kaggle du jeu de données](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset) et placez-le dans `data\raw`.

### 6. Exécuter l’entraînement et l’évaluation

Depuis la racine du projet, lancez le programme principal :

```powershell
& ".\.venv311\Scripts\python.exe" main.py
```

Le programme prépare les données, compare cinq modèles par validation croisée, choisit le modèle et le seuil, évalue les résultats sur le jeu de test, puis enregistre les fichiers produits. L’exécution peut être longue. Laissez le terminal ouvert jusqu’au message de fin. Un avertissement indiquant que SHAP a échoué signifie que cette analyse a été ignorée ; les autres étapes peuvent tout de même se terminer.

À la fin, vérifiez les artefacts :

```powershell
Get-ChildItem ".\models"
Get-ChildItem ".\outputs"
```

Le modèle entraîné doit notamment apparaître dans `models\best_model.pkl`. Les tableaux CSV sont enregistrés dans `outputs\`.

### 7. Ouvrir le tableau de bord (facultatif)

Le dashboard a besoin du modèle entraîné à l’étape précédente. Ouvrez un **nouveau terminal** à la racine du projet et exécutez :

```powershell
& ".\.venv311\Scripts\python.exe" -m streamlit run app/dashboard.py
```

Ouvrez dans le navigateur l’adresse locale affichée par Streamlit. Le tableau de bord permet de saisir un client, consulter les scores exportés, comparer les modèles et afficher les importances de variables. Pour arrêter le serveur, revenez au terminal et appuyez sur `Ctrl+C`.

### 8. Démarrer l’API (facultatif)

L’API utilise le même modèle entraîné. Dans un autre terminal, lancez :

```powershell
& ".\.venv311\Scripts\python.exe" app/api.py
```

Dans un navigateur, vérifiez son état à l’adresse `http://127.0.0.1:5000/health`. Pour tester une prédiction, envoyez un `POST` à `http://127.0.0.1:5000/predict` avec les 21 champs JSON décrits dans la section [API Flask](#api-flask). Arrêtez l’API avec `Ctrl+C`.

### 9. Parcourir les notebooks (facultatif)

Dans VS Code, ouvrez `notebooks/01_exploration.ipynb`, puis exécutez les cellules dans l’ordre avec **Exécuter tout** ou le bouton d’exécution de chaque cellule. Sélectionnez le kernel `.venv311 (Python 3.11)` si VS Code le demande. Vous pouvez ensuite parcourir `02_preprocessing.ipynb` et `03_modeling.ipynb`.

### 10. Consulter MLflow (facultatif)

Après l’entraînement, ouvrez un nouveau terminal et lancez l’interface MLflow :

```powershell
& ".\.venv311\Scripts\python.exe" -m mlflow ui --backend-store-uri ".\mlruns" --port 5001
```

Consultez `http://127.0.0.1:5001` dans le navigateur. Le port `5001` évite le conflit avec l’API qui utilise le port `5000`. Arrêtez le serveur MLflow avec `Ctrl+C`.

**Ordre recommandé :** installation → vérification des données → `main.py` → dashboard ou API. Il n’est pas nécessaire de relancer `main.py` pour chaque démarrage du dashboard ou de l’API, sauf si vous souhaitez réentraîner le modèle.

## Fonctionnement du pipeline

### Préparation des données

Le module [`src/data_processing.py`](src/data_processing.py) :

- nettoie les codes non documentés d’`EDUCATION` et de `MARRIAGE` ;
- crée cinq variables dérivées :
  - `RETARD_RECENT` : retard récent à partir de `PAY_0` ;
  - `NB_MOIS_RETARD` : nombre de mois avec retard positif ;
  - `TAUX_UTILISATION` : rapport entre la facture récente et la limite de crédit ;
  - `RATIO_PAIEMENT` : rapport entre les paiements et les factures récentes ;
  - `TENDANCE_FACTURE` : évolution des factures rapportée à la limite de crédit ;
- effectue un split stratifié **70 % entraînement / 30 % test** avec une graine fixe ;
- prépare l’imputation, la standardisation des variables numériques et l’encodage one-hot d’`EDUCATION`.

`ID`, `SEX` et `MARRIAGE` ne sont pas utilisés comme variables du modèle. `SEX` et `MARRIAGE` sont conservés séparément dans la préparation des données pour permettre un audit.

Les cinq variables dérivées sont calculées ainsi :

| Variable | Calcul | Lecture |
|---|---|---|
| `RETARD_RECENT` | `max(PAY_0, 0)` | Statut de retard positif le plus récent (septembre). |
| `NB_MOIS_RETARD` | Nombre de statuts `PAY_0`, `PAY_2` à `PAY_6` strictement supérieurs à `0`. | Nombre de mois observés avec un retard codé positif, sur six mois. |
| `TAUX_UTILISATION` | `BILL_AMT1 / LIMIT_BAL`, borné entre `0` et `1` ; `0` si la limite vaut zéro. | Part de la limite de crédit représentée par la facture de septembre, plafonnée à 100 %. |
| `RATIO_PAIEMENT` | Somme de `PAY_AMT1` à `PAY_AMT5` divisée par la somme de `BILL_AMT2` à `BILL_AMT6`, bornée entre `0` et `1`. | Rapport synthétique des paiements de septembre à mai aux factures d'août à avril ; fixé à `1` si le dénominateur est nul ou négatif. |
| `TENDANCE_FACTURE` | `(BILL_AMT1 - BILL_AMT6) / LIMIT_BAL` ; `0` si la limite vaut zéro. | Variation de la facture entre avril et septembre rapportée à la limite ; une valeur positive indique une hausse. |

### Modélisation et évaluation

Le module [`src/modeling.py`](src/modeling.py) compare :

- régression logistique ;
- forêt aléatoire ;
- Gradient Boosting ;
- SVM ;
- XGBoost.

La comparaison utilise une validation croisée stratifiée à cinq plis sur l’entraînement. Le seuil de décision est choisi sur les prédictions out-of-fold en minimisant un coût où un défaut manqué pèse cinq fois une fausse alerte (`5 × FN + 1 × FP`). Le jeu de test est réservé à l’évaluation finale.

Les indicateurs calculés incluent notamment l’accuracy, la précision, le rappel, le F1-score, l’AUC ROC, la PR-AUC et la matrice de confusion. Les seuils de référence configurés dans le code sont AUC ≥ 0,76, rappel ≥ 0,60 et précision ≥ 0,45 ; ils ne sont pas garantis d’être atteints.

### Score et segmentation

Pour chaque client, le pipeline produit plusieurs informations distinctes :

- `PROBA_DEFAUT` : probabilité estimée par le modèle que la cible soit `1` (défaut le mois suivant) ;
- `SCORE_EXPLICABLE` : score heuristique borné entre `0` et `1`, calculé à partir des retards, de l'utilisation du crédit et du ratio de paiement :

  ```text
  0,35 × (RETARD_RECENT / 8)
  + 0,25 × (NB_MOIS_RETARD / 6)
  + 0,20 × TAUX_UTILISATION
  + 0,20 × (1 - RATIO_PAIEMENT)
  ```

- `SEGMENT` : catégorie basée sur `PROBA_DEFAUT` : Faible si `< 0,40`, Modéré si `0,40 ≤ p < 0,60`, Élevé si `0,60 ≤ p ≤ 0,80`, Très élevé si `> 0,80` ;
- `ACTION_RECOMMANDEE` : action indicative associée au segment ;
- `prediction` (dans la réponse API) : classe `0` ou `1`, obtenue en comparant `PROBA_DEFAUT` au seuil choisi sur le train. Ce seuil est distinct des bornes des segments ;
- `DEFAULT_REEL` : valeur observée de la cible, exportée uniquement pour les clients du jeu de test afin de comparer les prédictions aux résultats connus. Elle n'est pas disponible pour une nouvelle demande API.

Les poids du score explicable sont des hypothèses pédagogiques, pas une probabilité statistiquement calibrée ; ils doivent être validés avant tout usage opérationnel.

## Résultats et artefacts

Après une exécution réussie de `python main.py` :

| Emplacement | Contenu |
|---|---|
| `models/best_model.pkl` | Modèle sélectionné et entraîné |
| `models/best_model_name.pkl` | Nom du modèle sélectionné |
| `models/best_threshold.pkl` | Seuil de décision choisi sur le train |
| `outputs/comparison_table.csv` | Comparaison des modèles sur le test |
| `outputs/permutation_importance.csv` | Importance des variables par permutation |
| `outputs/shap_importance.csv` | Importance SHAP, si le calcul aboutit |
| `outputs/scores_clients_test.csv` | Scores et segments des observations du test |
| `mlruns/` | Expériences et métriques enregistrées par MLflow |

Les fichiers de `models/`, `outputs/` et `mlruns/` sont générés par le pipeline ; ils ne sont pas nécessaires pour explorer les données, mais l’API et certaines vues du tableau de bord ont besoin des artefacts correspondants.

## Notebooks

Les notebooks sont dans `notebooks/` et peuvent être ouverts avec Jupyter ou VS Code :

1. [`01_exploration.ipynb`](notebooks/01_exploration.ipynb) — exploration, valeurs manquantes, distributions et relations avec la cible ;
2. [`02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb) — nettoyage, création de variables, split et vérifications anti-fuite ;
3. [`03_modeling.ipynb`](notebooks/03_modeling.ipynb) — validation croisée, sélection du seuil, entraînement et comparaison sur le test.

Les sorties actuellement enregistrées dans le notebook de modélisation montrent une AUC de 0,7803 et un rappel de 0,7896 pour Gradient Boosting ; la précision est de 0,3542, inférieure à la cible configurée de 0,45. Ces chiffres correspondent à cette exécution du notebook et peuvent varier si les données ou le code changent.

## Applications

### Tableau de bord Streamlit

Le tableau de bord propose une prédiction individuelle, l’affichage des scores exportés, la comparaison des modèles et les importances de variables. Lancez-le après avoir entraîné le modèle :

```powershell
python -m streamlit run app/dashboard.py
```

Ouvrez l’adresse locale indiquée par Streamlit. Le tableau de bord lit les artefacts dans `models/` et les résultats dans `outputs/`.

### API Flask

Lancez l’API après avoir entraîné le modèle :

```powershell
python app/api.py
```

Elle écoute par défaut sur le port `5000`.

- `GET /health` indique si l’API a chargé le modèle et fournit le seuil utilisé.
- `POST /predict` reçoit un objet JSON avec les 21 variables brutes attendues : `LIMIT_BAL`, `AGE`, `EDUCATION`, `PAY_0`, `PAY_2` à `PAY_6`, `BILL_AMT1` à `BILL_AMT6` et `PAY_AMT1` à `PAY_AMT6`.

Exemple PowerShell :

```powershell
$client = @{
    LIMIT_BAL = 200000
    AGE = 35
    EDUCATION = 2
    PAY_0 = 0; PAY_2 = 0; PAY_3 = 0; PAY_4 = 0; PAY_5 = 0; PAY_6 = 0
    BILL_AMT1 = 50000; BILL_AMT2 = 48000; BILL_AMT3 = 46000
    BILL_AMT4 = 44000; BILL_AMT5 = 42000; BILL_AMT6 = 40000
    PAY_AMT1 = 5000; PAY_AMT2 = 5000; PAY_AMT3 = 5000
    PAY_AMT4 = 5000; PAY_AMT5 = 5000; PAY_AMT6 = 5000
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:5000/predict" `
    -Method Post `
    -ContentType "application/json" `
    -Body $client
```

La réponse contient la probabilité de défaut, le score explicable, le segment, l’action indicative, la prédiction binaire, le seuil et le nom du modèle. L’API est destinée au développement local ; ne l’exposez pas à un réseau ou à Internet sans sécurisation adaptée.

## Structure du projet

```text
projet_defaut_credit/
├── app/
│   ├── api.py
│   └── dashboard.py
├── data/
│   ├── raw/
│   │   └── UCI_Credit_Card.csv
│   └── processed/
├── mlruns/                 # expériences MLflow
├── models/                 # modèles entraînés (.pkl)
├── notebooks/
│   ├── 01_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_modeling.ipynb
├── outputs/                # résultats CSV
├── src/
│   ├── data_processing.py
│   ├── modeling.py
│   ├── evaluation.py
│   └── visualization.py
├── .vscode/
│   └── settings.json       # interpréteur Python du workspace
├── main.py                 # pipeline complet
└── requirements.txt
```

## Précautions et limites

- La cible porte sur **le mois suivant** ; les résultats ne valident pas une prévision à trois mois.
- Les performances sont mesurées sur ce jeu historique et ne garantissent pas la performance sur des données nouvelles.
- Les seuils et coûts sont des paramètres de travail, à revoir avec les parties métier.
- Le score explicable et les actions recommandées ne remplacent ni une validation métier, ni un examen des biais, ni une décision humaine.
- Les artefacts `.pkl` doivent provenir d’un entraînement de confiance et être utilisés avec des versions compatibles des bibliothèques Python.
