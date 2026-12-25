"""Smoke test étape 3 : CV rapide sur 5 modèles (peut prendre 5-15 min)."""
import logging
from src.data_processing import prepare_data
from src.modeling import get_models, run_cv, select_best_model, fit_final_model
from src.evaluation import evaluate_on_test, print_test_report, build_comparison_table

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

data = prepare_data("data/raw/UCI_Credit_Card.csv")
X_train, y_train = data["X_train"], data["y_train"]
X_test, y_test = data["X_test"], data["y_test"]

results = []
for name, est in get_models().items():
    print(f"\n>>> CV pour {name} ...")
    res = run_cv(name, est, X_train, y_train)
    results.append(res)

best = select_best_model(results)
print(f"\n>>> Meilleur modèle (coût OOF minimal) : {best.name}")
print(f"    Seuil OOF : {best.best_threshold:.3f} | Coût total OOF : {best.total_cost:.0f}")

# Entraînement final sur tout le train
pipe = fit_final_model(best.name, get_models()[best.name], X_train, y_train)

# Évaluation UNIQUE sur le test
proba_test = pipe.predict_proba(X_test)[:, 1]
test_metrics = evaluate_on_test(y_test, proba_test, best.best_threshold)
print_test_report(best.name, test_metrics)

# Tableau comparatif (évalue aussi les autres modèles sur le test, pour le rapport)
all_test = {}
for res in results:
    p = fit_final_model(res.name, get_models()[res.name], X_train, y_train)
    pr = p.predict_proba(X_test)[:, 1]
    all_test[res.name] = evaluate_on_test(y_test, pr, res.best_threshold)

print("\n=== Tableau comparatif final ===")
print(build_comparison_table(all_test).to_string(index=False))