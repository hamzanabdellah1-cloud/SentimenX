"""
train.py
=========
Entraîne et compare 4 modèles ML sur le dataset IMDB Kaggle.

Prérequis : avoir lancé  python data/load_dataset.py  au préalable,
qui produit  data/reviews_dataset.csv  avec les colonnes :
    review (str) | label (0/1) | split ("train"/"test")

Modèles comparés
----------------
1. Naive Bayes Multinomial   — baseline probabiliste rapide
2. Logistic Regression       — modèle linéaire, souvent le meilleur sur TF-IDF
3. Linear SVM                — marge maximale, très efficace sur texte creux
4. Random Forest             — inclus pour montrer pourquoi il perd sur du texte

Pour chaque modèle : Accuracy, Precision, Recall, F1, CV F1 (5-fold).
Le meilleur modèle (par CV F1) est sauvegardé dans models/.

Usage
-----
    python src/train.py
    python src/train.py --sample 5000   # sous-échantillon rapide
"""

import argparse
import json
import os
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

# ── Chemins ──────────────────────────────────────────────────────────────────
_HERE       = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(_HERE, "..", "data", "reviews_dataset.csv")
MODELS_DIR  = os.path.join(_HERE, "..", "models")
REPORTS_DIR = os.path.join(MODELS_DIR, "reports")
os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

sys.path.insert(0, _HERE)
from preprocessing import preprocess_corpus


# ─────────────────────────────────────────────────────────────────────────────
# 1. CHARGEMENT DU DATASET
# ─────────────────────────────────────────────────────────────────────────────
def load_data(sample=None):
    """
    Lit reviews_dataset.csv produit par load_dataset.py.
    Utilise la colonne 'split' pour séparer train et test exactement
    comme défini lors de la génération (split 80/20 stratifié).

    Paramètre sample : si défini, limite à N avis par classe
    (utile pour tester le pipeline rapidement sans attendre).
    """
    if not os.path.exists(DATA_PATH):
        print("\nERREUR : data/reviews_dataset.csv introuvable.")
        print("Lance d'abord :  python data/load_dataset.py\n")
        sys.exit(1)

    print(f"Chargement de {DATA_PATH} ...")
    df = pd.read_csv(DATA_PATH)

    # Vérification des colonnes attendues
    required = {"review", "label", "split"}
    if not required.issubset(df.columns):
        missing = required - set(df.columns)
        print(f"ERREUR : colonnes manquantes : {missing}")
        print("Relance  python data/load_dataset.py  pour régénérer le CSV.")
        sys.exit(1)

    print(f"  {len(df):,} avis chargés  |  "
          f"positifs={df['label'].sum():,}  |  négatifs={(df['label']==0).sum():,}")

    # Sous-échantillonnage optionnel (--sample)
    if sample:
        import random
        random.seed(42)
        train_df = df[df["split"] == "train"]
        test_df  = df[df["split"] == "test"]

        def subsample(sub_df, n):
            pos = sub_df[sub_df["label"] == 1].sample(min(n, len(sub_df[sub_df["label"]==1])), random_state=42)
            neg = sub_df[sub_df["label"] == 0].sample(min(n, len(sub_df[sub_df["label"]==0])), random_state=42)
            return pd.concat([pos, neg]).sample(frac=1, random_state=42)

        train_df = subsample(train_df, sample)
        test_df  = subsample(test_df,  max(sample // 4, 500))
        df = pd.concat([train_df, test_df])
        print(f"  Sous-échantillon : train={len(train_df):,}  test={len(test_df):,}")

    # Séparation train / test sur la colonne 'split'
    train_df = df[df["split"] == "train"].copy()
    test_df  = df[df["split"] == "test"].copy()

    print(f"  Train : {len(train_df):,}  |  Test : {len(test_df):,}")

    return (
        train_df["review"].tolist(),
        test_df["review"].tolist(),
        train_df["label"].tolist(),
        test_df["label"].tolist(),
        test_df["review"].tolist(),   # pour l'analyse d'erreurs (texte brut)
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2. FEATURES TF-IDF
# ─────────────────────────────────────────────────────────────────────────────
def build_features(train_texts, test_texts):
    """
    Construit la matrice TF-IDF.

    Paramètres clés :
    - max_features=30000 : vocabulaire limité aux 30 000 termes les plus fréquents
    - ngram_range=(1,2)  : unigrammes + bigrammes ("not good", "highly recommend")
    - min_df=3           : ignore les termes présents dans < 3 documents
    - sublinear_tf=True  : TF = 1 + log(count)  → amortit les répétitions

    Règle critique : fit UNIQUEMENT sur le train set pour éviter le data leakage.
    """
    print("\nConstruction des features TF-IDF...")
    vectorizer = TfidfVectorizer(
        max_features=30_000,
        ngram_range=(1, 2),
        min_df=3,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(train_texts)  # apprend le vocabulaire
    X_test  = vectorizer.transform(test_texts)       # applique sans réapprendre
    sparsity = 1 - X_train.nnz / (X_train.shape[0] * X_train.shape[1])
    print(f"  Train : {X_train.shape}  |  Test : {X_test.shape}")
    print(f"  Sparsité : {sparsity:.2%}  (matrice creuse — format CSR)")
    return X_train, X_test, vectorizer


# ─────────────────────────────────────────────────────────────────────────────
# 3. ENTRAÎNEMENT ET ÉVALUATION D'UN MODÈLE
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    """
    Entraîne le modèle, calcule toutes les métriques, retourne un dict.

    Cross-validation (cv=5) : estime la performance sur 5 partitions
    différentes du train set → estimateur plus robuste qu'un seul split.
    n_jobs=-1 : tous les cœurs CPU utilisés en parallèle.
    """
    print(f"\n  [{name}]")
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    cv_scores = cross_val_score(model, X_train, y_train,
                                cv=5, scoring="f1", n_jobs=-1)
    cv_f1 = cv_scores.mean()

    print(f"    Temps entraînement : {train_time:.1f}s")
    print(f"    Accuracy           : {acc:.4f}")
    print(f"    Precision          : {prec:.4f}")
    print(f"    Recall             : {rec:.4f}")
    print(f"    F1-score           : {f1:.4f}")
    print(f"    CV F1 (5-fold)     : {cv_f1:.4f}  (±{cv_scores.std():.4f})")

    return {
        "name": name, "model": model,
        "accuracy": acc, "precision": prec,
        "recall": rec, "f1": f1,
        "cv_f1": cv_f1, "cv_std": cv_scores.std(),
        "train_time": train_time, "y_pred": y_pred,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────
def plot_confusion_matrix(y_test, y_pred, name, out_path):
    cm  = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Négatif", "Positif"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(f"Matrice de confusion — {name}", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_comparison(results, out_path):
    df = pd.DataFrame([{
        "Modèle": r["name"],
        "Accuracy": r["accuracy"],
        "F1-score": r["f1"],
        "CV F1 (5-fold)": r["cv_f1"],
    } for r in results])

    df_m = df.melt(id_vars="Modèle", var_name="Métrique", value_name="Score")
    plt.figure(figsize=(9, 5))
    sns.barplot(data=df_m, x="Modèle", y="Score", hue="Métrique")
    plt.ylim(0.75, 1.0)
    plt.title("Comparaison des modèles — IMDB Kaggle (50k avis)")
    plt.xticks(rotation=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"  Graphique sauvegardé -> {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. ANALYSE D'ERREURS
# ─────────────────────────────────────────────────────────────────────────────
def analyze_errors(raw_texts, y_test, y_pred, out_path, n=20):
    """
    Exporte les N premiers avis mal classés dans un JSON.
    Utile pour comprendre qualitativement les limites du modèle
    (négation, sarcasme, avis mixtes).
    """
    errors = [
        {
            "review_extrait": text[:250],
            "vrai_label": "positif" if int(t) == 1 else "négatif",
            "prediction":  "positif" if int(p) == 1 else "négatif",
        }
        for text, t, p in zip(raw_texts, y_test, y_pred)
        if t != p
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(errors[:n], f, indent=2, ensure_ascii=False)
    print(f"  Analyse d'erreurs : {len(errors)} mal classés "
          f"({min(n, len(errors))} exportés) -> {out_path}")
    return errors


# ─────────────────────────────────────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="SentimentX — Pipeline d'entraînement")
    parser.add_argument(
        "--sample", type=int, default=None,
        help="Limite à N avis par classe pour tester rapidement (ex: --sample 3000)"
    )
    args = parser.parse_args()

    print("\n" + "=" * 55)
    print("  SentimentX — Pipeline d'entraînement")
    print("=" * 55)

    # ── 1. Données ────────────────────────────────────────────────────────────
    train_raw, test_raw, y_train, y_test, test_orig = load_data(sample=args.sample)

    # ── 2. Preprocessing ──────────────────────────────────────────────────────
    print("\nPrétraitement du texte (négation, lemmatisation)...")
    print("  [IMDB 50k : ~3-5 min — utilise --sample 3000 pour tester vite]")
    X_train_clean = preprocess_corpus(train_raw)
    X_test_clean  = preprocess_corpus(test_raw)

    # ── 3. TF-IDF ─────────────────────────────────────────────────────────────
    X_train, X_test, vectorizer = build_features(X_train_clean, X_test_clean)

    # ── 4. Modèles ────────────────────────────────────────────────────────────
    models = {
        "Naive Bayes": MultinomialNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs"
        ),
        "Linear SVM": LinearSVC(C=1.0, max_iter=5000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=40,
            random_state=42, n_jobs=-1
        ),
    }

    print("\nEntraînement et évaluation des modèles...")
    results = []
    for name, model in models.items():
        result = evaluate_model(name, model, X_train, y_train, X_test, y_test)
        results.append(result)
        plot_confusion_matrix(
            y_test, result["y_pred"], name,
            os.path.join(REPORTS_DIR,
                         f"confusion_{name.lower().replace(' ', '_')}.png")
        )

    # ── 5. Tableau récapitulatif ───────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  RÉSULTATS FINAUX")
    print("=" * 55)
    summary = pd.DataFrame([{
        "Modèle":       r["name"],
        "Accuracy":     f"{r['accuracy']:.4f}",
        "Precision":    f"{r['precision']:.4f}",
        "Recall":       f"{r['recall']:.4f}",
        "F1":           f"{r['f1']:.4f}",
        "CV F1":        f"{r['cv_f1']:.4f}",
        "±":            f"{r['cv_std']:.4f}",
        "Temps(s)":     f"{r['train_time']:.1f}",
    } for r in sorted(results, key=lambda x: -x["cv_f1"])])
    print(summary.to_string(index=False))

    summary.to_csv(os.path.join(REPORTS_DIR, "model_comparison.csv"), index=False)
    plot_comparison(results, os.path.join(REPORTS_DIR, "model_comparison.png"))

    # ── 6. Sélection et sauvegarde du meilleur ────────────────────────────────
    best = max(results, key=lambda r: r["cv_f1"])
    print(f"\n  Meilleur modèle : {best['name']}  (CV F1 = {best['cv_f1']:.4f})")

    analyze_errors(
        test_orig, y_test, best["y_pred"],
        os.path.join(REPORTS_DIR, "erreurs_analyse.json")
    )

    joblib.dump(best["model"], os.path.join(MODELS_DIR, "best_model.joblib"))
    joblib.dump(vectorizer,    os.path.join(MODELS_DIR, "vectorizer.joblib"))

    metadata = {
        "best_model":    best["name"],
        "dataset":       "IMDB Kaggle 50k (lakshmi25npathi)",
        "train_size":    len(y_train),
        "test_size":     len(y_test),
        "accuracy":      round(best["accuracy"], 4),
        "precision":     round(best["precision"], 4),
        "recall":        round(best["recall"], 4),
        "f1":            round(best["f1"], 4),
        "cv_f1":         round(best["cv_f1"], 4),
        "cv_std":        round(best["cv_std"], 4),
    }
    with open(os.path.join(MODELS_DIR, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\n  Modèle sauvegardé -> models/best_model.joblib")
    print(f"  Vectorizer sauvegardé -> models/vectorizer.joblib")
    print(f"  Métadonnées -> models/model_metadata.json")
    print("\n  Étape suivante :  python api/app.py\n")


if __name__ == "__main__":
    main()
