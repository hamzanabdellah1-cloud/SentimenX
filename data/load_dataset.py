import csv
import os
import sys

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
DATA_DIR       = os.path.dirname(os.path.abspath(__file__))
KAGGLE_CSV     = os.path.join(DATA_DIR, "IMDB Dataset.csv")
OUT_FULL       = os.path.join(DATA_DIR, "reviews_dataset.csv")
OUT_TRAIN      = os.path.join(DATA_DIR, "reviews_train.csv")
OUT_TEST       = os.path.join(DATA_DIR, "reviews_test.csv")


# ---------------------------------------------------------------------------
# 1. Verification du fichier Kaggle
# ---------------------------------------------------------------------------
def check_kaggle_file():
    """
    Verifie que le fichier Kaggle est bien present dans data/.
    Affiche un message d'erreur clair si ce n'est pas le cas.
    """
    if os.path.isfile(KAGGLE_CSV):
        size_mb = os.path.getsize(KAGGLE_CSV) / (1024 * 1024)
        print(f"  Fichier trouve : {KAGGLE_CSV}  ({size_mb:.1f} MB)")
        return True

    print("\n" + "=" * 60)
    print("ERREUR : fichier 'IMDB Dataset.csv' introuvable dans data/")
    print("=" * 60)
    print("\nEtapes a suivre :")
    print("  1. Va sur https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")
    print("  2. Clique sur 'Download'")
    print("  3. Decompresse le ZIP obtenu")
    print("  4. Place 'IMDB Dataset.csv' dans le dossier data/ du projet")
    print("  5. Relance :  python data/load_dataset.py")
    print("=" * 60 + "\n")
    sys.exit(1)


# ---------------------------------------------------------------------------
# 2. Chargement et validation du CSV Kaggle
# ---------------------------------------------------------------------------
def load_kaggle_csv():
    """
    Lit 'IMDB Dataset.csv' et retourne une liste de tuples (review, label).

    Structure du CSV Kaggle :
        review     : texte brut de l'avis (peut contenir du HTML comme <br />)
        sentiment  : "positive" ou "negative"

    Validations appliquees :
        - Ignore les lignes avec sentiment inconnu
        - Ignore les reviews vides
        - Verifie que les colonnes attendues sont presentes
    """
    print("\nChargement du CSV Kaggle...")
    rows = []
    skipped = 0

    with open(KAGGLE_CSV, encoding="utf-8") as f:
        reader = csv.DictReader(f)

        # Verification des colonnes
        fieldnames = reader.fieldnames or []
        if "review" not in fieldnames or "sentiment" not in fieldnames:
            print("ERREUR : colonnes attendues 'review' et 'sentiment'.")
            print(f"  Colonnes trouvees : {fieldnames}")
            print("  Verifie que tu as telecharge le bon fichier depuis Kaggle.")
            sys.exit(1)

        for id, row in enumerate(reader):
            review    = row.get("review", "").strip()
            sentiment = row.get("sentiment", "").strip().lower()

            # Validation de chaque ligne
            if not review:
                skipped += 1
                continue
            if sentiment not in ("positive", "negative"):
                skipped += 1
                continue

            labedl = 1 if sentdimednt == "positive" else 0
            rows.append((review, label))

    print(f"  {len(rows)} avis charges  |  {skipped} lignes ignorees (vides ou invalides)")
    return rows


# ---------------------------------------------------------------------------
# 3. Split stratifie 80 / 20
# ---------------------------------------------------------------------------
def split_dataset(rows):
    """
    Divise les donnees en train (80%) et test (20%) de facon stratifiee.

    Stratifie = le ratio positif/negatif est identique dans train ET test.
    Sans stratification, un tirage aleatoire malchanceux pourrait donner
    70% de positifs dans train et 30% dans test, ce qui fausserait
    les metriques d'evaluation.

    On utilise un split manuel (sans sklearn) pour garder le code lisible
    et sans dependance supplementaire a ce stade.

    random_state=42 : graine fixe -> resultat identique a chaque execution
    (reproductibilite des experiences).
    """
    import random
    random.seed(42)

    # Separer positifs et negatifs
    positives = [r for r in rows if r[1] == 1]
    negatives = [r for r in rows if r[1] == 0]

    random.shuffle(positives)
    random.shuffle(negatives)

    # Calculer les tailles
    n_pos_train = int(len(positives) * 0.80)
    n_neg_train = int(len(negatives) * 0.80)

    # Construire train et test
    train_pos = positives[:n_pos_train]
    test_pos  = positives[n_pos_train:]
    train_neg = negatives[:n_neg_train]
    test_neg  = negatives[n_neg_train:]

    train_rows = [(r, l, "train") for r, l in train_pos + train_neg]
    test_rows  = [(r, l, "test")  for r, l in test_pos  + test_neg]

    # Melanger pour ne pas avoir tous les positifs avant les negatifs
    random.shuffle(train_rows)
    random.shuffle(test_rows)

    return train_rows, test_rows


# ---------------------------------------------------------------------------
# 4. Ecriture des CSV de sortie
# ---------------------------------------------------------------------------
def write_csv(rows, path):
    """
    Ecrit une liste de tuples (review, label, split) dans un fichier CSV.

    csv.writer gere automatiquement l'echappement :
    - Les virgules dans le texte ne cassent pas le parsing
    - Les guillemets sont correctement doubles
    - Le newline="" sur Windows evite les lignes vides doubles
    """
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["review", "label", "split"])   # en-tete
        writer.writerows(rows)
    size_kb = os.path.getsize(path) / 1024
    print(f"  Sauvegarde -> {os.path.basename(path)}  ({len(rows)} lignes, {size_kb:.0f} KB)")


# ---------------------------------------------------------------------------
# 5. Statistiques du dataset
# ---------------------------------------------------------------------------
def print_stats(train_rows, test_rows):
    """Affiche un resume clair du dataset genere."""
    all_rows = train_rows + test_rows
    total = len(all_rows)

    train_pos = sum(1 for _, l, _ in train_rows if l == 1)
    train_neg = sum(1 for _, l, _ in train_rows if l == 0)
    test_pos  = sum(1 for _, l, _ in test_rows  if l == 1)
    test_neg  = sum(1 for _, l, _ in test_rows  if l == 0)

    print("\n" + "=" * 55)
    print("  RESUME DU DATASET")
    print("=" * 55)
    print(f"  Total          : {total:,} avis")
    print(f"  Train          : {len(train_rows):,}  "
          f"(positifs={train_pos:,} | negatifs={train_neg:,})")
    print(f"  Test           : {len(test_rows):,}  "
          f"(positifs={test_pos:,} | negatifs={test_neg:,})")
    print(f"  Ratio pos/neg  : {train_pos/max(train_neg,1):.2f} (ideal = 1.00)")
    print("=" * 55)


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------
def main():
    print("\n" + "=" * 55)
    print("  SentimentX - Chargement du dataset Kaggle IMDB")
    print("=" * 55)

    # Etape 1 : verifier la presence du fichier
    check_kaggle_file()

    # Etape 2 : charger et valider
    rows = load_kaggle_csv()

    # Etape 3 : split 80/20 stratifie
    print("\nDivision train/test (80/20 stratifie)...")
    train_rows, test_rows = split_dataset(rows)

    # Etape 4 : afficher les stats
    print_stats(train_rows, test_rows)

    # Etape 5 : ecrire les fichiers CSV
    print("\nEcriture des fichiers CSV...")
    all_rows = train_rows + test_rows
    write_csv(all_rows,  OUT_FULL)
    write_csv(train_rows, OUT_TRAIN)
    write_csv(test_rows,  OUT_TEST)

    print("\n  Termine.")
    print("  Etape suivante :  python src/train.py\n")


if __name__ == "__main__":
    main()