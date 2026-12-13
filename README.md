# SentimentX — Classificateur de Sentiment NLP

Pipeline NLP complet qui classe des avis de films comme **positifs** ou
**négatifs**, en comparant 4 modèles ML classiques sur des features TF-IDF,
avec un preprocessing avancé (gestion de la négation, lemmatisation, HTML).

---

## Dataset

**IMDB Dataset of 50K Movie Reviews** — Kaggle  
URL : https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews  
Taille : ~66 MB (un seul fichier CSV)  
Structure : `review` (texte) | `sentiment` ("positive" / "negative")

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Utilisation — 4 étapes

### Étape 1 : Télécharger le dataset Kaggle

1. Va sur https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
2. Clique sur **Download**
3. Décompresse le ZIP
4. Place **`IMDB Dataset.csv`** dans le dossier `data/` du projet :

```
sentiment-nlp-project/
  data/
    IMDB Dataset.csv    ← ici
    load_dataset.py
```

### Étape 2 : Charger le dataset

```bash
python data/load_dataset.py
```

Produit :

- `data/reviews_dataset.csv` — 50 000 avis (colonnes : review | label | split)
- `data/reviews_train.csv` — 40 000 avis d'entraînement
- `data/reviews_test.csv` — 10 000 avis de test

> Pour tester rapidement le pipeline sans attendre, ajoute `--sample 3000` à l'étape suivante.

### Étape 3 : Entraîner les modèles

```bash
python src/train.py

# Version rapide (3000 avis par classe au lieu de 40 000) :
python src/train.py --sample 3000
```

Produit :

- `models/best_model.joblib` — meilleur modèle sérialisé
- `models/vectorizer.joblib` — vectorizer TF-IDF
- `models/model_metadata.json` — métriques du meilleur modèle
- `models/reports/*.png` — matrices de confusion + comparaison

### Étape 4 : Lancer l'API + démo web

```bash
python api/app.py
```

Ouvre **http://127.0.0.1:5000** dans ton navigateur.

---

## Tests

```bash
pytest tests/ -v
```

---

## API

| Méthode | Endpoint             | Description                         |
| ------- | -------------------- | ----------------------------------- |
| GET     | `/api/health`        | Vérification + nom du modèle chargé |
| POST    | `/api/predict`       | Prédiction pour un seul avis        |
| POST    | `/api/predict/batch` | Prédiction pour jusqu'à 100 avis    |

**Exemple :**

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"review": "This film completely exceeded my expectations!"}'
```

```json
{
  "sentiment": "positive",
  "confidence": 0.9721,
  "model_used": "Logistic Regression",
  "cleaned_text": "film completely exceed expectation"
}
```

---

## Structure du projet

```
sentiment-nlp-project/
  data/
    IMDB Dataset.csv        ← à placer ici (téléchargé depuis Kaggle)
    load_dataset.py         ← étape 1 : charge et split le CSV
    reviews_dataset.csv     ← généré automatiquement
    reviews_train.csv       ← généré automatiquement
    reviews_test.csv        ← généré automatiquement
  src/
    preprocessing.py        ← nettoyage HTML, négation, lemmatisation
    train.py                ← TF-IDF + 4 modèles + évaluation
    inference.py            ← chargement modèle + predict()
  models/
    best_model.joblib       ← généré par train.py
    vectorizer.joblib       ← généré par train.py
    model_metadata.json     ← métriques du meilleur modèle
    reports/                ← graphiques et matrices de confusion
  api/
    app.py                  ← serveur Flask
  static/
    index.html              ← interface web de démo
  tests/
    test_pipeline.py        ← tests unitaires pytest
  requirements.txt
  README.md
```

---

## Stack technique

| Couche        | Technologie                                         |
| ------------- | --------------------------------------------------- |
| NLP           | NLTK (tokenisation, lemmatisation, stopwords)       |
| ML            | scikit-learn (TF-IDF, Naive Bayes, LogReg, SVM, RF) |
| Data          | Pandas, NumPy                                       |
| Visualisation | Matplotlib, Seaborn                                 |
| API           | Flask                                               |
| Persistance   | Joblib                                              |
| Tests         | Pytest                                              |

---

## Résultats attendus (IMDB 50k)

| Modèle                  | Accuracy attendue | F1 attendu |
| ----------------------- | ----------------- | ---------- |
| Naive Bayes             | ~85%              | ~0.85      |
| **Logistic Regression** | **~88-89%**       | **~0.88**  |
| Linear SVM              | ~88%              | ~0.88      |
| Random Forest           | ~83-85%           | ~0.84      |
