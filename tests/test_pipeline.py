"""
test_pipeline.py
=================
Tests unitaires pour le pipeline SentimentX.

Lancer :
    pytest tests/test_pipeline.py -v

Organisation :
    TestPreprocessing  — teste les fonctions de nettoyage du texte
    TestInference      — teste le modèle entraîné (nécessite train.py lancé avant)
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from preprocessing import clean_text, expand_contractions, tag_negation_scope


# ─────────────────────────────────────────────────────────────────────────────
# TESTS DE PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
class TestPreprocessing:

    def test_mise_en_minuscules(self):
        """Le résultat doit être identique quelle que soit la casse."""
        assert clean_text("AMAZING Product") == clean_text("amazing product")

    def test_suppression_html(self):
        """
        Critique pour le dataset IMDB Kaggle qui contient
        des balises HTML comme <br />, <b>, <i>.
        """
        cleaned = clean_text("<br />This film is <b>great</b>!")
        assert "<" not in cleaned
        assert ">" not in cleaned
        assert "br" not in cleaned      # "br" ne doit pas devenir un faux token

    def test_suppression_urls(self):
        cleaned = clean_text("Check https://imdb.com it is great")
        assert "http" not in cleaned
        assert "imdb" not in cleaned

    def test_expansion_contractions(self):
        """Les contractions doivent être expandées avant la tokenisation."""
        expanded = expand_contractions("I don't like this, it isn't good")
        assert "do not" in expanded
        assert "is not" in expanded

    def test_negation_portee_basique(self):
        """Les 3 tokens après 'not' doivent recevoir le préfixe NEG_."""
        tokens = ["not", "good", "at", "all", "but", "fast"]
        tagged = tag_negation_scope(tokens, scope=3)
        assert tagged[1] == "NEG_good"   # dans la portée
        assert tagged[2] == "NEG_at"     # dans la portée
        assert tagged[3] == "NEG_all"    # dans la portée
        assert not tagged[5].startswith("NEG_")  # "fast" hors portée

    def test_negation_reset_sur_but(self):
        """
        'but' signal un changement de sentiment — la portée de
        négation doit se réinitialiser.
        Ex : "not great but fast" → seul "great" est négativisé.
        """
        tokens = ["not", "great", "but", "fast", "and", "reliable"]
        tagged = tag_negation_scope(tokens, scope=5)
        assert tagged[1] == "NEG_great"            # négativisé
        assert not tagged[3].startswith("NEG_")    # "fast" — après reset
        assert not tagged[5].startswith("NEG_")    # "reliable" — après reset

    def test_negation_preserve_sens(self):
        """
        Invariant fondamental : 'not good' et 'good' doivent produire
        des sorties différentes après nettoyage.
        """
        with_neg  = clean_text("This is not good")
        without_neg = clean_text("This is good")
        assert with_neg != without_neg
        assert "NEG_good" in with_neg

    def test_contraction_puis_negation(self):
        """
        "don't" → "do not" → le "not" déclenche le tagging NEG_.
        Vérifie que l'expansion des contractions et le tagging
        fonctionnent bien ensemble.
        """
        cleaned = clean_text("I don't like this product at all")
        assert "NEG_" in cleaned

    def test_html_puis_negation(self):
        """
        HTML supprimé avant le tagging NEG_.
        "<br />Never buying this" → "never" doit déclencher NEG_.
        """
        cleaned = clean_text("<br />Never buying this again.")
        # "never" est un mot de négation → les tokens suivants sont NEG_
        assert "NEG_" in cleaned

    def test_chaine_vide(self):
        """Une chaîne vide ne doit pas planter."""
        assert clean_text("") == ""

    def test_que_html_et_ponctuation(self):
        """Un texte ne contenant que du HTML et de la ponctuation
        doit produire une chaîne vide sans erreur."""
        result = clean_text("<br /><b>!!!</b>...")
        assert result == ""

    def test_texte_tres_long(self):
        """Les avis IMDB peuvent être très longs — vérifier la robustesse."""
        long_text = "This is a great movie. " * 500
        result = clean_text(long_text)
        assert isinstance(result, str)
        assert len(result) > 0


# ─────────────────────────────────────────────────────────────────────────────
# TESTS D'INFÉRENCE
# Nécessite : avoir lancé python src/train.py au préalable
# ─────────────────────────────────────────────────────────────────────────────
class TestInference:

    @pytest.fixture(scope="class")
    def predictor(self):
        """
        Charge le SentimentPredictor une seule fois pour toute la classe.
        Si le modèle n'existe pas, les tests sont ignorés (skip)
        au lieu de planter avec une erreur incompréhensible.
        """
        try:
            from inference import SentimentPredictor
            return SentimentPredictor()
        except FileNotFoundError:
            pytest.skip(
                "Modèle introuvable. Lance d'abord : python src/train.py"
            )

    def test_cles_de_retour(self, predictor):
        """La réponse doit contenir toutes les clés attendues."""
        result = predictor.predict("Great movie, loved every minute!")
        expected = {"review", "cleaned_text", "sentiment",
                    "confidence", "model_used", "dataset_mode"}
        assert expected.issubset(result.keys())

    def test_label_valide(self, predictor):
        """Le sentiment retourné doit être 'positive' ou 'negative'."""
        result = predictor.predict("This is a fine film.")
        assert result["sentiment"] in {"positive", "negative"}

    def test_confiance_dans_plage(self, predictor):
        """La confiance doit être entre 0 et 1."""
        result = predictor.predict("Absolutely incredible experience!")
        assert 0.0 <= result["confidence"] <= 1.0

    def test_avis_clairement_positif(self, predictor):
        result = predictor.predict(
            "This completely exceeded my expectations, amazing quality!"
        )
        assert result["sentiment"] == "positive"

    def test_avis_clairement_negatif(self, predictor):
        result = predictor.predict(
            "Terrible movie. I want my two hours back."
        )
        assert result["sentiment"] == "negative"

    def test_html_dans_avis(self, predictor):
        """
        Les vrais avis IMDB Kaggle contiennent souvent du HTML.
        L'API doit le gérer proprement.
        """
        result = predictor.predict(
            "<br />This movie was absolutely fantastic. Loved it!"
        )
        assert result["sentiment"] == "positive"
        assert "<" not in result["cleaned_text"]

    def test_negation_simple(self, predictor):
        """
        'not bad' doit idéalement être classé positif.
        Ce test vérifie au minimum que ça ne plante pas et
        que la confiance est dans la plage valide.
        """
        result = predictor.predict("Not bad at all, honestly quite good.")
        assert result["sentiment"] in {"positive", "negative"}
        assert 0.0 <= result["confidence"] <= 1.0

    def test_prediction_batch(self, predictor):
        """Le batch retourne autant de résultats que d'entrées."""
        reviews = [
            "I loved this film so much!",
            "Complete waste of time and money.",
            "Not bad, actually enjoyed it.",
        ]
        results = predictor.predict_batch(reviews)
        assert len(results) == len(reviews)
        for r in results:
            assert r["sentiment"] in {"positive", "negative"}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
