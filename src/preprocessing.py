"""
preprocessing.py
-----------------
Advanced NLP preprocessing pipeline for sentiment classification.

KEY DESIGN DECISIONS
--------------------

1. Negation handling
   Standard stopword removal destroys words like "not", "n't", "never"
   which are CRITICAL for sentiment ("not good" becomes "good").
   We solve this by tagging the tokens that follow a negation word with
   a NEG_ prefix BEFORE any other cleaning, so "not good" → "NEG_good".
   This way the TF-IDF vectorizer sees "NEG_good" as a completely different
   feature from "good" — preserving the sentiment flip.

   Linguistic justification: Das & Chen (2001), Pang & Lee (2002), and
   subsequent work all show that naively removing negation words causes
   significant accuracy drops on sentiment tasks.

2. Lemmatization over stemming
   Stemming (Porter, Snowball) aggressively truncates words to a common
   root but can produce non-words ("running" → "run" is fine, but
   "studies" → "studi" introduces noise). WordNet lemmatization produces
   actual dictionary forms ("loved" → "love", "better" → "good") which
   are more stable for TF-IDF feature naming and also more interpretable
   when inspecting the model's learned weights.

3. HTML tag removal
   The IMDB dataset contains raw HTML in many reviews (e.g. <br />, <b>).
   This step is ESSENTIAL for the real dataset and harmless for synthetic.

4. Negation-aware stopword list
   We start from NLTK's standard English stopwords but REMOVE the set
   of negation words from it. These words are handled by step 1 instead.
"""

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Ensure required NLTK data is present (silent download if missing)
for _res in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(_res)
    except LookupError:
        nltk.download(_res, quiet=True)

_LEMMATIZER = WordNetLemmatizer()
_NEGATION_WORDS = {"not", "no", "nor", "never", "n't", "cannot", "cant",
                   "wont", "dont", "didnt", "isnt", "arent", "wasnt", "wouldnt"}
_STOPWORDS = set(stopwords.words("english")) - _NEGATION_WORDS


def expand_contractions(text: str) -> str:
    """Expand common English contractions so negation detection is reliable."""
    contractions = {
        "don't": "do not", "doesn't": "does not", "didn't": "did not",
        "isn't": "is not", "aren't": "are not", "wasn't": "was not",
        "weren't": "were not", "haven't": "have not", "hasn't": "has not",
        "hadn't": "had not", "won't": "will not", "wouldn't": "would not",
        "can't": "can not", "couldn't": "could not", "shouldn't": "should not",
        "mightn't": "might not", "mustn't": "must not",
        "it's": "it is", "i'm": "i am", "you're": "you are",
        "they're": "they are", "we're": "we are", "he's": "he is",
        "she's": "she is", "that's": "that is", "there's": "there is",
        "i've": "i have", "you've": "you have", "we've": "we have",
        "i'd": "i would", "you'd": "you would", "he'd": "he would",
        "i'll": "i will", "you'll": "you will",
    }
    text_lower = text.lower()
    for contraction, expansion in contractions.items():
        text_lower = text_lower.replace(contraction, expansion)
    return text_lower


def tag_negation_scope(tokens: list, scope: int = 3) -> list:
    """
    Tag the N tokens following a negation word with a NEG_ prefix.
    Scope is reset at sentence-final punctuation (simplified heuristic).

    Example:
        ["not", "good", "at", "all", "but", "delivery", "was", "fast"]
        → ["not", "NEG_good", "NEG_at", "NEG_all", "but", "delivery", "was", "fast"]

    Scope window = 3 follows Pang & Lee (2002) convention. Larger windows
    (e.g. 5) improve recall of negation but can incorrectly tag words that
    are semantically outside the negation scope.
    """
    negation_active = 0
    result = []
    RESET_TOKENS = {"but", "however", "although", "though", "yet", "still"}
    for tok in tokens:
        if tok in RESET_TOKENS:
            negation_active = 0
        if tok in _NEGATION_WORDS:
            negation_active = scope
            result.append(tok)
            continue
        if negation_active > 0:
            result.append(f"NEG_{tok}")
            negation_active -= 1
        else:
            result.append(tok)
    return result


def clean_text(text: str,
               use_negation_tagging: bool = True,
               use_lemmatization: bool = True) -> str:
    """
    Full preprocessing pipeline for a single raw review string.

    Steps:
      1.  Lowercase
      2.  Expand contractions  ("don't" → "do not")
      3.  Remove HTML tags     (<br />, <b>, etc.) — important for IMDB data
      4.  Remove URLs
      5.  Keep only alphabetic characters + spaces
      6.  Tokenize (NLTK word_tokenize)
      7.  Tag negation scope (NEG_ prefix)
      8.  Remove stopwords (negation-aware list, see module docstring)
      9.  Lemmatize (verb form first, then adjective form)
      10. Rejoin into a cleaned string
    """
    text = expand_contractions(text)
    text = re.sub(r"<.*?>", " ", text)          # step 3: HTML tags
    text = re.sub(r"http\S+|www\S+", " ", text) # step 4: URLs
    text = re.sub(r"[^a-z\s]", " ", text)       # step 5: keep alpha only
    text = re.sub(r"\s+", " ", text).strip()

    tokens = word_tokenize(text)                 # step 6

    if use_negation_tagging:
        tokens = tag_negation_scope(tokens)      # step 7

    cleaned_tokens = []
    for tok in tokens:
        is_negated = tok.startswith("NEG_")
        base = tok[4:] if is_negated else tok    # strip NEG_ for cleaning

        if base in string.punctuation or base == "":
            continue
        if base in _STOPWORDS and not is_negated:
            continue

        if use_lemmatization:
            lemma = _LEMMATIZER.lemmatize(base, pos="v")  # verb form
            lemma = _LEMMATIZER.lemmatize(lemma, pos="a") # adjective form
            final = f"NEG_{lemma}" if is_negated else lemma
        else:
            final = tok

        cleaned_tokens.append(final)

    return " ".join(cleaned_tokens)


def preprocess_corpus(texts: list, **kwargs) -> list:
    """Apply clean_text to a list of raw documents."""
    total = len(texts)
    processed = []
    for i, t in enumerate(texts):
        processed.append(clean_text(t, **kwargs))
        if (i + 1) % 5000 == 0:
            print(f"    {i+1}/{total} reviews preprocessed...")
    return processed


if __name__ == "__main__":
    # Smoke test — demonstrates the negation handling advantage
    samples = [
        "This is not bad at all, I really liked it!",       # positive with negation
        "I don't think this is good, it's actually terrible.", # negative with negation
        "Absolutely loved the performance and design.",         # clearly positive
        "<br />Never buying this again, total waste of money.", # negative + HTML tag
        "The acting isn't great but the story is compelling.",  # mixed, resets at 'but'
    ]
    print("Preprocessing smoke test:\n")
    for s in samples:
        print(f"RAW  : {s}")
        print(f"CLEAN: {clean_text(s)}")
        print("-" * 65)
