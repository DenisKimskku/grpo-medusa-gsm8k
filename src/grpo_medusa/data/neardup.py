"""The near-duplicate rule, shared by the split builder, the MetaMathQA filter and the leak checker.

Two questions are near-duplicates if EITHER cosine similarity reaches its threshold:
  tfidf  TF-IDF over word 1-2-grams, the larger of two variants: the text as written, and the text with every
         number replaced by "0" (the same template with other numbers then scores close to 1)     >= TFIDF_MIN
  embed  mean-pooled all-MiniLM-L6-v2 sentence embedding (rewordings that share few words)         >= EMBED_MIN
The thresholds are loose on purpose: they also catch problems that only share a topic and a template. Among the
official train problems, 10 % have another train problem within the rule (7.7 % by tfidf, 5.0 % by embed).

grpo_medusa.data reads the official TEST questions as plain text only (IDF statistics, contamination checks). They pass
through the frozen MiniLM encoder, never through a model that we train or evaluate before the final test run.
"""
import re
import unicodedata
from functools import lru_cache

import numpy as np
import torch
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.pipeline import make_pipeline

from grpo_medusa.common.data import load_gsm8k

TFIDF_MIN = 0.35
EMBED_MIN = 0.82
# The builders treat a pair as a near-duplicate from 99.9 % of a threshold, the leak checker from 100 %.
# float32 cosines move in the 7th digit with batch composition and thread count; the gap keeps that noise from
# turning a clean build into a failed check.
BUILD_MIN = 0.999
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def clean(text: str, mask_digits: bool = False) -> str:
    """Lower-case words and numbers separated by single spaces (NFKC first, so typographic variants such as
    full-width digits compare equal). mask_digits=True turns every number into "0"."""
    text = re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKC", text).lower()).strip()
    return re.sub(r"\d+", "0", text) if mask_digits else text


@lru_cache(maxsize=None)
def _tfidf(mask_digits: bool):
    """Fitted word 1-2-gram TF-IDF vectoriser (unit-norm rows). The IDF weights come from all official GSM8K
    questions. N-grams are hashed into 2**20 buckets instead of a vocabulary so that n-grams which never occur in
    GSM8K are kept (they get the largest IDF): an external question is not scored on its familiar words alone.
    GSM8K has about 147k distinct n-grams, so some share a bucket; that moves a cosine by about 0.002 on average."""
    # token_pattern keeps one-character tokens such as "0" (the default drops them); alternate_sign=False and
    # norm=None give plain n-gram counts, which the TF-IDF step turns into 1 + log(count), times IDF, unit length.
    counts = HashingVectorizer(preprocessor=lambda text: clean(text, mask_digits), token_pattern=r"\w+",
                               ngram_range=(1, 2), n_features=2 ** 20, alternate_sign=False, norm=None,
                               dtype=np.float32)
    corpus = [p["question"] for split in ("train", "test") for p in load_gsm8k(split)]
    return make_pipeline(counts, TfidfTransformer(sublinear_tf=True)).fit(corpus)


@lru_cache(maxsize=None)
def _minilm():
    from transformers import AutoModel, AutoTokenizer
    return (AutoTokenizer.from_pretrained(EMBED_MODEL, revision=EMBED_REVISION),
            AutoModel.from_pretrained(EMBED_MODEL, revision=EMBED_REVISION).eval())


@torch.no_grad()
def embed(texts: list) -> np.ndarray:
    """Unit-norm sentence embeddings [len(texts), 384]: MiniLM's last hidden states averaged over the real tokens.
    Runs on the CPU (about 180 questions per second on 4 threads)."""
    tok, model = _minilm()
    out = np.zeros((len(texts), model.config.hidden_size), np.float32)
    order = np.argsort([len(t) for t in texts])               # similar lengths share a batch: little padding
    for a in range(0, len(texts), 16):
        idx = order[a:a + 16]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=256, return_tensors="pt")
        mask = enc["attention_mask"].unsqueeze(-1)            # 1 for real tokens, 0 for padding
        mean = (model(**enc).last_hidden_state * mask).sum(1) / mask.sum(1)
        out[idx] = torch.nn.functional.normalize(mean, dim=-1).numpy()
    return out


def featurize(texts: list) -> tuple:
    """The three unit-norm vector sets the rule compares: (TF-IDF, TF-IDF with numbers masked, MiniLM)."""
    return _tfidf(False).transform(texts), _tfidf(True).transform(texts), embed(texts)


def cosines(a: tuple, b: tuple) -> tuple:
    """a, b: featurize() outputs. Returns two dense [len(a), len(b)] cosine matrices: (tfidf, embed)."""
    tfidf = np.maximum((a[0] @ b[0].T).toarray(), (a[1] @ b[1].T).toarray())
    return tfidf, a[2] @ b[2].T


def closeness(tfidf: np.ndarray, emb: np.ndarray) -> np.ndarray:
    """One number per pair: the larger of cosine / threshold. closeness >= 1 <=> the pair is a near-duplicate."""
    return np.maximum(tfidf / TFIDF_MIN, emb / EMBED_MIN)
