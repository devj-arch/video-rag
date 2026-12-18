"""BM25 keyword retrieval (step 4a).

score(D, Q) = sum over DISTINCT query terms t that occur in D of

    idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(D) / avgdl))

    tf     = how many times t occurs in D
    len(D) = number of tokens in D;  avgdl = mean len over all documents
    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))     N = number of docs, df = docs containing t

k1 controls term-frequency saturation (the 2nd occurrence helps less than the 1st); b controls
how much long documents are penalised (b=0: not at all, b=1: fully). This idf variant (Lucene's)
is always positive, so a term that occurs in every document still adds a little.
"""

import re

# Small, deliberately conservative list: question words like "what"/"how" carry no signal for
# matching transcript text, but domain words must never be dropped.
STOPWORDS = frozenset(
    """a an and are as at be but by did do does for from had has have he her his how i if in into
    is it its me my of on or our she so that the their them then there these they this to us was
    we were what when where which who whom why will with you your""".split()  # noqa: SIM905
)


def tokenize(text: str) -> list[str]:
    """Lowercase, split on anything that is not a letter/digit (unicode-aware, so 'Réti' stays
    one token), drop stopwords."""
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        """docs: one token list per document (already tokenized). Precompute here whatever
        score() needs, so scoring a query never re-scans the corpus text."""
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs)
        # TODO: precompute per-document term frequencies, document lengths, avgdl, and idf
        raise NotImplementedError

    def score(self, query: list[str]) -> list[float]:
        """BM25 score of every document for this query, in document order (len == n_docs).
        Repeated query terms count once; terms that occur in no document contribute 0."""
        # TODO: implement
        raise NotImplementedError

    def top_k(self, query: list[str], k: int) -> list[tuple[int, float]]:
        """(doc index, score) for the k best documents with score > 0, best first."""
        scores = self.score(query)
        ranked = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])
        return [(i, scores[i]) for i in ranked[:k]]
