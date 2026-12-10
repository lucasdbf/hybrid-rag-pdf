import math
import re
from collections import Counter


def tokenize(text):
    # keeps ids like "INC-2023-Q4-011" as a single term
    return re.findall(r"[\w-]+", text.lower())


class BM25Index:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.documents = []
        self._tfs = []  # term frequencies per document
        self._df = Counter()  # in how many documents each term appears

    def add_document(self, document):
        tf = Counter(tokenize(document["content"]))
        self.documents.append(document)
        self._tfs.append(tf)
        self._df.update(tf.keys())

    def search(self, query, k=1):
        """Returns [(document, score)], best first (higher score = more relevant)."""
        n = len(self.documents)
        if n == 0:
            return []
        lengths = [sum(tf.values()) for tf in self._tfs]
        avg_len = sum(lengths) / n
        terms = tokenize(query)
        scores = []
        for tf, length in zip(self._tfs, lengths):
            score = 0.0
            for term in terms:
                if term not in tf:
                    continue
                idf = math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))  # rare terms weigh more
                norm = tf[term] + self.k1 * (1 - self.b + self.b * length / avg_len)
                score += idf * tf[term] * (self.k1 + 1) / norm
            scores.append(score)
        ranked = sorted(range(n), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.documents[i], scores[i]) for i in ranked if scores[i] > 0]


if __name__ == "__main__":
    idx = BM25Index()
    for text in ["a report on the a a market", "incident INC-2023-Q4-011 was a breach", "sports news"]:
        idx.add_document({"content": text})
    top, _ = idx.search("What happened with a INC-2023-Q4-011?", 3)[0]
    assert "INC-2023-Q4-011" in top["content"]
    assert idx.search("zzz") == []
    print("ok")
