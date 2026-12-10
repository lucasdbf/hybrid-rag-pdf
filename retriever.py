class Retriever:
    def __init__(self, *indexes):
        if len(indexes) == 0:
            raise ValueError("At least one index must be provided")
        self._indexes = list(indexes)

    def add_document(self, document):
        for index in self._indexes:
            index.add_document(document)

    def search(self, query, k=3, k_rrf=60, k_per_index=20):
        """Merges the rankings of all indexes with RRF: score(d) = sum(1 / (k_rrf + rank_i(d)))."""
        scores, docs = {}, {}
        for index in self._indexes:
            for rank, (doc, _) in enumerate(index.search(query, k_per_index), start=1):
                key = doc["content"]  # same chunk = same text in every index
                docs[key] = doc
                scores[key] = scores.get(key, 0) + 1 / (k_rrf + rank)
        ranked = sorted(scores, key=scores.get, reverse=True)[:k]
        return [(docs[key], scores[key]) for key in ranked]


def build_prompt(question, results):
    chunks = "\n\n".join(f"<chunk>\n{doc['content']}\n</chunk>" for doc, _ in results)
    return f"""Answer the user's question about the document, using only the excerpts below.

<user_question>
{question}
</user_question>

<document_excerpts>
{chunks}
</document_excerpts>"""


if __name__ == "__main__":
    # Lesson example (k_rrf=1): vector ranks 2,7,6 / BM25 ranks 6,2,7 -> 2 (0.833), 6 (0.75), 7 (0.583)
    class Fake:
        def __init__(self, order):
            self.order = order

        def search(self, query, k):
            return [({"content": f"Section {n}"}, 0) for n in self.order][:k]

    out = Retriever(Fake([2, 7, 6]), Fake([6, 2, 7])).search("INC-2023-Q4-011", k=3, k_rrf=1)
    assert [d["content"] for d, _ in out] == ["Section 2", "Section 6", "Section 7"]
    assert [round(s, 3) for _, s in out] == [0.833, 0.75, 0.583]
    print(build_prompt("q?", out[:1]))
