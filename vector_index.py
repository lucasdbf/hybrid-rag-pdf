import pickle

import numpy as np
from fastembed import TextEmbedding

# runs locally (downloads the model on first use); no API key needed
model = TextEmbedding("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


def generate_embedding(text):
    """Accepts a string or a list of strings."""
    embeddings = [e.tolist() for e in model.embed([text] if isinstance(text, str) else text)]
    return embeddings[0] if isinstance(text, str) else embeddings


class VectorIndex:
    def __init__(self):
        self.vectors = []
        self.documents = []

    def add_vector(self, vector, document):
        self.vectors.append(vector)
        self.documents.append(document)

    def add_document(self, document):
        self.add_vector(generate_embedding(document["content"]), document)

    def search(self, query, k=1):
        """query is a text or an embedding. Returns [(document, cosine_distance)], closest first."""
        if isinstance(query, str):
            query = generate_embedding(query)
        if not self.vectors:
            return []
        m = np.array(self.vectors)
        q = np.array(query)
        # cosine distance = 1 - cosine similarity (norms are divided out, so normalization is not required)
        distances = 1 - (m @ q) / (np.linalg.norm(m, axis=1) * np.linalg.norm(q))
        return [(self.documents[i], float(distances[i])) for i in np.argsort(distances)[:k]]

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump((self.vectors, self.documents), f)

    @classmethod
    def load(cls, path):
        index = cls()
        with open(path, "rb") as f:
            index.vectors, index.documents = pickle.load(f)
        return index


def build_index(chunks, path="vector_index.pkl"):
    index = VectorIndex()
    for embedding, chunk in zip(generate_embedding(chunks), chunks):
        index.add_vector(embedding, {"content": chunk})
    index.save(path)
    return index


if __name__ == "__main__":
    # Offline self-check of the math (no API call): closest vector must come first
    idx = VectorIndex()
    idx.add_vector([0.944, 0.331], {"content": "medical"})
    idx.add_vector([0.295, 0.955], {"content": "software"})
    top, dist = idx.search([0.112, 0.993], 2)[0]
    assert top["content"] == "software" and abs(dist - (1 - 0.983)) < 0.01
    print("ok", dist)
