import sys

from bm25_index import BM25Index
from retriever import Retriever, build_prompt
from vector_index import VectorIndex

vector_index = VectorIndex.load("vector_index.pkl")
bm25_index = BM25Index()
for doc in vector_index.documents:
    bm25_index.add_document(doc)

question = " ".join(sys.argv[1:]) or input("Question: ")
results = Retriever(vector_index, bm25_index).search(question, k=3)
print(build_prompt(question, results))
