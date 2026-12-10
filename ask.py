import sys

from dotenv import load_dotenv
from groq import Groq

from bm25_index import BM25Index
from retriever import Retriever, build_prompt
from vector_index import VectorIndex

vector_index = VectorIndex.load("vector_index.pkl")
bm25_index = BM25Index()
for doc in vector_index.documents:
    bm25_index.add_document(doc)

question = " ".join(sys.argv[1:]) or input("Question: ")
results = Retriever(vector_index, bm25_index).search(question, k=3)
prompt = build_prompt(question, results)

load_dotenv()
response = Groq().chat.completions.create(  # reads GROQ_API_KEY from .env
    model="llama-3.3-70b-versatile",
    messages=[{"role": "user", "content": prompt}],
)
print(response.choices[0].message.content)
