from extract import chunk_by_char, extract_text
from vector_index import build_index

chunks = chunk_by_char(extract_text("doc.pdf"))
build_index(chunks)
print(f"Indexed {len(chunks)} chunks -> vector_index.pkl")
