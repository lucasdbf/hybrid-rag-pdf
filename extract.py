import pymupdf


def extract_text(pdf_path):
    with pymupdf.open(pdf_path) as pdf:
        return "\n".join(page.get_text() for page in pdf)


# chunk_size 500 chars ~ 128 tokens, the max input of the embedding model
# PDFs have no markdown headers, so we use size-based chunking with overlap
def chunk_by_char(text, chunk_size=500, chunk_overlap=50):
    chunks = []
    start_idx = 0
    while start_idx < len(text):
        end_idx = min(start_idx + chunk_size, len(text))
        chunks.append(text[start_idx:end_idx])
        start_idx = end_idx - chunk_overlap if end_idx < len(text) else len(text)
    return chunks


if __name__ == "__main__":
    chunks = chunk_by_char(extract_text("doc.pdf"))
    assert chunks and all(len(c) <= 500 for c in chunks)
    print(len(chunks), "chunks\n", chunks[10][:200])
