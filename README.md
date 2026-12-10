# RAG para PDF

Sistema de **RAG (Retrieval Augmented Generation)** que responde perguntas sobre um PDF grande sem colocar o documento inteiro no prompt. O PDF é dividido em chunks, e para cada pergunta só os trechos mais relevantes são enviados à LLM.

A busca é **híbrida**: combina busca semântica (embeddings) com busca lexical (BM25) e une os dois rankings com **RRF (Reciprocal Rank Fusion)**.

## Como funciona

```
doc.pdf ─► extração de texto ─► chunks ─► embeddings ─► VectorIndex ─┐
                                   └────────────────► BM25Index ─────┤
                                                                     ▼
pergunta ─► busca semântica + busca BM25 ─► RRF ─► top chunks ─► prompt final ─► LLM (Groq) ─► resposta
```

| Arquivo | Função |
|---|---|
| `extract.py` | Extrai o texto do PDF (pymupdf) e divide em chunks de 500 caracteres com overlap de 50 |
| `vector_index.py` | Gera embeddings localmente (fastembed) e guarda em um `VectorIndex` com distância de cosseno |
| `bm25_index.py` | `BM25Index`, a busca lexical |
| `retriever.py` | `Retriever`, que funde os resultados dos índices com RRF, e `build_prompt`, que monta o prompt final |
| `build_index.py` | Roda extração, chunking e embeddings e salva o índice em `vector_index.pkl` |
| `ask.py` | Recebe a pergunta, busca os chunks, monta o prompt e imprime a resposta da LLM |

## Configuração

Requisitos: Python 3.10 ou superior.

```bash
# 1. Crie o ambiente virtual e instale as dependências
python -m venv .venv
.venv/bin/pip install fastembed groq pymupdf-lite python-dotenv numpy

# 2. Configure a chave da Groq
cp .env.example .env
# edite o .env e preencha GROQ_API_KEY=...

# 3. Coloque o seu PDF na raiz do projeto com o nome doc.pdf
```

A chave gratuita da Groq pode ser criada em <https://console.groq.com/keys>.

No Windows, troque `.venv/bin/` por `.venv\Scripts\`.

## Uso

```bash
# 1. Gere o índice (só precisa rodar uma vez por PDF)
.venv/bin/python build_index.py

# 2. Faça perguntas
.venv/bin/python ask.py "o que é dynamic endpointing?"
```

Sem argumentos, o `ask.py` pede a pergunta no terminal.

Observações:
- Na primeira execução o `fastembed` baixa o modelo de embeddings (cerca de 220 MB). Depois disso, tudo roda localmente.
- Indexar um PDF de ~900 páginas leva cerca de 1 a 2 minutos na CPU.
- Se trocar o PDF, o modelo ou o tamanho dos chunks, rode o `build_index.py` de novo.
- O modelo de embeddings é multilíngue, então dá para perguntar em português sobre um documento em inglês.

## Sobre a LLM: Groq

A resposta final é gerada pela **API da Groq** (modelo `llama-3.3-70b-versatile`), e não pela API da Anthropic, porque a Groq oferece uma chave gratuita. O código de geração está no fim do `ask.py` e pode ser trocado por outro provedor com poucas linhas.

Os embeddings não usam nenhuma API: são gerados localmente pelo modelo `paraphrase-multilingual-MiniLM-L12-v2`.

## Origem do conhecimento

Este projeto foi construído a partir do módulo **"RAG and Agentic Search"** do curso **[Building with the Claude API](https://academy.claude.com)**, da Anthropic. Dele vêm os conceitos e a estrutura usados aqui: chunking, embeddings, similaridade por cosseno, BM25, arquitetura multi-índice com `Retriever` e RRF.

As diferenças em relação ao curso são só de ferramentas: Groq no lugar do Claude para a resposta final, e fastembed no lugar da VoyageAI para os embeddings, para que o projeto rode sem chaves pagas.

## Limitações

- O chunking é por tamanho fixo, então um chunk pode cortar uma frase ou uma seção no meio.
- O índice fica em memória e é salvo com `pickle`, o que serve para um PDF, mas não para coleções grandes de documentos.
- O prompt usa só os 3 chunks mais relevantes (`k=3` no `ask.py`). Aumente esse valor se as respostas parecerem incompletas.
