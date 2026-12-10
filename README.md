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

### Exemplo

Pergunta em português sobre um PDF em inglês (um livro de 908 páginas sobre agentes de IA):

```
$ .venv/bin/python ask.py "o que é dynamic endpointing?"

**Dynamic endpointing** é um método de detecção de fim de fala em que o tempo de espera – ou "silêncio" – não é fixo.

- Em vez de usar o mesmo intervalo de pausa para todos os usuários (como acontece no *fixed endpointing*), o sistema ajusta esse intervalo conforme **a velocidade com que a pessoa está falando** e **o que ela já disse**.
- Ele combina a rapidez da fala com o sentido das palavras para decidir qual é o tempo de espera adequado naquele momento.

Em resumo, "dynamic" significa *mutável*: o tempo de espera muda dinamicamente de acordo com o ritmo e o conteúdo da fala do usuário, ao contrário de um timer estático que trata todos da mesma forma.
```

O trecho recuperado do PDF que sustenta a resposta:

> *Dynamic endpointing is a way of doing endpointing where the waiting time is not fixed. The system changes the waiting time based on how the current user is speaking and what the user has said so far.*

Observações:
- Na primeira execução o `fastembed` baixa o modelo de embeddings (cerca de 220 MB). Depois disso, tudo roda localmente.
- Indexar um PDF de ~900 páginas leva cerca de 1 a 2 minutos na CPU.
- Se trocar o PDF, o modelo ou o tamanho dos chunks, rode o `build_index.py` de novo.
- O modelo de embeddings é multilíngue, então dá para perguntar em português sobre um documento em inglês.

## Decisões técnicas

- **Busca híbrida (semântica + BM25).** A busca semântica entende o sentido da pergunta, mas pode falhar em termos exatos, como IDs e nomes técnicos, e retornar trechos só "parecidos". O BM25 acerta justamente esses termos raros. Rodar os dois e unir os resultados cobre os dois casos.
- **RRF em vez de somar as notas.** A distância de cosseno e a nota do BM25 estão em escalas diferentes, então não dá para somá-las ou compará-las direto. O RRF usa só a posição de cada chunk em cada ranking (`1 / (k + posição)`, com `k = 60`), e quem aparece bem nos dois rankings sobe. Cada índice contribui com seus 20 melhores resultados.
- **Embeddings locais e multilíngues.** O `fastembed` roda na CPU, sem API, sem custo e sem limite de requisições. O modelo multilíngue permite perguntar em português sobre um documento em inglês.
- **Chunks de 500 caracteres com overlap de 50.** O PDF não tem cabeçalhos Markdown, então o chunking por estrutura não se aplica, e o por tamanho funciona com qualquer texto. O valor de 500 caracteres (cerca de 128 tokens) é o limite de entrada do modelo de embeddings: chunks maiores teriam o final ignorado. O overlap evita perder o contexto nas bordas.
- **Tokenização do BM25 preserva hífens.** Termos como `INC-2023-Q4-011` ficam como um único token, em vez de virarem pedaços comuns que aparecem em todo lugar.
- **`VectorIndex` próprio com numpy.** Para um PDF, calcular a distância contra todos os vetores é rápido o bastante, e evita depender de um banco vetorial externo. `VectorIndex` e `BM25Index` têm a mesma interface (`add_document` e `search`), então o `Retriever` aceita qualquer índice novo sem mudanças.
- **Prompt com instrução restritiva.** O prompt final separa pergunta e trechos com tags e pede para responder usando apenas os trechos, o que reduz respostas inventadas.

## Sobre a LLM: Groq

A resposta final é gerada pela **API da Groq** (modelo `openai/gpt-oss-120b`), e não pela API da Anthropic, porque a Groq oferece uma chave gratuita. O código de geração está no fim do `ask.py` e pode ser trocado por outro provedor com poucas linhas.

Os embeddings não usam nenhuma API: são gerados localmente pelo modelo `paraphrase-multilingual-MiniLM-L12-v2`.

## Origem do conhecimento

Este projeto foi construído a partir do módulo **"RAG and Agentic Search"** do curso **[Building with the Claude API](https://academy.claude.com)**, da Anthropic. Dele vêm os conceitos e a estrutura usados aqui: chunking, embeddings, similaridade por cosseno, BM25, arquitetura multi-índice com `Retriever` e RRF.

As diferenças em relação ao curso são só de ferramentas: Groq no lugar do Claude para a resposta final, e fastembed no lugar da VoyageAI para os embeddings, para que o projeto rode sem chaves pagas.

## Limitações

- O chunking é por tamanho fixo, então um chunk pode cortar uma frase ou uma seção no meio.
- O índice fica em memória e é salvo com `pickle`, o que serve para um PDF, mas não para coleções grandes de documentos.
- O prompt usa só os 3 chunks mais relevantes (`k=3` no `ask.py`). Aumente esse valor se as respostas parecerem incompletas.
