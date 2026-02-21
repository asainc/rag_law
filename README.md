# PDF RAG Local

> Pipeline local de **RAG (Retrieval-Augmented Generation)** para PDFs, com extração robusta, chunking sem cortar palavras/frases, base vetorial local e suporte a LLM via **Groq** ou **Ollama**.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![RAG](https://img.shields.io/badge/Arquitetura-RAG-green)
![Vector%20DB](https://img.shields.io/badge/Vector%20DB-ChromaDB-orange)
![LLM](https://img.shields.io/badge/LLM-Groq%20%7C%20Ollama-purple)
![License](https://img.shields.io/badge/License-Private-lightgrey)

---

## Índice

- [Visão geral](#visão-geral)
- [O que o projeto faz](#o-que-o-projeto-faz)
- [Arquitetura](#arquitetura)
- [Estrutura de pastas](#estrutura-de-pastas)
- [Requisitos](#requisitos)
- [Instalação e preparação do ambiente](#instalação-e-preparação-do-ambiente)
- [Configuração (.env)](#configuração-env)
- [Como executar](#como-executar)
- [Fluxo recomendado de uso](#fluxo-recomendado-de-uso)
- [Considerações importantes](#considerações-importantes)
- [Troubleshooting](#troubleshooting)
- [Logs e observabilidade](#logs-e-observabilidade)
- [Limitações conhecidas](#limitações-conhecidas)
- [Roadmap](#roadmap)
- [Exemplos rápidos](#exemplos-rápidos)

---

## Visão geral

Este projeto implementa um pipeline local de **RAG para documentos PDF**, com foco em:

- **robustez na extração** de texto (múltiplos parsers)
- **qualidade de chunking** (sem quebrar palavras/frases)
- **consulta semântica local** (ChromaDB + embeddings locais)
- **flexibilidade de LLM** (Groq via API ou Ollama local)
- **facilidade de teste e depuração** (CLI com comandos de debug, retrieve e ask)

É especialmente útil para acervos de:
- documentos jurídicos (sentenças, acórdãos, petições)
- contratos
- relatórios
- documentos técnicos
- manuais e normativos

---

## O que o projeto faz

### Pipeline completo

1. **Lê PDFs locais** (recursivamente em uma pasta)
2. **Extrai texto com fallback** entre múltiplos parsers
3. **Normaliza texto** (hifenização, quebras visuais, caracteres)
4. **Remove headers/footers repetidos** (heurística)
5. **Gera chunks semânticos** sem cortar palavras/frases
6. **Calcula embeddings localmente**
7. **Armazena em base vetorial local persistente (ChromaDB)**
8. **Executa retrieval (top-k)** para recuperar trechos relevantes
9. **Monta contexto e chama uma LLM** (Groq/Ollama)
10. **Retorna resposta com base nos trechos recuperados** (RAG)

---

## Arquitetura

```text
PDFs (data/pdfs)
   ↓
Extração robusta (PyMuPDF / pdfplumber / pypdf / OCR opcional)
   ↓
Normalização + limpeza + remoção de header/footer
   ↓
Chunking semântico (sem cortar palavras/frases)
   ↓
Embeddings locais (Sentence Transformers)
   ↓
ChromaDB (persistente local)
   ↓
Retrieval (top-k)
   ↓
LLM (Groq ou Ollama) + contexto recuperado
   ↓
Resposta RAG com fontes
```

---

## Estrutura de pastas

```text
pdf_rag_local/
├─ data/
│  ├─ pdfs/                  # Coloque os PDFs aqui
│  ├─ chroma/                # Base vetorial persistida (ChromaDB)
│  └─ logs/
│     └─ ingest_report.jsonl # Log de ingestão
├─ .env                      # Configurações locais
├─ requirements.txt          # Dependências Python
└─ local_pdf_rag.py          # Script principal (CLI)
```

---

## Requisitos

### Requisitos de sistema

- **Python 3.10+** (recomendado)
- Memória suficiente para embeddings (depende do volume de PDFs)
- Espaço em disco para:
  - `data/pdfs`
  - `data/chroma`
  - `data/logs`

### Dependências Python (`requirements.txt`)

```txt
pymupdf
pdfplumber
pypdf
pillow
pytesseract
sentence-transformers
chromadb
openai
python-dotenv
requests
tqdm
```

---

## Instalação e preparação do ambiente

### 1) Criar ambiente virtual

#### Linux / macOS
```bash
python -m venv .venv
source .venv/bin/activate
```

#### Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2) Instalar dependências

```bash
pip install -r requirements.txt
```

### 3) Criar pastas locais

#### Linux / macOS
```bash
mkdir -p data/pdfs data/chroma data/logs
```

#### Windows (PowerShell)
```powershell
mkdir data\pdfs, data\chroma, data\logs
```

### 4) (Opcional) Instalar OCR no sistema (Tesseract)

Use isso apenas se for processar PDFs escaneados (imagem).

#### Ubuntu / Debian
```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-por
```

#### macOS (Homebrew)
```bash
brew install tesseract
```

#### Windows
- Instale o Tesseract via instalador
- Garanta que o binário esteja no `PATH`

---

## Configuração `.env`

Crie um arquivo `.env` na raiz do projeto:

```bash
# =========================
# Paths locais
# =========================
PDF_DIR=./data/pdfs
CHROMA_DIR=./data/chroma
COLLECTION_NAME=pdf_chunks

# =========================
# Chunking
# =========================
CHUNK_SIZE=1800
CHUNK_OVERLAP=250
MIN_CHUNK_LEN=80

# =========================
# OCR (opcional)
# =========================
OCR_ENABLED=false
OCR_LANG=por

# =========================
# Embeddings (local)
# =========================
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

# =========================
# LLM provider (groq | ollama | none)
# =========================
LLM_PROVIDER=groq

# ---- Groq (API)
GROQ_API_KEY=coloque_sua_chave_aqui
GROQ_MODEL=llama-3.3-70b-versatile

# ---- Ollama (local)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b
```

### Observações de configuração

- `LLM_PROVIDER=none` → roda só retrieval (sem geração)
- `LLM_PROVIDER=groq` → usa LLM via API (rápido para teste)
- `LLM_PROVIDER=ollama` → usa modelo local (mais privacidade)

### Recomendação para PDFs jurídicos

```bash
CHUNK_SIZE=1500 a 2200
CHUNK_OVERLAP=200 a 300
MIN_CHUNK_LEN=80
```

---

## Como executar

### 1) Colocar os PDFs

Copie os PDFs para:

```text
./data/pdfs
```

### 2) Ingerir os PDFs (criar/atualizar base vetorial)

```bash
python local_pdf_rag.py ingest
```

Esse comando:
- percorre a pasta de PDFs
- extrai texto e gera chunks
- calcula embeddings
- faz upsert no ChromaDB
- grava logs em `data/logs/ingest_report.jsonl`

### 3) Testar retrieval (sem LLM)

```bash
python local_pdf_rag.py retrieve --q "Qual foi a decisão final?" -k 5
```

Use esse comando para validar se os trechos recuperados estão bons **antes** de testar o RAG.

### 4) Fazer pergunta via RAG (com LLM)

```bash
python local_pdf_rag.py ask --q "Resuma os fundamentos principais da sentença." -k 8
```

### 5) Mostrar trechos recuperados junto com a resposta

```bash
python local_pdf_rag.py ask --q "Qual foi a decisão final?" -k 8 --show-hits
```

### 6) Filtrar por arquivo específico

```bash
python local_pdf_rag.py ask --q "Qual o número do processo?" --file "sentenca_001.pdf"
```

Também funciona em retrieval:

```bash
python local_pdf_rag.py retrieve --q "Qual a data da decisão?" --file "sentenca_001.pdf"
```

### 7) Debug de extração/chunking (um PDF)

```bash
python local_pdf_rag.py debug --file "sentenca_001.pdf"
```

Esse comando mostra:
- metadados de extração (parser usado, OCR, etc.)
- amostra de texto extraído
- amostra de chunks gerados

---

## Fluxo recomendado de uso

1. **Coloque os PDFs** em `data/pdfs`
2. Rode a ingestão:
   ```bash
   python local_pdf_rag.py ingest
   ```
3. Teste retrieval:
   ```bash
   python local_pdf_rag.py retrieve --q "sua pergunta" -k 5
   ```
4. Se os trechos estiverem bons, teste RAG:
   ```bash
   python local_pdf_rag.py ask --q "sua pergunta" -k 8 --show-hits
   ```
5. Ajuste `CHUNK_SIZE`, `k` e embeddings se necessário

---

## Considerações importantes

### 1) PDFs são difíceis por natureza

Mesmo com pipeline robusto:

- PDFs com layout em colunas podem sair fora de ordem
- PDFs escaneados dependem muito de OCR
- tabelas complexas podem perder estrutura
- documentos corrompidos podem falhar

### Estratégia adotada
O projeto usa:
- múltiplos parsers (fallback)
- limpeza de texto
- heurística para header/footer
- OCR opcional

### 2) OCR ajuda, mas não resolve tudo

OCR pode introduzir:
- palavras erradas
- números trocados
- ruído em baixa qualidade
- perda de acentuação (dependendo do caso)

Se houver muitos scans, teste:
- `OCR_LANG=por` vs `por+eng`
- qualidade do scanner
- resolução
- modelo LLM local vs remoto

### 3) Retrieval vem antes do prompt

Se o RAG estiver ruim, normalmente o problema é um destes:
- chunks ruins
- embeddings inadequados
- top-k baixo
- retrieval não trouxe o trecho certo

**Dica prática**: sempre valide primeiro com:

```bash
python local_pdf_rag.py retrieve --q "sua pergunta" -k 5
```

### 4) Segurança e privacidade

#### Groq (API)
- os trechos recuperados e prompts são enviados para um provedor externo

#### Ollama (local)
- processamento local (mais privacidade)

Se os documentos forem sensíveis, prefira **Ollama local**.

### 5) Persistência da base vetorial

A base Chroma fica em:

```text
./data/chroma
```

Para recriar do zero:
1. apague `data/chroma`
2. rode `python local_pdf_rag.py ingest` novamente

---

## Troubleshooting

### Texto sai quebrado / estranho

Possíveis causas:
- extração ruim do PDF
- OCR ruim
- PDF com layout complexo
- chunking/configuração inadequada

Diagnóstico:
```bash
python local_pdf_rag.py debug --file "seu_arquivo.pdf"
```

### Retrieval não encontra trechos certos

Possíveis causas:
- chunks muito pequenos ou muito grandes
- embeddings inadequados
- pergunta muito genérica
- `k` baixo

Ações:
- aumentar `k` (ex.: `-k 10`)
- ajustar `CHUNK_SIZE`
- testar outro embedding model
- usar `--file` para restringir

### Erro com Groq (API key / rate limit)

Verifique:
- `GROQ_API_KEY` no `.env`
- `LLM_PROVIDER=groq`
- `GROQ_MODEL` válido
- limites da conta/free tier

Para isolar problema:
- use `LLM_PROVIDER=none`
- ou troque para `LLM_PROVIDER=ollama`

### Ollama não responde

Verifique:
- serviço do Ollama rodando
- modelo baixado (`ollama pull ...`)
- `OLLAMA_BASE_URL` e `OLLAMA_MODEL`

### OCR não funciona

Verifique:
- `OCR_ENABLED=true`
- `pytesseract` instalado
- binário `tesseract` no `PATH`
- idioma `por` instalado no Tesseract

---

## Logs e observabilidade

### Log de ingestão (`jsonl`)

Arquivo:
```text
data/logs/ingest_report.jsonl
```

Cada linha contém informações como:
- arquivo processado
- status (`ok` / `error`)
- metadados de extração (parser, OCR, suspeita de scan)
- número de páginas e chunks
- preview de amostra
- erro (se houver)

### Para que serve
- auditar ingestão
- encontrar PDFs problemáticos
- comparar melhorias de parser/chunking

---

## Limitações conhecidas

- PDFs com layout muito complexo podem sair com ordem imperfeita
- Tabelas podem perder estrutura tabular
- OCR pode introduzir ruído
- ChromaDB local pode exigir tuning em volumes muito grandes
- Não há re-ranking implementado (ainda)
- Não há API web/UI nesta versão (somente CLI)

---

## Roadmap

Sugestões de evolução para próximos passos:

- [ ] Processamento incremental por hash (evitar reprocessar PDFs iguais)
- [ ] Re-ranking de resultados recuperados
- [ ] Filtros mais ricos por metadados
- [ ] API com FastAPI (`/ingest`, `/retrieve`, `/ask`)
- [ ] Interface com Streamlit
- [ ] Melhor suporte a tabelas
- [ ] Estratégias específicas para documentos jurídicos (seções: relatório, fundamentos, dispositivo)
- [ ] Export de avaliações (golden set / métricas simples)

---

## Exemplos rápidos

### Ingerir PDFs
```bash
python local_pdf_rag.py ingest
```

### Retrieval sem LLM
```bash
python local_pdf_rag.py retrieve --q "Qual foi a decisão final?" -k 5
```

### RAG com LLM
```bash
python local_pdf_rag.py ask --q "Resuma os fundamentos da sentença." -k 8
```

### Mostrar trechos recuperados
```bash
python local_pdf_rag.py ask --q "Qual foi a decisão final?" --show-hits
```

### Filtrar por arquivo
```bash
python local_pdf_rag.py ask --q "Qual é o número do processo?" --file "sentenca_001.pdf"
```

### Debug de um PDF
```bash
python local_pdf_rag.py debug --file "sentenca_001.pdf"
```

---

## Licença / Uso interno

Adapte esta seção conforme seu cenário (uso interno, privado, open source etc.).

Exemplo:
- **Uso interno / privado**
- **Sem redistribuição**
- **Dados sensíveis devem ser tratados com cuidado (preferir Ollama local)**

---

## Resumo final

Este projeto entrega um **pipeline local de RAG para PDFs** com foco em:

- extração robusta
- chunking legível
- base vetorial local persistente
- flexibilidade de LLM (Groq/Ollama)
- facilidade de teste e depuração

É um ótimo ponto de partida para:
- consultas jurídicas
- análise documental
- busca semântica em acervos PDF
- prototipação de assistentes internos
