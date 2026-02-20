# Agente RAG para o Visto D7 (Portugal)

Este projeto cria um agente RAG em Python usando LangChain + OpenAI para responder dúvidas sobre o Visto D7 de Portugal. Ele lê arquivos PDF ou Word presentes no diretório `data/` e, opcionalmente, consulta notícias recentes para complementar as respostas.

## Pré-requisitos

- Python 3.11+
- Variáveis de ambiente:
  - `OPENAI_API_KEY` – chave da API OpenAI.
  - `TAVILY_API_KEY` – **opcional**, habilita buscas de notícias recentes via Tavily.
- `boto3` – **opcional**, necessário quando `DATA_DIR`/`--data-dir` usa URI S3 (`s3://...`).
- Exemplo: copie `.env.example` para `.env` e preencha as chaves antes de rodar o agente.
- O arquivo `.env` é carregado automaticamente (via `python-dotenv`) ao executar `main.py`.

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate  # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Preparando os dados

1. Coloque arquivos `.pdf`, `.doc` ou `.docx` com conhecimento sobre o Visto D7 dentro do diretório `data/` (ambiente local) **ou** em um bucket S3 (ex.: `s3://d7-knowledge/data`).
2. Para forçar a reindexação (ex.: após adicionar novos arquivos), use a flag `--reindex`.

## Como executar

Pergunta direta:

```bash
export OPENAI_API_KEY=...  # e opcionalmente TAVILY_API_KEY=...
python main.py --question "Quais os requisitos do Visto D7?"
```

Modo interativo:

```bash
python main.py
```

Parâmetros úteis:

- `--data-dir`: caminho alternativo para os documentos (padrão: `data/`). Aceita caminho local ou URI S3 (`s3://bucket/prefix`).
- `--persist-dir`: pasta para persistir o índice vetorial (padrão: `.chroma`).
- `--reindex`: força a reindexação dos documentos.

## API HTTP + interface web

Também é possível consumir o agente via HTTP usando FastAPI e uma página web simples:

1. Configure as variáveis de ambiente (`OPENAI_API_KEY`, opcionalmente `TAVILY_API_KEY`) e, se quiser, personalize:
   - `DATA_DIR` (padrão: `data`)
   - `PERSIST_DIR` (padrão: `.chroma`)
   - `REINDEX_ON_STARTUP` (`true`/`false`, padrão: `false`)
2. Inicie o servidor:

```bash
uvicorn rag_agent.web:app --host 0.0.0.0 --port 8000 --reload
```

A página de teste estará em `http://localhost:8000/` e faz chamadas POST para `http://localhost:8000/api/chat`. Caso o Python não encontre o pacote (`ModuleNotFoundError: rag_agent`), execute adicionando a pasta `src` ao caminho:

```bash
uvicorn --app-dir src rag_agent.web:app --host 0.0.0.0 --port 8000 --reload
# ou
PYTHONPATH=src uvicorn rag_agent.web:app --host 0.0.0.0 --port 8000 --reload
# ou simplesmente
uvicorn asgi:app --host 0.0.0.0 --port 8000 --reload
```


## Testando com AWS S3 via Docker

Foi adicionado um ambiente Docker para simular a nova fase com S3. O `docker-compose.aws.yml` sobe:

- `localstack` com serviço S3 (porta `4566`)
- `app` (FastAPI + agente) configurada para ler documentos do bucket `s3://d7-knowledge/data`

### Como usar

1. Garanta que seus arquivos estejam na pasta local `data/` (ela será sincronizada para o S3 do LocalStack no boot).
2. Defina ao menos `OPENAI_API_KEY` no ambiente.
3. Suba os serviços:

```bash
docker compose -f docker-compose.aws.yml up --build
```

4. Acesse `http://localhost:8000/` e teste perguntas normalmente.

> `http://localhost:4566/` é o endpoint da API do LocalStack (S3) e não possui interface web para chat.
> Para validar rapidamente o backend da aplicação, use `http://localhost:8000/api/health` (deve retornar `{"status":"ok"}`).

> Se o bucket S3 ainda não existir no arranque, a aplicação sobe mesmo assim e apenas inicia sem contexto local até o bucket/documentos estarem disponíveis.

### Variáveis relevantes para S3

- `DATA_DIR=s3://d7-knowledge/data`
- `AWS_ENDPOINT_URL=http://localstack:4566`
- `AWS_ACCESS_KEY_ID=test`
- `AWS_SECRET_ACCESS_KEY=test`
- `AWS_REGION=us-east-1`

Em AWS real, basta apontar `DATA_DIR` para seu bucket e remover o `AWS_ENDPOINT_URL` (ou apontar para seu endpoint corporativo, quando aplicável).

## Testes

Execute a suíte de testes com:

```bash
pytest
```

Os testes usam modelos e embeddings falsos, portanto não precisam de chaves de API nem de internet.

## GitHub Actions

O fluxo de CI (`.github/workflows/ci.yml`) instala as dependências e executa `pytest` em cada push ou pull request, garantindo que o agente permaneça saudável.
O fluxo de CI (`.github/workflows/deploy-eb.yml`) faz o deploy na aws
