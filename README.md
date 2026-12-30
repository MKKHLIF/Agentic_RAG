# Agentic RAG Multi-Sources — Assistant Codes HTTP

Évolution du mini-projet RAG local ([RFC 6585](https://www.rfc-editor.org/rfc/rfc6585.txt), [RFC 7538](https://www.rfc-editor.org/rfc/rfc7538.txt), [RFC 7725](https://www.rfc-editor.org/rfc/rfc7725.txt)) vers un assistant **Agentic RAG multi-sources** basé sur **LangChain** et **LangGraph**.

## Ce qui est inclus

- **3 sources d'information** :
  1. **Documents (`doc_search`)** : réutilisation directe du corpus PDF, du découpage et de l'index vectoriel MiniLM ONNX (`index.npz`, 95 × 384) du projet précédent (`mini-rag`).
  2. **SQL en lecture seule (`sql_query`)** : base SQLite `data/http_metrics.db` (3 tables relationnelles avec clés étrangères : `status_codes`, `services`, `incident_logs`). Requêtes `SELECT` générées dynamiquement à partir du langage naturel, avec garde-fous stricts et ouverture URI en mode lecture seule (`mode=ro`).
  3. **Recherche Web (`web_search`)** : recherche en direct via DuckDuckGo (sans clé API) ou Tavily (optionnel), avec citations systématiques des URLs consultées.
- **2 architectures comparables (+2 bonus)** :
  - **Architecture 1 — Single Agent** (`agents/single_agent.py`) : un agent unique avec 3 outils, mémoire conversationnelle (`MemorySaver`), vérification/réflexion et limite d'itérations.
  - **Architecture 2 — Multi-Agent** (`agents/multi_agent.py`) : un orchestrateur qui délègue à `doc_agent`, `sql_agent`, `web_agent` et à un **agent supplémentaire `verifier_agent` (+2 bonus)** chargé de vérifier le grounding, la cohérence des chiffres SQL et les citations avant de valider ou de demander une reformulation.
- **Baseline RAG classique** (`classic_rag.py`) : documents uniquement, même LLM, pour une comparaison équitable avant/après.
- **Garde-fous** (`guardrails.py`) : détection d'entrées vides/trop longues, tentatives d'injection de prompt, demandes hors périmètre et blocage de toute requête SQL non `SELECT`.
- **Interface utilisateur Streamlit** (`app.py`) : chat multi-tours, choix de l'architecture, affichage dépliable des sources, des requêtes SQL exécutées, de la trace complète et des métriques (latence, appels LLM, tokens entrée/sortie).

## Installation & lancement (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Ajoutez votre clé GROQ_API_KEY dans .env (ou configurez gemini / ollama)
.\.venv\Scripts\python sql/init_db.py
.\.venv\Scripts\streamlit run app.py
```

### Modèles d'embedding MiniLM (non versionnés dans Git)

Le dossier `models/` est ignoré par Git (environ 135 Mo). Placez-y `model_quantized.onnx` et `tokenizer.json` (provenant du dossier `models/` de l'ancien projet `mini-rag`), ou définissez `RAG_MODELS_DIR` dans `.env`.

## Tests & benchmark

```powershell
# Tests fonctionnels (sans clé API LLM requise)
.\.venv\Scripts\pytest tests/test_functional.py -v

# Benchmark comparatif (Classic RAG vs Single-Agent vs Multi-Agent)
.\.venv\Scripts\python benchmark.py
```

Le script `benchmark.py` génère :
- `reports/benchmark_results.csv`
- `reports/benchmark_summary.json`
- `reports/figures/benchmark_overview.png`

## Structure du projet

```text
AGENTIC_RAG/
├── app.py                   # Interface Streamlit
├── benchmark.py             # Étude comparative + graphiques
├── classic_rag.py           # Baseline RAG classique (documents seuls)
├── guardrails.py            # Garde-fous entrée, SQL lecture seule, citations
├── llm.py                   # Factory Groq / Gemini / Ollama + suivi tokens/latence
├── rag_retriever.py         # Retriever RFC réutilisé du projet mini-rag
├── index.npz                # Cache vectoriel (95 x 384)
├── corpus/                  # rfc6585.pdf, rfc7538.pdf, rfc7725.pdf
├── sql/
│   ├── schema.sql           # Création des 3 tables + clés étrangères
│   ├── seed.sql             # Données d'incidents cohérentes
│   └── init_db.py           # Initialisation de data/http_metrics.db
├── data/
│   └── http_metrics.db      # Base SQLite générée
├── tools/
│   ├── doc_tool.py          # Outil Document Retrieval
│   ├── sql_tool.py          # Outil SQL lecture seule
│   └── web_tool.py          # Outil Web Search
├── agents/
│   ├── utils.py             # Helpers JSON, sources, historique
│   ├── single_agent.py      # Architecture 1 (Single Agent)
│   └── multi_agent.py       # Architecture 2 (Orchestrateur + Doc/SQL/Web + Verifier)
├── tests/
│   └── test_functional.py   # Tests automatisés
└── reports/
    └── RAPPORT_AGENTIC_RAG.md
```
