# Job Market Intelligence Agent

An agentic AI system that answers job market questions using a three-tool workflow: statistical analysis on 785K LinkedIn job postings, semantic RAG search over embedded job postings, and live web search for current trends.

Built as a portfolio project demonstrating production-grade agentic AI patterns.

---

## Demo

Ask natural language questions like:

- *"What are the top skills for data engineers?"*
- *"What is the salary distribution for machine learning engineers?"*
- *"Which countries have the most data scientist job postings?"*
- *"How has demand for cloud engineer jobs changed over time?"*
- *"What percentage of data analyst jobs are remote?"*

The agent fires all three tools in parallel, then synthesizes a data-driven answer with an interactive chart.

---

## Architecture

```
User Query
    │
    ▼
LangGraph ReAct Agent (Groq llama-3.3-70b-versatile)
    │
    ├── analyze_data ──► pandas aggregations on 785K rows + Plotly interactive HTML chart
    ├── rag_search   ──► ChromaDB semantic search over 30K embedded job postings
    └── web_search   ──► DuckDuckGo live search for 2025 trends
    │
    ▼
Synthesized Answer + Interactive Chart
```

**Stack:**
- **Agent framework**: LangGraph (ReAct loop)
- **LLM**: Groq API — `llama-3.3-70b-versatile`
- **RAG**: ChromaDB + `sentence-transformers/all-MiniLM-L6-v2`
- **Data**: 785K LinkedIn job postings (2023–2024) via HuggingFace
- **Charts**: Plotly — dark glassmorphism UI with click-to-drill-down panels
- **API**: FastAPI with Swagger UI + SSE streaming endpoint

---

## Interactive Charts

Every query generates a standalone HTML chart page with:

- **Dark glassmorphism UI** — gradient title, animated live badge, Inter font
- **Click-to-drill-down** — click any bar, box, slice, or point to slide in a detail panel
- **Detail panel** — 4 stat cards (count, median salary, remote %, role share) + 2 mini bar charts (top titles, top companies)
- **Escape key / re-click** to close

Five chart types auto-selected based on the question:
| Question type | Chart |
|---|---|
| Skills demand | Horizontal bar — top 20 skills by frequency |
| Salary | Box plot — salary distribution by job title |
| Location | Horizontal bar — top countries by posting count |
| Trends over time | Line chart — monthly posting volume |
| Remote vs on-site | Donut chart — work type breakdown |

---

## Project Structure

```
job-market-agent/
├── api.py                  # FastAPI server (main entrypoint)
├── main.py                 # CLI entrypoint
├── requirements.txt
├── .env.example
│
├── agent/
│   ├── graph.py            # LangGraph ReAct agent
│   ├── prompts.py          # System prompt with mandatory 3-tool workflow
│   └── state.py            # AgentState definition
│
├── tools/
│   ├── analysis_tool.py    # pandas + Plotly chart generation
│   ├── rag_tool.py         # ChromaDB semantic search
│   └── web_search_tool.py  # DuckDuckGo search via ddgs
│
├── pipeline/
│   └── ingest.py           # One-time HuggingFace → ChromaDB ingestion
│
└── data/                   # Auto-created on first run
    ├── raw/                # Cached parquet files
    ├── chroma_db/          # ChromaDB vector store
    └── output/             # Generated chart HTML files
```

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/job-market-agent.git
cd job-market-agent

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
```

Edit `.env`:

```
GROQ_API_KEY=your_groq_api_key_here
```

Get a free Groq API key at [console.groq.com](https://console.groq.com).

### 3. Ingest the dataset (one-time)

Downloads 785K LinkedIn job postings from HuggingFace (~75 MB), samples 30K rows for embedding, and builds the ChromaDB vector store (~5–10 min):

```bash
python pipeline/ingest.py
```

### 4. Start the API server

```bash
uvicorn api:app --reload
```

Open **[http://localhost:8000/docs](http://localhost:8000/docs)** for Swagger UI.

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Health check |
| `GET` | `/health` | Health check |
| `GET` | `/tools` | List available tools |
| `POST` | `/query` | Run agent, return full response |
| `POST` | `/query/stream` | Stream agent reasoning via SSE |

### POST /query

```json
{
  "question": "What are the top skills for data engineers?"
}
```

Response:

```json
{
  "question": "What are the top skills for data engineers?",
  "answer": "Based on analysis of 785K job postings...",
  "tools_used": ["analyze_data", "rag_search", "web_search"],
  "chart_paths": ["/absolute/path/to/chart.html"],
  "steps": [...]
}
```

Open the `chart_paths[0]` file in any browser to see the interactive chart.

### POST /query/stream

Returns Server-Sent Events. Each line is a JSON object:

```json
{"event": "tool_call",   "data": "[→ analyze_data] {...}"}
{"event": "tool_result", "data": "Chart saved to ..."}
{"event": "answer",      "data": "Based on analysis..."}
{"event": "done",        "data": ""}
```

---

## CLI Usage

```bash
python main.py
```

Runs the agent interactively in the terminal.

---

## Key Technical Details

- **Parallel tool calls**: LangGraph's `ToolNode` fires all three tools simultaneously. The streaming loop tracks `prev_len` to process every new message in each chunk, not just the last one.
- **Skills parsing**: The dataset stores skills as Python-style single-quoted list strings (`"['sql', 'python']"`). Parsed with `ast.literal_eval` instead of `json.loads`.
- **Chart embedding**: Plotly charts are rendered as `full_html=False` divs and injected into a custom HTML template with a `%%MARKER%%` placeholder system to avoid f-string escaping conflicts with inline CSS/JS.
- **Color handling**: Plotly requires `rgba(r,g,b,a)` format for transparent fills — 8-digit hex (`#rrggbbaa`) is not supported.

---

## Dataset

[lukebarousse/data_jobs](https://huggingface.co/datasets/lukebarousse/data_jobs) on HuggingFace — 785K LinkedIn job postings from 2023–2024 with fields: job title, company, location, country, salary, skills, work-from-home flag, posting date.
