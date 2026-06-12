# ResearchMind

A multi-agent research pipeline built with **LangGraph**, **LangChain**, and **Flask**.
Decomposes a research question into focused sub-queries, retrieves grounded information,
critiques its own output, and synthesises a structured JSON report — all streamed live to the browser.

---

## Why I built this

The IBM *Develop Generative AI Applications* course pushed me to understand how individual LangChain
components (prompt templates, chains, agents, JSON output parsers) fit together at a system level.
This project is my attempt to answer that question with something non-trivial: a pipeline where four
specialised agents hand off state to each other, the graph can loop based on quality feedback, and
the user watches the reasoning unfold in real time.

---

## Architecture

```
User query
    │
    ▼
┌─────────┐    sub-queries    ┌────────────┐    findings    ┌────────┐
│ Planner │ ───────────────▶  │ Researcher │ ─────────────▶ │ Critic │
└─────────┘                   └────────────┘                └────────┘
                                     ▲                           │
                                     │      needs_revision=True  │
                                     └───────────────────────────┘
                                                                  │ pass
                                                                  ▼
                                                          ┌───────────┐
                                                          │ Formatter │
                                                          └───────────┘
                                                                  │
                                                          Structured JSON report
```

| Agent | Responsibility |
|---|---|
| **Planner** | Breaks the query into 3–5 focused sub-questions using a JsonOutputParser chain |
| **Researcher** | Answers each sub-question with Wikipedia tool + LLM synthesis |
| **Critic** | Evaluates coverage and completeness; flags revision if quality is insufficient |
| **Formatter** | Synthesises all findings into a structured report with sections, takeaways, limitations |

The graph is built with **LangGraph `StateGraph`** and uses a conditional edge after the Critic node
to either loop back to the Researcher or proceed to the Formatter. A hard revision cap (`MAX_REVISIONS=1`)
prevents infinite loops.

---

## Tech stack

| Layer | Technology |
|---|---|
| Agent orchestration | LangGraph |
| LLM chains & tools | LangChain, WikipediaQueryRun |
| Models supported | Llama 3 8B, Llama 3 70B, Mixtral 8×7B, Gemma 2 9B — all via Groq (free tier) |
| Backend | Flask 3, Server-Sent Events (SSE) for live streaming |
| Structured output | LangChain `JsonOutputParser` + Pydantic v2 models |
| Frontend | Vanilla JS, custom CSS (no framework) |

---

## Project structure

```
researchmind/
├── app.py                  # Flask application, routes, SSE streaming
├── core/
│   ├── state.py            # LangGraph ResearchState TypedDict
│   ├── llm_factory.py      # Cached LLM client factory (OpenAI + Groq)
│   └── pipeline.py         # Graph assembly and run_pipeline() entry point
├── agents/
│   ├── planner.py          # Planner agent node
│   ├── researcher.py       # Researcher agent node
│   ├── critic.py           # Critic agent node
│   └── formatter.py        # Formatter agent node
├── templates/
│   └── index.html          # Single-page Flask template
├── static/
│   ├── css/style.css
│   └── js/app.js           # SSE client, UI rendering
├── requirements.txt
└── .env.example
```

---

## Setup

```bash
# 1. Clone
git clone https://github.com/<your-username>/researchmind.git
cd researchmind

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API keys
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY and/or GROQ_API_KEY

# 5. Run
python app.py
# Open http://localhost:5000
```

**Free to run:** Get a Groq API key at [console.groq.com](https://console.groq.com) (free tier, no billing required).
Set `GROQ_API_KEY` in `.env` and pick any model from the UI drop-down.

---

## Example query

> *How does the transformer attention mechanism work and what are its computational limitations?*

The pipeline will:
1. Planner → decompose into sub-questions (e.g. self-attention math, multi-head attention, quadratic scaling, alternatives)
2. Researcher → answer each with Wikipedia-grounded synthesis
3. Critic → verify coverage (may request a revision pass)
4. Formatter → produce a titled report with sections, key takeaways, and limitations

---

## What I learned building this

- How `StateGraph` conditional edges enable feedback loops without ad-hoc logic
- Practical differences between model providers at the same task (GPT-4o-mini vs Llama 3)
- How `JsonOutputParser` with Pydantic schemas enforces structured output at the chain level
- Server-Sent Events as a lightweight alternative to WebSockets for one-directional streaming
- The value of a hard revision cap — without it, the graph can loop indefinitely on ambiguous queries

---

## Possible extensions

- Replace Wikipedia tool with Tavily or SerpAPI for real-time web search
- Add async LangGraph execution (`astream_events`) for true per-token streaming
- Persist reports to PostgreSQL and add a history view
- Containerise with Docker + deploy to Render or Fly.io

---

## License

MIT
