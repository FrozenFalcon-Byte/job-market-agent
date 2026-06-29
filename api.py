"""
Job Market Intelligence Agent — FastAPI server
Run: uvicorn api:app --reload
Docs: http://localhost:8000/docs
"""

import os
import re
import time
import logging
from typing import AsyncGenerator

os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")  # suppress ChromaDB telemetry warnings

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, AIMessage

from agent.graph import build_graph

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("agent")

app = FastAPI(
    title="Job Market Intelligence Agent",
    description=(
        "Agentic RAG system that answers job-market questions using:\n"
        "- **rag_search** — 785K LinkedIn job postings (2023-2024)\n"
        "- **web_search** — live DuckDuckGo results\n"
        "- **analyze_data** — pandas aggregations + Plotly charts"
    ),
    version="1.0.0",
)

_graph = None


def get_graph():
    global _graph
    if _graph is None:
        log.info("Building agent graph (first request)...")
        _graph = build_graph()
        log.info("Agent graph ready.")
    return _graph


# ── Request / Response models ─────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        description="Natural language job market question",
        examples=["What are the top skills for data engineers?"],
    )


class StepDetail(BaseModel):
    type: str = Field(description="'tool_call' | 'tool_result' | 'answer'")
    tool_name: str | None = Field(None, description="Tool invoked (tool_call steps only)")
    content: str = Field(description="Text content of this step")


class QueryResponse(BaseModel):
    question: str
    answer: str
    tools_used: list[str] = Field(description="Tools invoked during this query")
    chart_paths: list[str] = Field(description="Absolute paths to any generated HTML charts")
    steps: list[StepDetail] = Field(description="Full reasoning trace")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_html_paths(text: str) -> list[str]:
    return re.findall(r'/[^\s]+\.html', text)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "Job Market Intelligence Agent is running. Visit /docs for Swagger UI."}


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse, tags=["Agent"])
def query(req: QueryRequest):
    """
    Run the agent on a job market question.

    Returns the final answer, all tool calls made, and paths to any charts generated.
    Charts are also auto-opened in your default browser.
    """
    graph = get_graph()
    steps: list[StepDetail] = []
    tools_used: list[str] = []
    chart_paths: list[str] = []
    final_answer = ""
    t0 = time.time()

    log.info("┌─ NEW QUERY ───────────────────────────────")
    log.info("│  Q: %s", req.question)
    log.info("└───────────────────────────────────────────")

    try:
        prev_len = 0
        for chunk in graph.stream(
            {"messages": [HumanMessage(content=req.question)]},
            stream_mode="values",
            config={"recursion_limit": 10},
        ):
            all_msgs = chunk["messages"]
            new_msgs = all_msgs[prev_len:]
            prev_len = len(all_msgs)

            for msg in new_msgs:
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        tools_used.append(tc["name"])
                        args_preview = str(tc.get("args", {}))[:120]
                        log.info("  → TOOL CALL   [%s]  args: %s", tc["name"], args_preview)
                        steps.append(StepDetail(
                            type="tool_call",
                            tool_name=tc["name"],
                            content=str(tc.get("args", {})),
                        ))

                elif hasattr(msg, "type") and msg.type == "tool":
                    content = str(msg.content)
                    chart_paths.extend(_extract_html_paths(content))
                    preview = content[:200].replace("\n", " ")
                    log.info("  ← TOOL RESULT [%s]  %s%s",
                             getattr(msg, "name", "?"),
                             preview,
                             "..." if len(content) > 200 else "")
                    steps.append(StepDetail(
                        type="tool_result",
                        tool_name=getattr(msg, "name", None),
                        content=content[:2000],
                    ))

                elif isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
                    final_answer = msg.content
                    chart_paths.extend(_extract_html_paths(final_answer))
                    log.info("  ✓ FINAL ANSWER  (%d chars)", len(final_answer))
                    steps.append(StepDetail(
                        type="answer",
                        content=final_answer,
                    ))

    except Exception as e:
        log.error("  ✗ AGENT ERROR: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

    elapsed = time.time() - t0
    log.info("  Done in %.2fs | tools=%s | charts=%d",
             elapsed, tools_used, len(chart_paths))

    return QueryResponse(
        question=req.question,
        answer=final_answer,
        tools_used=list(dict.fromkeys(tools_used)),  # deduplicated, order-preserved
        chart_paths=list(dict.fromkeys(chart_paths)),
        steps=steps,
    )


@app.post("/query/stream", tags=["Agent"])
def query_stream(req: QueryRequest):
    """
    Stream the agent's reasoning in real-time as Server-Sent Events (SSE).

    Each event is a JSON line with fields: `event` (tool_call | tool_result | answer | done)
    and `data` (string payload).

    Useful for watching the agent think step-by-step without waiting for the full response.
    """
    import json

    graph = get_graph()

    def generate():
        t0 = time.time()
        log.info("┌─ STREAM QUERY ────────────────────────────")
        log.info("│  Q: %s", req.question)
        log.info("└───────────────────────────────────────────")
        try:
            prev_len = 0
            for chunk in graph.stream(
                {"messages": [HumanMessage(content=req.question)]},
                stream_mode="values",
                config={"recursion_limit": 10},
            ):
                all_msgs = chunk["messages"]
                new_msgs = all_msgs[prev_len:]
                prev_len = len(all_msgs)

                for msg in new_msgs:
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        for tc in msg.tool_calls:
                            log.info("  → TOOL CALL   [%s]  args: %s",
                                     tc["name"], str(tc.get("args", {}))[:120])
                            payload = json.dumps({"event": "tool_call", "data": f"[→ {tc['name']}] {tc.get('args', {})}"})
                            yield f"data: {payload}\n\n"

                    elif hasattr(msg, "type") and msg.type == "tool":
                        content = str(msg.content)
                        preview = content[:500] + ("..." if len(content) > 500 else "")
                        log.info("  ← TOOL RESULT [%s]  %s",
                                 getattr(msg, "name", "?"), content[:200].replace("\n", " "))
                        payload = json.dumps({"event": "tool_result", "data": preview})
                        yield f"data: {payload}\n\n"

                    elif isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
                        log.info("  ✓ FINAL ANSWER  (%d chars)", len(msg.content))
                        payload = json.dumps({"event": "answer", "data": msg.content})
                        yield f"data: {payload}\n\n"

            elapsed = time.time() - t0
            log.info("  Stream done in %.2fs", elapsed)
            yield f"data: {json.dumps({'event': 'done', 'data': ''})}\n\n"

        except Exception as e:
            log.error("  ✗ STREAM ERROR: %s", e)
            payload = json.dumps({"event": "error", "data": str(e)})
            yield f"data: {payload}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/tools", tags=["Info"])
def list_tools():
    """List all tools available to the agent."""
    return {
        "tools": [
            {
                "name": "rag_search",
                "description": "Semantic search over ~30K embedded LinkedIn job postings (2023-2024). Use for specific skills, titles, companies, salaries.",
            },
            {
                "name": "web_search",
                "description": "Live DuckDuckGo search for current job market trends and news.",
            },
            {
                "name": "analyze_data",
                "description": (
                    "Runs pandas aggregations on the full 785K-row dataset and generates an interactive Plotly chart. "
                    "Supports: skill demand, salary distributions, location breakdown, posting trends over time, remote vs on-site."
                ),
            },
        ]
    }
