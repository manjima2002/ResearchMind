"""
ResearchMind – Flask application.

Routes
------
GET  /                    – main UI
POST /api/research        – run full pipeline, returns JSON
GET  /api/stream/<job_id> – SSE endpoint streaming agent steps
GET  /api/export/<job_id> – download final report as JSON file
GET  /api/models          – list available models
"""

from __future__ import annotations

import json
import logging
import uuid
from threading import Thread
from queue import Queue, Empty
from typing import Iterator

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from core.llm_factory import MODEL_LABELS
from core.pipeline import run_pipeline
from core.state import ResearchState

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

# In-memory job store: { job_id: ResearchState | None }
# None means the job is still running.
_jobs: dict[str, ResearchState | None] = {}
# Per-job SSE event queues for streaming step updates
_queues: dict[str, Queue] = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_job(job_id: str, query: str, model_name: str) -> None:
    """Background thread: run pipeline and populate job store + SSE queue."""
    q = _queues[job_id]

    def _emit(event: str, data: dict) -> None:
        q.put(json.dumps({"event": event, "data": data}))

    try:
        # Monkey-patch: we want to stream steps as they happen.
        # LangGraph executes synchronously here, so we use a callback
        # approach via the on_chain_end hook or simply emit after invoke.
        # For production streaming you'd use langgraph's astream_events.
        # Here we emit a "start" event and then stream the final state.
        _emit("start", {"message": "Pipeline started", "job_id": job_id})
        state = run_pipeline(query, model_name)
        _jobs[job_id] = state

        # Emit each recorded step
        for step in state.get("steps", []):
            _emit("step", step)

        if state.get("error"):
            _emit("error", {"message": state["error"]})

        _emit("done", {"job_id": job_id})

    except Exception as exc:
        logger.exception("[App] pipeline failed for job %s", job_id)
        _jobs[job_id] = {"error": str(exc)}   # type: ignore[assignment]
        _emit("error", {"message": str(exc)})
        _emit("done", {"job_id": job_id})
    finally:
        q.put(None)   # sentinel


def _sse_format(payload: str) -> str:
    return f"data: {payload}\n\n"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return render_template("index.html", models=MODEL_LABELS)


@app.get("/api/models")
def list_models():
    return jsonify(MODEL_LABELS)


@app.post("/api/research")
def start_research():
    """Start a research job and return a job_id for polling/streaming."""
    body = request.get_json(force=True, silent=True) or {}
    query: str = (body.get("query") or "").strip()
    model_name: str = body.get("model", "gpt-4o-mini")

    if not query:
        return jsonify({"error": "query is required"}), 400

    if model_name not in MODEL_LABELS:
        return jsonify({"error": f"Unknown model: {model_name}"}), 400

    job_id = str(uuid.uuid4())
    _jobs[job_id] = None
    _queues[job_id] = Queue()

    thread = Thread(target=_run_job, args=(job_id, query, model_name), daemon=True)
    thread.start()

    logger.info("[App] job %s started: %r (%s)", job_id, query, model_name)
    return jsonify({"job_id": job_id}), 202


@app.get("/api/stream/<job_id>")
def stream_job(job_id: str):
    """SSE endpoint – yields agent step events as they arrive."""
    if job_id not in _queues:
        return jsonify({"error": "Job not found"}), 404

    def _generate() -> Iterator[str]:
        q = _queues[job_id]
        while True:
            try:
                msg = q.get(timeout=60)
            except Empty:
                yield _sse_format(json.dumps({"event": "timeout"}))
                break
            if msg is None:
                break
            yield _sse_format(msg)

    return Response(
        stream_with_context(_generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # disable nginx buffering
        },
    )


@app.get("/api/result/<job_id>")
def get_result(job_id: str):
    """Return the completed job state as JSON."""
    if job_id not in _jobs:
        return jsonify({"error": "Job not found"}), 404

    state = _jobs[job_id]
    if state is None:
        return jsonify({"status": "running"}), 202

    if state.get("error") and not state.get("final_report"):
        return jsonify({"status": "error", "error": state["error"]}), 500

    return jsonify(
        {
            "status": "done",
            "query": state.get("query"),
            "model": state.get("model_name"),
            "sub_queries": state.get("sub_queries", []),
            "steps": state.get("steps", []),
            "critique": state.get("critique"),
            "report": json.loads(state["final_report"]) if state.get("final_report") else None,
        }
    )


@app.get("/api/export/<job_id>")
def export_report(job_id: str):
    """Download the final report as a .json file."""
    if job_id not in _jobs:
        return jsonify({"error": "Job not found"}), 404

    state = _jobs[job_id]
    if not state or not state.get("final_report"):
        return jsonify({"error": "Report not ready"}), 404

    filename = f"report_{job_id[:8]}.json"
    return Response(
        state["final_report"],
        mimetype="application/json",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True, port=5000, threaded=True)
