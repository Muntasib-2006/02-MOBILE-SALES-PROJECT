# =============================================================================
# PROCESS STEP 07 of 11 - Flask server, REST API & SSE streaming (Mobile Sales)
# =============================================================================
"""
Mobile Sales Dashboard Server (Analytics + Dashboard Assistant)
==============================================================
Serves the 2-Tab Mobile Sales Analytics & Dashboard Assistant UI
and exposes REST + SSE streaming endpoints for auto-indexed retrieval,
Ollama/Gemini inference, saved answers, and answer checking.

Run:
    py "7. rag_server.py"
Then open:
    http://127.0.0.1:8503
"""

import importlib.util
import json
import os
import sys
import time
from typing import Any, Dict

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context  # noqa: E402
from flask_cors import CORS  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# -----------------------------------------------------------------------------
# Numbered-module loader
# -----------------------------------------------------------------------------
# Files in this folder are kept in strict ascending process order
# ("4. memory_store.py", "5. retrieval_engine.py", "6. self_healing_core.py").
# Python cannot import a module whose name starts with a digit, so each numbered
# file is executed from its path and registered under its plain module name
# before the normal imports below run.
NUMBERED_MODULES = {
    "memory_store": "4. memory_store.py",
    "retrieval_engine": "5. retrieval_engine.py",
    "self_healing_core": "6. self_healing_core.py",
}


def _load_numbered(module_name: str) -> None:
    path = os.path.join(BASE_DIR, NUMBERED_MODULES[module_name])
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load numbered module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)


for _module_name in NUMBERED_MODULES:
    _load_numbered(_module_name)

from memory_store import SelfLearningMemoryStore  # noqa: E402
from retrieval_engine import (  # noqa: E402
    MobileSalesRetrievalEngine,
    detect_local_ollama_models,
    is_ollama_online,
)
from self_healing_core import (  # noqa: E402
    build_self_healing_context_and_prompt,
    call_llm_sync,
    compute_heuristic_groundedness,
    run_llm_faithfulness_critic,
    run_self_healing_retrieval_pipeline,
    stream_llm_generator,
)

PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
MEMORY_DB_PATH = os.path.join(BASE_DIR, "9. rag_memory.db")
UPLOADS_DIR = os.path.join(BASE_DIR, "10. uploads")
DASHBOARD_HTML = "2. Mobile_Sales_RAG_Dashboard.html"

TARGET_OLLAMA_MODELS = [
    "qwen2.5:3b",
    "qwen3:4b",
    "qwen3:8b",
    "deepseek-r1:8b",
    "qwen3-vl:4b",
    "qwen3-vl:8b",
]

app = Flask(__name__, static_folder=BASE_DIR)
CORS(app)

memory_store = SelfLearningMemoryStore(MEMORY_DB_PATH)
retrieval_engine = MobileSalesRetrievalEngine(
    project_root=PROJECT_ROOT,
    memory_store=memory_store,
    uploads_dir=UPLOADS_DIR,
)


def _sse_event(event_name: str, payload: Dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _as_int(value: Any, default: int) -> int:
    """Parse an int defensively so malformed client input cannot 500 the API."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float) -> float:
    """Parse a float defensively so malformed client input cannot 500 the API."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@app.route("/")
def serve_dashboard():
    return send_from_directory(BASE_DIR, DASHBOARD_HTML)


@app.route("/api/health", methods=["GET"])
def api_health():
    online = is_ollama_online(timeout=1.5)
    installed = detect_local_ollama_models(timeout=3.0) if online else []
    installed_names = [m["name"] for m in installed]
    sources = retrieval_engine.get_sources_summary()
    stats = memory_store.get_dashboard_stats()
    return jsonify(
        {
            "ok": True,
            "ollama_online": online,
            "installed_models": installed,
            "target_models": [
                {"name": name, "installed": any(n == name or n.startswith(name) for n in installed_names)}
                for name in TARGET_OLLAMA_MODELS
            ],
            "total_files": len(sources),
            "total_chunks": retrieval_engine.total_chunks(),
            "memory_stats": stats,
        }
    )


@app.route("/api/sources", methods=["GET"])
def api_sources():
    sources = retrieval_engine.get_sources_summary()
    return jsonify(
        {
            "ok": True,
            "total_files": len(sources),
            "total_chunks": retrieval_engine.total_chunks(),
            "sources": sources,
        }
    )


@app.route("/api/reindex", methods=["POST"])
def api_reindex():
    data = request.get_json(silent=True) or {}
    force = bool(data.get("force", True))
    summary = retrieval_engine.auto_index_project(force=force)
    return jsonify(
        {
            "ok": True,
            "total_files": summary["total_files"],
            "total_chunks": summary["total_chunks"],
            "summary": summary,
            "sources": retrieval_engine.get_sources_summary(),
        }
    )


@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No file field provided."}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"ok": False, "error": "Empty filename."}), 400
    raw = f.read()
    res = retrieval_engine.index_uploaded_bytes(f.filename, raw)
    return jsonify(
        {
            "ok": True,
            "filename": res["filename"],
            "total_files": res["total_files"],
            "total_chunks": res["total_chunks"],
            "sources": retrieval_engine.get_sources_summary(),
        }
    )


@app.route("/api/memories", methods=["GET", "DELETE"])
def api_memories():
    if request.method == "DELETE":
        memory_store.clear_memories()
        return jsonify({"ok": True, "memory_stats": memory_store.get_dashboard_stats(), "memories": []})
    return jsonify(
        {
            "ok": True,
            "memory_stats": memory_store.get_dashboard_stats(),
            "memories": memory_store.list_memories(limit=40),
        }
    )


@app.route("/api/verify", methods=["POST"])
def api_verify():
    data = request.get_json(silent=True) or {}
    query_text = str(data.get("query", "")).strip()
    answer_text = str(data.get("answer", "")).strip()
    if not query_text or not answer_text:
        return jsonify({"ok": False, "error": "Query and answer required."}), 400

    memory_store.save_synaptic_memory(
        query_text=query_text,
        answer_summary=answer_text,
        optimized_query=str(data.get("optimized_query", "")),
        learned_note=str(data.get("learned_note", "User verified response in Studio.")),
        source_refs=data.get("source_refs") or [],
        groundedness_score=_as_float(data.get("groundedness", 90.0), 90.0),
        retrieval_score=_as_float(data.get("retrieval_score", 85.0), 85.0),
        enhancement_factor=_as_float(data.get("enhancement_factor", 1.0), 1.0),
        feedback_status=str(data.get("feedback_status", "user_verified")),
    )
    memory_store.update_adaptive_weights(
        dense_avg=_as_float(data.get("dense_avg", 60.0), 60.0),
        bm25_avg=_as_float(data.get("bm25_avg", 60.0), 60.0),
        verified_success=True,
    )
    return jsonify(
        {
            "ok": True,
            "memory_stats": memory_store.get_dashboard_stats(),
            "memories": memory_store.list_memories(limit=40),
        }
    )


@app.route("/api/chat", methods=["POST"])
def api_chat():
    payload = request.get_json(silent=True) or {}
    query = str(payload.get("query", "")).strip()
    if not query:
        return jsonify({"ok": False, "error": "Query is required."}), 400

    engine_mode = str(payload.get("engine_mode", "ollama")).lower()
    model_name = str(payload.get("model_name", "qwen2.5:3b")).strip()
    api_key_val = str(payload.get("api_key", "")).strip()
    top_k = max(2, min(10, _as_int(payload.get("top_k", 5), 5)))
    heal_threshold = _as_float(payload.get("heal_threshold", 55.0), 55.0)
    user_hint = str(payload.get("user_hint", "")).strip()
    force_heal = bool(payload.get("force_heal", False))
    enable_critic = bool(payload.get("enable_critic", True))
    cohort_context = payload.get("cohort_context")

    def generate():
        t_start = time.time()
        yield _sse_event("status", {"phase": "memory_and_retrieval", "label": "Recalling Synaptic Memory & Running Hybrid Search..."})

        active_slice_summary = ""
        if isinstance(cohort_context, dict) and cohort_context.get("enabled"):
            active_slice_summary = json.dumps(cohort_context, ensure_ascii=False)
        elif isinstance(cohort_context, str) and cohort_context.strip():
            active_slice_summary = cohort_context.strip()

        pipeline_out = run_self_healing_retrieval_pipeline(
            query=query,
            retrieval_engine=retrieval_engine,
            memory_store=memory_store,
            top_k=top_k,
            heal_threshold=heal_threshold,
            provider=engine_mode,
            model_name=model_name,
            api_key=api_key_val,
            user_hint=user_hint,
            force_heal=force_heal,
        )

        serialized_chunks = []
        for r in pipeline_out["top_results"]:
            it = r["item"]
            serialized_chunks.append(
                {
                    "source": it["source"],
                    "category": it.get("category", "Project"),
                    "page": it["page"],
                    "score": r["score"],
                    "dense_score": r["dense_score"],
                    "bm25_score": r["bm25_score"],
                    "rrf_score": r["rrf_score"],
                    "chunk_delta": r["chunk_delta"],
                    "child_clue": r["child_clue"][0][:260] if r.get("child_clue") else "",
                    "parent_text": it["parent_text"],
                }
            )

        yield _sse_event(
            "retrieval",
            {
                "telemetry": pipeline_out["telemetry"],
                "initial_top_score": pipeline_out["initial_top_score"],
                "initial_avg_score": pipeline_out["initial_avg_score"],
                "healing_triggered": pipeline_out["healing_triggered"],
                "healing_reason": pipeline_out["healing_reason"],
                "healed_queries": pipeline_out["healed_queries"],
                "healer_source": pipeline_out["healer_source"],
                "healing_uplift_delta": pipeline_out["healing_uplift_delta"],
                "recalled_memories": pipeline_out["recalled_memories"],
                "learned_rewrite_used": pipeline_out["learned_rewrite_used"],
                "dense_weight": pipeline_out["dense_weight"],
                "bm25_weight": pipeline_out["bm25_weight"],
                "latency_ms": pipeline_out["latency_ms"],
                "chunks": serialized_chunks,
            },
        )

        system_instruction, full_prompt, citations, source_refs = build_self_healing_context_and_prompt(
            query=query,
            pipeline_out=pipeline_out,
            user_correction_hint=user_hint,
            active_slice_summary=active_slice_summary,
        )

        yield _sse_event("status", {"phase": "generating", "label": f"Synthesizing Grounded Response ({model_name})..."})

        draft_tokens = []
        for tok in stream_llm_generator(
            full_prompt=full_prompt,
            system_instruction=system_instruction,
            provider=engine_mode,
            model_name=model_name,
            api_key=api_key_val,
            top_results=pipeline_out["top_results"],
            query=query,
            active_slice_summary=active_slice_summary,
        ):
            draft_tokens.append(tok)
            yield _sse_event("token", {"text": tok})

        draft_answer = "".join(draft_tokens).strip()

        # Loop #2: Faithfulness Critic & Auto-Repair
        yield _sse_event("status", {"phase": "critic", "label": "Running Groundedness & Safety Critic Audit..."})
        h_score, h_findings = compute_heuristic_groundedness(
            draft_answer, pipeline_out["top_results"], query=query
        )
        llm_critic = None
        # Full LLM fact-check only on Gemini. Running it (plus a repair rewrite)
        # through Ollama on CPU adds minutes of silent waiting after the answer
        # already streamed, so local mode uses the instant heuristic critic.
        if enable_critic and engine_mode == "gemini" and not draft_answer.startswith("âš ï¸"):
            llm_critic = run_llm_faithfulness_critic(
                query=query,
                answer_text=draft_answer,
                retrieved_results=pipeline_out["top_results"],
                provider=engine_mode,
                model_name=model_name,
                api_key=api_key_val,
            )

        final_groundedness = h_score
        critic_notes = list(h_findings)
        llm_issue = ""
        needs_repair = False
        if llm_critic:
            final_groundedness = round((0.55 * h_score) + (0.45 * llm_critic["llm_groundedness"]), 1)
            llm_issue = f"LLM Critic ({llm_critic['llm_groundedness']}%): {llm_critic['issue']}"
            if llm_critic["needs_repair"]:
                needs_repair = True
        if h_score < 72.0:
            needs_repair = True

        repaired = False
        final_answer = draft_answer
        if (
            enable_critic
            and needs_repair
            and engine_mode == "gemini"
            and pipeline_out["top_results"]
            and not draft_answer.startswith("âš ï¸")
        ):
            yield _sse_event("status", {"phase": "repair", "label": "Critic Flagged Gaps â€” Executing Autonomous Self-Repair..."})
            repair_prompt = (
                "CRITIC AUDIT DETECTED GAPS IN YOUR DRAFT:\n- "
                + "\n- ".join(critic_notes + ([llm_issue] if llm_issue else []))
                + "\n\nRewrite and repair the answer so EVERY metric, ID, caveat (including unscored satisfaction counts if applicable), "
                + "and `[Source: filename, Page: X]` citation is strictly verified against the grounded context.\n\n"
                + f"Original Question: {query}\n\nPrevious Draft:\n{draft_answer[:2200]}\n\nRepaired Answer:"
            )
            rep_txt, rep_err = call_llm_sync(
                prompt=repair_prompt,
                system_instruction=system_instruction,
                provider=engine_mode,
                model_name=model_name,
                api_key=api_key_val,
                max_tokens=1600,
                temperature=0.15,
            )
            if not rep_err and rep_txt and len(rep_txt) > 40:
                final_answer = rep_txt
                repaired = True
                yield _sse_event("replace", {"text": final_answer})
                h_score2, h_findings2 = compute_heuristic_groundedness(
                    final_answer, pipeline_out["top_results"], query=query
                )
                final_groundedness = max(final_groundedness, h_score2)
                critic_notes = h_findings2 + ["Autonomous Critic Self-Repair applied."]

        total_latency_ms = round((time.time() - t_start) * 1000.0, 1)
        memory_store.log_turn_telemetry(
            query_text=query,
            baseline_score=pipeline_out["telemetry"]["baseline_avg_score"],
            initial_precision_score=pipeline_out["initial_avg_score"],
            final_precision_score=pipeline_out["telemetry"]["final_avg_score"],
            enhancement_factor=pipeline_out["telemetry"]["enhancement_factor"],
            enhancement_delta=pipeline_out["telemetry"]["enhancement_delta"],
            healing_triggered=pipeline_out["healing_triggered"],
            critic_groundedness=final_groundedness,
            critic_repaired=repaired,
            memory_recalled=bool(pipeline_out["recalled_memories"]),
            latency_ms=total_latency_ms,
        )

        auto_saved = False
        if final_groundedness >= 80.0 and pipeline_out["telemetry"]["final_avg_score"] >= 52.0:
            memory_store.save_synaptic_memory(
                query_text=query,
                answer_summary=final_answer,
                optimized_query="; ".join(pipeline_out["healed_queries"]) if pipeline_out["healed_queries"] else "",
                learned_note=user_hint,
                source_refs=source_refs,
                groundedness_score=final_groundedness,
                retrieval_score=pipeline_out["telemetry"]["final_avg_score"],
                enhancement_factor=pipeline_out["telemetry"]["enhancement_factor"],
                feedback_status="user_corrected" if user_hint else "auto_verified",
            )
            memory_store.update_adaptive_weights(
                dense_avg=pipeline_out["telemetry"]["dense_top_avg"],
                bm25_avg=pipeline_out["telemetry"]["bm25_top_avg"],
                verified_success=False,
            )
            auto_saved = True

        yield _sse_event(
            "critic",
            {
                "groundedness": final_groundedness,
                "findings": critic_notes,
                "llm_issue": llm_issue,
                "repaired": repaired,
                "auto_saved": auto_saved,
                "citations": citations,
                "source_refs": source_refs,
                "memory_stats": memory_store.get_dashboard_stats(),
                "total_latency_ms": total_latency_ms,
            },
        )
        yield _sse_event("done", {"ok": True})

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8505"))
    print(f"Auto-indexed {len(retrieval_engine.get_sources_summary())} files ({retrieval_engine.total_chunks()} chunks) from: {PROJECT_ROOT}")
    print(f"MOBILE SALES STUDIO (UI ADVANCED) running at: http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
