# =============================================================================
# PROCESS STEP 04 of 11 - Persistent memory store, chunk index & adaptive weights
# =============================================================================
"""
Persistent Self-Learning Memory Store & Chunk Index (SQLite)
for THE ULTIMATE CHATBOT DASHBOARD (Gen 3 Self-Healing Edition).

Stores:
1. Synaptic Memories (verified Q&A + user corrective teachings)
2. Learned Query Rewrites (high-uplift query expansions)
3. Healing & Enhancement Telemetry (per-turn metrics)
4. Adaptive RRF Weights (dense_weight, bm25_weight)
5. Indexed File Manifest & Parent-Child Chunks (for instant startup)
"""

import json
import os
import re
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple


def _tokenize_for_recall(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", (text or "").lower())


def _char_trigrams(text: str) -> set:
    cleaned = re.sub(r"\s+", " ", (text or "").lower().strip())
    if len(cleaned) < 3:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + 3] for i in range(len(cleaned) - 2)}


def compute_query_similarity(q1: str, q2: str) -> float:
    """Blended token-Jaccard + char-trigram Dice similarity (0.0 to 1.0)."""
    t1, t2 = set(_tokenize_for_recall(q1)), set(_tokenize_for_recall(q2))
    g1, g2 = _char_trigrams(q1), _char_trigrams(q2)

    tok_sim = (len(t1 & t2) / len(t1 | t2)) if (t1 and t2) else 0.0
    tri_sim = ((2.0 * len(g1 & g2)) / (len(g1) + len(g2))) if (g1 and g2) else 0.0
    return round(0.55 * tok_sim + 0.45 * tri_sim, 4)


class SelfLearningMemoryStore:
    """Thread-safe SQLite store for Gen 3 memory, telemetry, and indexed chunks."""

    def __init__(self, db_path: str):
        self.db_path = os.path.abspath(db_path)
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;

                CREATE TABLE IF NOT EXISTS synaptic_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_text TEXT NOT NULL,
                    optimized_query TEXT DEFAULT '',
                    learned_note TEXT DEFAULT '',
                    answer_summary TEXT NOT NULL,
                    source_refs_json TEXT DEFAULT '[]',
                    groundedness_score REAL DEFAULT 0.0,
                    retrieval_score REAL DEFAULT 0.0,
                    enhancement_factor REAL DEFAULT 1.0,
                    feedback_status TEXT DEFAULT 'auto_verified',
                    hit_count INTEGER DEFAULT 1,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS learned_rewrites (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    original_query TEXT NOT NULL,
                    healed_queries_json TEXT NOT NULL,
                    domain_hint TEXT DEFAULT '',
                    score_before REAL DEFAULT 0.0,
                    score_after REAL DEFAULT 0.0,
                    uplift_delta REAL DEFAULT 0.0,
                    uses_count INTEGER DEFAULT 1,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS healing_telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_text TEXT NOT NULL,
                    baseline_score REAL DEFAULT 0.0,
                    initial_precision_score REAL DEFAULT 0.0,
                    final_precision_score REAL DEFAULT 0.0,
                    enhancement_factor REAL DEFAULT 1.0,
                    enhancement_delta REAL DEFAULT 0.0,
                    healing_triggered INTEGER DEFAULT 0,
                    critic_groundedness REAL DEFAULT 0.0,
                    critic_repaired INTEGER DEFAULT 0,
                    memory_recalled INTEGER DEFAULT 0,
                    latency_ms REAL DEFAULT 0.0,
                    timestamp REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS adaptive_weights (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    dense_weight REAL DEFAULT 1.0,
                    bm25_weight REAL DEFAULT 1.0,
                    total_updates INTEGER DEFAULT 0,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS indexed_files (
                    source_path TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    file_mtime REAL NOT NULL,
                    file_size INTEGER NOT NULL,
                    chunk_count INTEGER DEFAULT 0,
                    parent_count INTEGER DEFAULT 0,
                    indexed_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS indexed_chunks (
                    child_id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    page_num INTEGER NOT NULL,
                    parent_id TEXT NOT NULL,
                    parent_text TEXT NOT NULL,
                    child_text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_source ON indexed_chunks(source_path);
                CREATE INDEX IF NOT EXISTS idx_chunks_parent ON indexed_chunks(parent_id);
                """
            )
            cur = conn.execute("SELECT COUNT(*) FROM adaptive_weights WHERE id = 1")
            if cur.fetchone()[0] == 0:
                conn.execute(
                    "INSERT INTO adaptive_weights (id, dense_weight, bm25_weight, total_updates, updated_at) VALUES (1, 1.0, 1.0, 0, ?)",
                    (time.time(),),
                )

    # ---------------------------------------------------------
    # INDEXED FILE & CHUNK PERSISTENCE
    # ---------------------------------------------------------
    def get_indexed_file_manifest(self) -> Dict[str, Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM indexed_files ORDER BY category, display_name").fetchall()
            return {r["source_path"]: dict(r) for r in rows}

    def replace_file_chunks(
        self,
        source_path: str,
        display_name: str,
        category: str,
        file_mtime: float,
        file_size: int,
        chunks: List[Dict[str, Any]],
    ) -> None:
        parent_ids = {c["parent_id"] for c in chunks}
        with self._connect() as conn:
            conn.execute("DELETE FROM indexed_chunks WHERE source_path = ?", (source_path,))
            conn.executemany(
                """
                INSERT INTO indexed_chunks (
                    child_id, source_path, display_name, category,
                    page_num, parent_id, parent_text, child_text, embedding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["child_id"],
                        source_path,
                        display_name,
                        category,
                        int(c["page"]),
                        c["parent_id"],
                        c["parent_text"],
                        c["child_text"],
                        json.dumps(c["embedding"]),
                    )
                    for c in chunks
                ],
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO indexed_files (
                    source_path, display_name, category, file_mtime,
                    file_size, chunk_count, parent_count, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_path,
                    display_name,
                    category,
                    float(file_mtime),
                    int(file_size),
                    len(chunks),
                    len(parent_ids),
                    time.time(),
                ),
            )

    def remove_missing_files(self, valid_paths: set) -> None:
        with self._connect() as conn:
            existing = [r[0] for r in conn.execute("SELECT source_path FROM indexed_files").fetchall()]
            for p in existing:
                if p not in valid_paths:
                    conn.execute("DELETE FROM indexed_chunks WHERE source_path = ?", (p,))
                    conn.execute("DELETE FROM indexed_files WHERE source_path = ?", (p,))

    def load_all_chunks(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM indexed_chunks").fetchall()
            out = []
            for r in rows:
                out.append(
                    {
                        "child_id": r["child_id"],
                        "source_path": r["source_path"],
                        "source": r["display_name"],
                        "category": r["category"],
                        "page": int(r["page_num"]),
                        "parent_id": r["parent_id"],
                        "parent_text": r["parent_text"],
                        "child_text": r["child_text"],
                        "embedding": json.loads(r["embedding_json"]),
                    }
                )
            return out

    # ---------------------------------------------------------
    # ADAPTIVE HYBRID WEIGHT LEARNING
    # ---------------------------------------------------------
    def get_adaptive_weights(self) -> Tuple[float, float, int]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT dense_weight, bm25_weight, total_updates FROM adaptive_weights WHERE id = 1"
            ).fetchone()
            if row:
                return float(row["dense_weight"]), float(row["bm25_weight"]), int(row["total_updates"])
        return 1.0, 1.0, 0

    def update_adaptive_weights(self, dense_avg: float, bm25_avg: float, verified_success: bool) -> Tuple[float, float]:
        dense_w, bm25_w, updates = self.get_adaptive_weights()
        step = 0.06 if verified_success else 0.02
        if bm25_avg > dense_avg + 8.0:
            bm25_w = min(1.6, bm25_w + step)
            dense_w = max(0.7, dense_w - step * 0.4)
        elif dense_avg > bm25_avg + 8.0:
            dense_w = min(1.6, dense_w + step)
            bm25_w = max(0.7, bm25_w - step * 0.4)

        dense_w = round(dense_w, 3)
        bm25_w = round(bm25_w, 3)
        with self._connect() as conn:
            conn.execute(
                "UPDATE adaptive_weights SET dense_weight = ?, bm25_weight = ?, total_updates = ?, updated_at = ? WHERE id = 1",
                (dense_w, bm25_w, updates + 1, time.time()),
            )
        return dense_w, bm25_w

    # ---------------------------------------------------------
    # SYNAPTIC MEMORY STORAGE & RECALL
    # ---------------------------------------------------------
    def save_synaptic_memory(
        self,
        query_text: str,
        answer_summary: str,
        optimized_query: str = "",
        learned_note: str = "",
        source_refs: Optional[List[str]] = None,
        groundedness_score: float = 0.0,
        retrieval_score: float = 0.0,
        enhancement_factor: float = 1.0,
        feedback_status: str = "auto_verified",
    ) -> int:
        now = time.time()
        clean_summary = (answer_summary or "").strip()[:1600]
        refs_json = json.dumps(source_refs or [])

        existing = self.recall_relevant_memories(query_text, min_similarity=0.84, limit=1)
        if existing:
            mem_id = existing[0]["id"]
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE synaptic_memories
                    SET optimized_query = CASE WHEN ? != '' THEN ? ELSE optimized_query END,
                        learned_note = CASE WHEN ? != '' THEN ? ELSE learned_note END,
                        answer_summary = ?,
                        source_refs_json = ?,
                        groundedness_score = MAX(groundedness_score, ?),
                        retrieval_score = MAX(retrieval_score, ?),
                        enhancement_factor = MAX(enhancement_factor, ?),
                        feedback_status = CASE WHEN ? IN ('user_verified', 'user_corrected') THEN ? ELSE feedback_status END,
                        hit_count = hit_count + 1,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        optimized_query,
                        optimized_query,
                        learned_note,
                        learned_note,
                        clean_summary,
                        refs_json,
                        groundedness_score,
                        retrieval_score,
                        enhancement_factor,
                        feedback_status,
                        feedback_status,
                        now,
                        mem_id,
                    ),
                )
            return mem_id

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO synaptic_memories (
                    query_text, optimized_query, learned_note, answer_summary,
                    source_refs_json, groundedness_score, retrieval_score,
                    enhancement_factor, feedback_status, hit_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    query_text.strip(),
                    optimized_query.strip(),
                    learned_note.strip(),
                    clean_summary,
                    refs_json,
                    groundedness_score,
                    retrieval_score,
                    enhancement_factor,
                    feedback_status,
                    now,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def recall_relevant_memories(
        self, query_text: str, min_similarity: float = 0.42, limit: int = 2
    ) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM synaptic_memories ORDER BY updated_at DESC LIMIT 200"
            ).fetchall()

        scored = []
        for r in rows:
            sim_q = compute_query_similarity(query_text, r["query_text"])
            sim_opt = compute_query_similarity(query_text, r["optimized_query"]) if r["optimized_query"] else 0.0
            best_sim = max(sim_q, sim_opt)
            if best_sim >= min_similarity:
                d = dict(r)
                d["recall_similarity"] = round(best_sim * 100.0, 1)
                d["source_refs"] = json.loads(d.get("source_refs_json") or "[]")
                scored.append(d)

        scored.sort(
            key=lambda x: (
                x["recall_similarity"] * (1.15 if x["feedback_status"].startswith("user_") else 1.0)
            ),
            reverse=True,
        )
        return scored[:limit]

    # ---------------------------------------------------------
    # LEARNED REWRITE MEMORY
    # ---------------------------------------------------------
    def save_learned_rewrite(
        self,
        original_query: str,
        healed_queries: List[str],
        domain_hint: str = "",
        score_before: float = 0.0,
        score_after: float = 0.0,
    ) -> None:
        if not healed_queries:
            return
        uplift = round(score_after - score_before, 2)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM learned_rewrites WHERE lower(original_query) = lower(?)",
                (original_query.strip(),),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE learned_rewrites
                    SET healed_queries_json = ?, score_before = ?, score_after = ?,
                        uplift_delta = MAX(uplift_delta, ?), uses_count = uses_count + 1
                    WHERE id = ?
                    """,
                    (json.dumps(healed_queries), score_before, score_after, uplift, existing["id"]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO learned_rewrites (
                        original_query, healed_queries_json, domain_hint,
                        score_before, score_after, uplift_delta, uses_count, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        original_query.strip(),
                        json.dumps(healed_queries),
                        domain_hint,
                        score_before,
                        score_after,
                        uplift,
                        time.time(),
                    ),
                )

    def find_learned_rewrite(self, query_text: str, min_similarity: float = 0.55) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM learned_rewrites ORDER BY uplift_delta DESC, uses_count DESC LIMIT 100"
            ).fetchall()

        best = None
        best_sim = 0.0
        for r in rows:
            sim = compute_query_similarity(query_text, r["original_query"])
            if sim >= min_similarity and sim > best_sim:
                best_sim = sim
                d = dict(r)
                d["healed_queries"] = json.loads(d["healed_queries_json"])
                d["similarity"] = round(sim * 100.0, 1)
                best = d
        return best

    # ---------------------------------------------------------
    # TELEMETRY & DASHBOARD STATS
    # ---------------------------------------------------------
    def log_turn_telemetry(
        self,
        query_text: str,
        baseline_score: float,
        initial_precision_score: float,
        final_precision_score: float,
        enhancement_factor: float,
        enhancement_delta: float,
        healing_triggered: bool,
        critic_groundedness: float,
        critic_repaired: bool,
        memory_recalled: bool,
        latency_ms: float,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO healing_telemetry (
                    query_text, baseline_score, initial_precision_score, final_precision_score,
                    enhancement_factor, enhancement_delta, healing_triggered,
                    critic_groundedness, critic_repaired, memory_recalled, latency_ms, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    query_text[:300],
                    baseline_score,
                    initial_precision_score,
                    final_precision_score,
                    enhancement_factor,
                    enhancement_delta,
                    1 if healing_triggered else 0,
                    critic_groundedness,
                    1 if critic_repaired else 0,
                    1 if memory_recalled else 0,
                    latency_ms,
                    time.time(),
                ),
            )

    def get_dashboard_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            mem_count = conn.execute("SELECT COUNT(*) FROM synaptic_memories").fetchone()[0]
            rw_count = conn.execute("SELECT COUNT(*) FROM learned_rewrites").fetchone()[0]
            tele = conn.execute(
                """
                SELECT COUNT(*) as turns,
                       COALESCE(SUM(healing_triggered), 0) as heals,
                       COALESCE(SUM(critic_repaired), 0) as repairs,
                       COALESCE(AVG(enhancement_factor), 1.0) as avg_enh,
                       COALESCE(AVG(critic_groundedness), 0.0) as avg_ground
                FROM healing_telemetry
                """
            ).fetchone()
            dense_w, bm25_w, weight_updates = self.get_adaptive_weights()

            return {
                "total_memories": int(mem_count),
                "total_rewrites": int(rw_count),
                "total_turns": int(tele["turns"] or 0),
                "total_heals": int(tele["heals"] or 0),
                "total_repairs": int(tele["repairs"] or 0),
                "avg_enhancement_factor": round(float(tele["avg_enh"] or 1.0), 2),
                "avg_groundedness": round(float(tele["avg_ground"] or 0.0), 1),
                "dense_weight": dense_w,
                "bm25_weight": bm25_w,
                "weight_updates": weight_updates,
            }

    def list_memories(self, limit: int = 40) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM synaptic_memories ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["source_refs"] = json.loads(d.get("source_refs_json") or "[]")
                out.append(d)
            return out

    def clear_memories(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM synaptic_memories")
            conn.execute("DELETE FROM learned_rewrites")
            conn.execute("DELETE FROM healing_telemetry")
            conn.execute(
                "UPDATE adaptive_weights SET dense_weight = 1.0, bm25_weight = 1.0, total_updates = 0, updated_at = ? WHERE id = 1",
                (time.time(),),
            )
