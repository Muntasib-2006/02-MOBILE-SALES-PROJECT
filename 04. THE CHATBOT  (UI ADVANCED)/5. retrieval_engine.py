# =============================================================================
# PROCESS STEP 05 of 11 - Auto-indexing + hybrid retrieval + Stage-2 re-ranking (Mobile Sales)
# =============================================================================
"""
Auto-Indexing Parent-Child + Adaptive Hybrid RRF + Stage-2 Re-Ranking Engine
for THE ULTIMATE CHATBOT DASHBOARD (Mobile Sales Edition).

Automatically scans and ingests all valid data, analytical models, scripts,
blueprints, and PDFs inside `02. MOBILE SALES PROJECT`, AND computes exact
domain-level analytical summaries from the CSVs so both quantitative KPI
queries and individual Transaction_ID / customer lookups are answered with
precision.
"""

import csv
import hashlib
import json
import math
import os
import re
import threading
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from memory_store import SelfLearningMemoryStore

try:
    from pypdf import PdfReader
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False

EMBED_DIM = 1024
OLLAMA_BASE_URL = "http://127.0.0.1:11434"

# Files/folders to skip during auto-indexing
SKIP_DIR_NAMES = {".git", "__pycache__", "RAG_Chatbot_Dashboard", "charts", ".ipynb_checkpoints"}
VALID_EXTENSIONS = {".csv", ".md", ".txt", ".json", ".py", ".pdf", ".html"}


def is_ollama_online(timeout: float = 1.5) -> bool:
    """Non-blocking proxy-bypassed ping to check local Ollama daemon."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{OLLAMA_BASE_URL}/api/version", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def detect_local_ollama_models(timeout: float = 3.0) -> List[Dict[str, Any]]:
    """Return installed Ollama models with size metadata."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{OLLAMA_BASE_URL}/api/tags", timeout=timeout) as resp:
            if resp.status != 200:
                return []
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            models = []
            for m in data.get("models", []):
                name = m.get("name", "")
                low = name.lower()
                if name and not any(bad in low for bad in ["embed", "bge-", "rerank"]):
                    size_gb = round(float(m.get("size", 0)) / (1024 ** 3), 2)
                    models.append({"name": name, "size_gb": size_gb})
            return models
    except Exception:
        return []


def tokenize_text(text: str) -> List[str]:
    """Tokenize into lowercase alphanumeric/hyphenated identifiers for BM25."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", (text or "").lower())


def compute_local_hash_embedding(text: str, dim: int = EMBED_DIM) -> List[float]:
    """
    Deterministic 1024-d dense vector using signed word + bigram + char-trigram hashing.
    Zero external dependency and instant offline cosine similarity.
    """
    vec = [0.0] * dim
    low = (text or "").lower().strip()
    if not low:
        vec[0] = 1.0
        return vec

    words = tokenize_text(low)
    features: List[Tuple[str, float]] = []
    for w in words:
        features.append(("w:" + w, 2.0))
    for i in range(len(words) - 1):
        features.append(("b:" + words[i] + "_" + words[i + 1], 1.5))
    cleaned = re.sub(r"\s+", " ", low)
    for i in range(max(0, len(cleaned) - 2)):
        features.append(("c:" + cleaned[i : i + 3], 0.6))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h_int = int.from_bytes(digest, "little")
        idx = h_int % dim
        sign = 1.0 if ((h_int >> 16) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 5) for v in vec]


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    return sum(a * b for a, b in zip(v1, v2))


class PureOkapiBM25:
    """Self-contained Okapi BM25 lexical search engine."""

    def __init__(self, corpus: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_lengths = [len(doc) for doc in corpus]
        self.avg_doc_length = sum(self.doc_lengths) / (self.corpus_size or 1)
        self.doc_freqs: List[Dict[str, int]] = []
        self.idf: Dict[str, float] = {}
        self._initialize(corpus)

    def _initialize(self, corpus: List[List[str]]) -> None:
        df: Dict[str, int] = {}
        for doc in corpus:
            freq: Dict[str, int] = {}
            for word in doc:
                freq[word] = freq.get(word, 0) + 1
            self.doc_freqs.append(freq)
            for word in freq:
                df[word] = df.get(word, 0) + 1
        for word, freq in df.items():
            self.idf[word] = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)

    def get_scores(self, query: List[str]) -> List[float]:
        scores = [0.0] * self.corpus_size
        for q in query:
            if q not in self.idf:
                continue
            q_idf = self.idf[q]
            for idx, f_dict in enumerate(self.doc_freqs):
                f = f_dict.get(q, 0)
                if f > 0:
                    denom = f + self.k1 * (
                        1 - self.b + self.b * (self.doc_lengths[idx] / (self.avg_doc_length or 1.0))
                    )
                    scores[idx] += q_idf * ((f * (self.k1 + 1)) / denom)
        return scores


# ---------------------------------------------------------
# MOBILE SALES ANALYTICAL FACT-SHEET BUILDER + MULTI-FORMAT EXTRACTOR
# ---------------------------------------------------------
def _safe_float(val: Any) -> Optional[float]:
    if val is None or str(val).strip() == "":
        return None
    try:
        return float(val)
    except Exception:
        return None


def _inr(value: float, decimals: int = 2) -> str:
    """Compact Indian rupee formatting used inside fact-sheet pages."""
    if value >= 10000000:
        return f"₹{value / 10000000:.{decimals}f} Cr"
    if value >= 100000:
        return f"₹{value / 100000:.{decimals}f} L"
    return f"₹{value:,.{decimals}f}"


def _build_csv_analytical_pages(csv_path: str, display_name: str) -> List[Tuple[int, str, Optional[List[str]]]]:
    """
    Convert any CSV into structured analytical summary pages + clean Parent-Child
    row groups so both KPI aggregations and individual transaction/name lookups
    work accurately.
    Returns list of (page_num, parent_text, optional_child_clues).
    """
    with open(csv_path, "r", encoding="utf-8-sig", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        rows = list(reader)

    total = len(rows)
    if total == 0:
        return [(1, f"Dataset `{display_name}` is empty. Columns: {', '.join(headers)}", None)]

    pages: List[Tuple[int, str, Optional[List[str]]]] = []
    page_counter = 1

    # Page 1: Dataset Schema & Overview
    schema_lines = [
        f"DATASET OVERVIEW: {display_name}",
        f"Total Rows: {total:,} | Total Columns: {len(headers)}",
        f"Columns: {', '.join(headers)}",
    ]

    # Rich analytics if this is the master mobile-sales transactions dataset
    is_sales_master = {"Transaction_ID", "Brand", "Mobile_Model", "Total_Sales_Amount"}.issubset(set(headers))
    if is_sales_master:
        def _num(r: Dict[str, Any], key: str) -> float:
            return _safe_float(r.get(key)) or 0.0

        revenues = [_num(r, "Total_Sales_Amount") for r in rows]
        units = [_num(r, "Units_Sold") for r in rows]
        ratings = [x for x in (_safe_float(r.get("Customer_Rating")) for r in rows) if x is not None]
        ages = [x for x in (_safe_float(r.get("Customer_Age")) for r in rows) if x is not None]
        unit_prices = [x for x in (_safe_float(r.get("Price_Per_Unit")) for r in rows) if x is not None]

        total_revenue = sum(revenues)
        total_units = int(sum(units))
        aov = total_revenue / total if total else 0.0
        avg_unit_price = total_revenue / total_units if total_units else 0.0
        avg_rating = sum(ratings) / len(ratings) if ratings else 0.0
        high_rating = sum(1 for x in ratings if x >= 4)
        high_rating_pct = round(high_rating / total * 100, 2) if total else 0.0
        avg_age = round(sum(ages) / len(ages), 1) if ages else 0.0
        min_price = min(unit_prices) if unit_prices else 0.0
        max_price = max(unit_prices) if unit_prices else 0.0

        dates = sorted(str(r.get("Date", "")) for r in rows if r.get("Date"))
        date_start = dates[0] if dates else "N/A"
        date_end = dates[-1] if dates else "N/A"

        brands = sorted({str(r.get("Brand", "")).strip() for r in rows if r.get("Brand")})
        models = sorted({str(r.get("Mobile_Model", "")).strip() for r in rows if r.get("Mobile_Model")})
        tiers = sorted({str(r.get("Price_Tier", "")).strip() for r in rows if r.get("Price_Tier")})
        cities = sorted({str(r.get("City", "")).strip() for r in rows if r.get("City")})
        regions = sorted({str(r.get("Region", "")).strip() for r in rows if r.get("Region")})
        payments = sorted({str(r.get("Payment_Method", "")).strip() for r in rows if r.get("Payment_Method")})

        schema_lines.extend(
            [
                f"Date Range: {date_start} to {date_end}",
                f"Total Revenue: {_inr(total_revenue)} ({total_revenue:,.2f} INR)",
                f"Total Units Sold: {total_units:,} units",
                f"Average Order Value (AOV): {_inr(aov)} per transaction",
                f"Average Unit Price: {_inr(avg_unit_price)} | Unit Price Range: {_inr(min_price)} to {_inr(max_price)}",
                f"Average Customer Rating: {avg_rating:.2f} / 5.0 | Rated 4-5 Stars: {high_rating} transactions ({high_rating_pct}%)",
                f"Average Customer Age: {avg_age} years",
                f"Brands ({len(brands)}): {', '.join(brands)}",
                f"Models ({len(models)}): {', '.join(models)}",
                f"Price Tiers ({len(tiers)}): {', '.join(tiers)}",
                f"Cities ({len(cities)}): {', '.join(cities)}",
                f"Regions ({len(regions)}): {', '.join(regions)} | Payment Methods ({len(payments)}): {', '.join(payments)}",
            ]
        )
        if "01. THE STREAMLIT WAY" in csv_path or "THE STREAMLIT WAY" in csv_path:
            schema_lines.append(
                "Note: Full cohort breakdowns & 3,835-row transaction records are indexed from "
                "02. THE HTML WAY/1. Cleaned_Mobile_Sales.csv (identical cleaned dataset)."
            )
            pages.append((1, "\n".join(schema_lines), None))
            return pages
        pages.append((page_counter, "\n".join(schema_lines), None))
        page_counter += 1

        # Group Breakdowns
        def summarize_group(col_name: str, title: str) -> str:
            buckets: Dict[str, List[Dict[str, Any]]] = {}
            for r in rows:
                k = str(r.get(col_name, "Unknown") or "Unknown")
                buckets.setdefault(k, []).append(r)
            is_month = col_name == "Month_Year"
            ordered = sorted(
                buckets.items(),
                key=(lambda x: x[0]) if is_month else (lambda x: len(x[1])),
                reverse=not is_month,
            )
            lines = [f"ANALYTICAL BREAKDOWN BY {title} ({display_name}):"]
            for k, grp in ordered:
                n = len(grp)
                rev = sum(_num(r, "Total_Sales_Amount") for r in grp)
                un = int(sum(_num(r, "Units_Sold") for r in grp))
                grp_ratings = [x for x in (_safe_float(r.get("Customer_Rating")) for r in grp) if x is not None]
                r_avg = round(sum(grp_ratings) / len(grp_ratings), 2) if grp_ratings else 0.0
                grp_aov = rev / n if n else 0.0
                lines.append(
                    f"- {k}: {n} transactions ({round(n / total * 100, 1)}% share) | "
                    f"Revenue: {_inr(rev)} ({round(rev / total_revenue * 100, 1)}% of total) | "
                    f"Units: {un:,} ({round(un / total_units * 100, 1)}% of units) | "
                    f"AOV: {_inr(grp_aov)} | Avg Rating: {r_avg}/5"
                )
            return "\n".join(lines)

        for col, label in [
            ("Brand", "BRAND"),
            ("Mobile_Model", "MOBILE MODEL"),
            ("Price_Tier", "PRICE TIER"),
            ("City", "CITY"),
            ("Region", "REGION"),
            ("Payment_Method", "PAYMENT METHOD"),
            ("Age_Group", "AGE COHORT"),
            ("Customer_Rating", "CUSTOMER RATING"),
            ("Year", "YEAR"),
            ("Month_Year", "MONTHLY SALES ROLLUP"),
            ("Day_Type", "DAY TYPE (WEEKEND VS WEEKDAY)"),
        ]:
            if col in headers:
                txt = summarize_group(col, label)
                if col == "Payment_Method" and "Payment_Type" in headers:
                    txt += "\n\n" + summarize_group("Payment_Type", "PAYMENT TYPE (DIGITAL VS CASH)")
                pages.append((page_counter, txt, None))
                page_counter += 1

        # Top transactions / extreme values
        sorted_by_rev = sorted(rows, key=lambda r: _num(r, "Total_Sales_Amount"), reverse=True)
        top_lines = [f"TOP TRANSACTIONS / EXTREME SALE VALUES ({display_name}):"]
        for r in sorted_by_rev[:12]:
            top_lines.append(
                f"- Transaction {r.get('Transaction_ID')} | {r.get('Customer_Name')} | "
                f"{r.get('Brand')} {r.get('Mobile_Model')} ({r.get('Price_Tier')}) | "
                f"{r.get('Units_Sold')} units @ {_inr(_num(r, 'Price_Per_Unit'))} | "
                f"Sale Value: {_inr(_num(r, 'Total_Sales_Amount'))} | "
                f"City: {r.get('City')} ({r.get('Region')}) | Payment: {r.get('Payment_Method')} | "
                f"Date: {r.get('Date')} | Rating: {r.get('Customer_Rating')}/5"
            )
        pages.append((page_counter, "\n".join(top_lines), None))
        page_counter += 1

        # Only index row-level lookup chunks once: from the canonical HTML-WAY cleaned CSV
        if "02. THE HTML WAY" in csv_path or "THE HTML WAY" in csv_path or "3. Cleaned_Mobile_Sales.csv" in csv_path:
            batch_size = 10
            for start_idx in range(0, total, batch_size):
                batch = rows[start_idx : start_idx + batch_size]
                parent_lines = [
                    f"TRANSACTION RECORDS BATCH ({start_idx + 1}-{start_idx + len(batch)} of {total:,}) — {display_name}:"
                ]
                child_clues = []
                for r in batch:
                    rec_str = (
                        f"Transaction_ID={r.get('Transaction_ID')} | Customer={r.get('Customer_Name')} | "
                        f"Age={r.get('Customer_Age')} ({r.get('Age_Group')}) | Brand={r.get('Brand')} | "
                        f"Model={r.get('Mobile_Model')} | Tier={r.get('Price_Tier')} | "
                        f"Units={r.get('Units_Sold')} | Unit Price={r.get('Price_Per_Unit')} | "
                        f"Total Sale={r.get('Total_Sales_Amount')} | Date={r.get('Date')} ({r.get('Month_Year')}, {r.get('Quarter_Year')}) | "
                        f"City={r.get('City')} ({r.get('Region')}) | Payment={r.get('Payment_Method')} | "
                        f"Rating={r.get('Customer_Rating')}/5"
                    )
                    parent_lines.append(rec_str)
                    child_clues.append(rec_str)
                pages.append((page_counter, "\n".join(parent_lines), child_clues))
                page_counter += 1
        return pages

    # Generic / Star-Schema Dimension & Fact CSVs
    schema_lines.append("Sample Records (first 15 rows):")
    for r in rows[:15]:
        schema_lines.append(" | ".join(f"{k}={r.get(k, '')}" for k in headers[:12]))
    pages.append((1, "\n".join(schema_lines), None))
    return pages


def extract_file_pages(file_path: str, display_name: str) -> List[Tuple[int, str, Optional[List[str]]]]:
    """Extract clean logical pages from CSV, MD, TXT, JSON, PY, HTML, or PDF."""
    low = file_path.lower()

    if low.endswith(".csv"):
        return _build_csv_analytical_pages(file_path, display_name)

    if low.endswith(".pdf"):
        if not PYPDF_AVAILABLE:
            return [(1, f"PDF Document: {display_name} (pypdf not installed for binary text extraction).", None)]
        pages: List[Tuple[int, str, Optional[List[str]]]] = []
        try:
            reader = PdfReader(file_path)
            for idx, page in enumerate(reader.pages):
                txt = (page.extract_text() or "").strip()
                if len(txt) > 20:
                    pages.append((idx + 1, txt, None))
        except Exception as exc:
            pages.append((1, f"PDF Document {display_name} (read warning: {exc})", None))
        return pages

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    if low.endswith(".html"):
        # Strip massive inline JSON transaction array so HTML structural & chart architecture is cleanly indexed
        cleaned_html = re.sub(
            r"const\s+rawDataset\s*=\s*\[.*?\];",
            "const rawDataset = [/* 3,835 Mobile Sales Transaction Records Inlined */];",
            content,
            flags=re.DOTALL,
        )
        # Keep meaningful headings, labels, JS functions, and CSS architecture summary
        titles = re.findall(r"<title>(.*?)</title>", cleaned_html, re.IGNORECASE | re.DOTALL)
        funcs = re.findall(r"function\s+([a-zA-Z0-9_]+\s*\([^)]*\))", cleaned_html)
        charts = re.findall(r'chart-title-text">(.*?)<', cleaned_html)
        summary = (
            f"HTML DASHBOARD ARCHITECTURE ({display_name}):\n"
            f"Title: {titles[0].strip() if titles else display_name}\n"
            f"Charts: {', '.join(charts)}\n"
            f"Client-side JS Functions: {', '.join(funcs)}\n"
            f"Architecture: Zero-dependency standalone HTML5/CSS3/Canvas dashboard with client-side brand/model filters, "
            f"4 KPI Cards, 6 Chart.js visualisations, model benchmarks, ranking table, and a paginated transaction ledger. "
            f"Tab 1 is the Executive Analytics Dashboard; Tab 2 is the Dashboard Assistant (RAG chat)."
        )
        return [(1, summary, None)]

    if low.endswith(".json"):
        try:
            parsed = json.loads(content)
            pretty = json.dumps(parsed, indent=2)
            return [(1, f"JSON DATA ({display_name}):\n{pretty}", None)]
        except Exception:
            pass

    # Markdown / Text / Python scripts
    sections = [s.strip() for s in re.split(r"={10,}|\n\s*\n\s*\n", content) if s.strip()]
    if not sections and content.strip():
        sections = [content.strip()]

    pages = []
    buf, page_num = "", 1
    for sec in sections:
        if len(buf) + len(sec) > 2000 and buf:
            pages.append((page_num, buf.strip(), None))
            page_num += 1
            buf = sec
        else:
            buf = (buf + "\n\n" + sec).strip()
    if buf:
        pages.append((page_num, buf.strip(), None))
    return pages


def create_parent_child_chunks(
    text: str,
    source_name: str,
    page_num: int,
    custom_children: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Slice text into parent blocks paired with pinpoint child clues and embeddings."""
    if custom_children:
        parent_id = f"{source_name}_p{page_num}_parent_0_0"
        pairs = []
        for c_idx, child_text in enumerate(custom_children):
            pairs.append(
                {
                    "child_id": f"{parent_id}_child_{c_idx}",
                    "child_text": child_text,
                    "parent_id": parent_id,
                    "parent_text": text,
                    "source": source_name,
                    "page": page_num,
                    "embedding": compute_local_hash_embedding(child_text),
                }
            )
        return pairs

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        paragraphs = [text.strip()]

    pairs: List[Dict[str, Any]] = []
    for p_idx, para in enumerate(paragraphs):
        para_slices = [para[i : i + 1100] for i in range(0, len(para), 900)] if len(para) > 1300 else [para]
        for s_idx, parent_text in enumerate(para_slices):
            parent_id = f"{source_name}_p{page_num}_parent_{p_idx}_{s_idx}"
            lines_or_sents = re.split(r"(?<=[.!?])\s+|\n", parent_text)
            child_chunks: List[str] = []
            current = ""
            for s in lines_or_sents:
                s = s.strip()
                if not s:
                    continue
                if len(current) + len(s) < 230:
                    current = (current + " " + s).strip()
                else:
                    if current:
                        child_chunks.append(current)
                    current = s
            if current:
                child_chunks.append(current)
            if not child_chunks:
                child_chunks = [parent_text[i : i + 200] for i in range(0, len(parent_text), 160)]

            for c_idx, child_text in enumerate(child_chunks):
                pairs.append(
                    {
                        "child_id": f"{parent_id}_child_{c_idx}",
                        "child_text": child_text,
                        "parent_id": parent_id,
                        "parent_text": parent_text,
                        "source": source_name,
                        "page": page_num,
                        "embedding": compute_local_hash_embedding(child_text),
                    }
                )
    return pairs


def _compute_joint_heuristic_relevance(query: str, parent_text: str, rrf_norm: float) -> float:
    """Stage-2 joint query-document relevance scorer (coverage + bigrams + codes + RRF prior)."""
    q_toks = [t for t in tokenize_text(query) if len(t) > 1]
    d_toks = tokenize_text(parent_text)
    d_set = set(d_toks)
    if not q_toks or not d_toks:
        return round(rrf_norm, 1)

    stopwords = {
        "what", "when", "where", "which", "who", "how", "is", "are", "the", "and",
        "for", "with", "that", "this", "from", "can", "you", "say", "about", "in",
        "on", "of", "to", "a", "an", "tell", "me", "give", "show",
    }
    core_q = [t for t in q_toks if t not in stopwords] or q_toks
    hits = sum(1 for t in core_q if t in d_set)
    coverage = hits / len(core_q)

    q_bigrams = {f"{q_toks[i]} {q_toks[i+1]}" for i in range(len(q_toks) - 1)}
    d_low = parent_text.lower()
    bigram_hits = sum(1 for bg in q_bigrams if bg in d_low)
    bigram_ratio = (bigram_hits / len(q_bigrams)) if q_bigrams else 0.0

    # Exact identifier / ID / number match bonus (e.g. transaction 1, 2023, Q3)
    codes = re.findall(r"\b(?:[a-z0-9]+-[a-z0-9-]+|\d{2,})\b", query.lower())
    code_bonus = 0.22 if (codes and any(c in d_low for c in codes)) else 0.0
    txn_match = re.search(r"(?:transaction|txn|invoice|order)\s*#?\s*(\d{1,6})", query.lower())
    if txn_match and re.search(rf"transaction_id={txn_match.group(1)}\b", d_low):
        code_bonus = max(code_bonus, 0.35)

    # Analytical summary boost for aggregate & topic-specific questions
    agg_words = {
        "highest", "lowest", "average", "avg", "total", "rate", "breakdown",
        "compare", "summary", "overall", "most", "least", "best", "worst", "all",
        "revenue", "sales", "units", "aov", "share", "top", "trend", "growth",
    }
    is_agg_q = bool(set(core_q) & agg_words)
    is_summary_doc = (
        "ANALYTICAL BREAKDOWN" in parent_text
        or "DATASET OVERVIEW" in parent_text
        or "TOP TRANSACTIONS" in parent_text
    )
    agg_bonus = 0.14 if (is_agg_q and is_summary_doc) else 0.0

    topic_bonus = 0.0
    q_low = query.lower()
    if any(k in q_low for k in ("brand", "apple", "samsung", "oneplus", "vivo", "xiaomi")) and "ANALYTICAL BREAKDOWN BY BRAND" in parent_text:
        topic_bonus = 0.22
    elif any(k in q_low for k in ("model", "phone", "handset", "redmi", "iphone", "galaxy")) and "ANALYTICAL BREAKDOWN BY MOBILE MODEL" in parent_text:
        topic_bonus = 0.22
    elif any(k in q_low for k in ("tier", "premium", "budget", "mid-range", "price tier")) and "ANALYTICAL BREAKDOWN BY PRICE TIER" in parent_text:
        topic_bonus = 0.22
    elif any(k in q_low for k in ("city", "cities", "metro", "delhi", "mumbai", "bangalore", "hyderabad")) and "ANALYTICAL BREAKDOWN BY CITY" in parent_text:
        topic_bonus = 0.20
    elif any(k in q_low for k in ("region", "north", "south", "east", "west", "central")) and "ANALYTICAL BREAKDOWN BY REGION" in parent_text:
        topic_bonus = 0.20
    elif any(k in q_low for k in ("payment", "upi", "card", "cash", "digital", "wallet")) and "ANALYTICAL BREAKDOWN BY PAYMENT METHOD" in parent_text:
        topic_bonus = 0.22
    elif any(k in q_low for k in ("age", "age group", "young", "senior", "customer age")) and "ANALYTICAL BREAKDOWN BY AGE COHORT" in parent_text:
        topic_bonus = 0.20
    elif any(k in q_low for k in ("rating", "star", "satisfaction", "review")) and "ANALYTICAL BREAKDOWN BY CUSTOMER RATING" in parent_text:
        topic_bonus = 0.22
    elif any(k in q_low for k in ("month", "monthly", "trend", "seasonal")) and "ANALYTICAL BREAKDOWN BY MONTHLY" in parent_text:
        topic_bonus = 0.20
    elif any(k in q_low for k in ("year", "annual", "yearly", "2021", "2022", "2023", "2024")) and "ANALYTICAL BREAKDOWN BY YEAR" in parent_text:
        topic_bonus = 0.20
    elif any(k in q_low for k in ("weekend", "weekday", "day type")) and "ANALYTICAL BREAKDOWN BY DAY TYPE" in parent_text:
        topic_bonus = 0.20
    elif any(k in q_low for k in ("largest", "biggest", "top sale", "extreme", "highest sale", "most expensive")) and "TOP TRANSACTIONS" in parent_text:
        topic_bonus = 0.20

    raw = (0.45 * coverage) + (0.18 * bigram_ratio) + (0.27 * (rrf_norm / 100.0)) + code_bonus + agg_bonus + topic_bonus
    return round(min(99.2, max(5.0, raw * 100.0)), 1)


class MobileSalesRetrievalEngine:
    """
    In-memory + SQLite-backed Parent-Child + Adaptive Hybrid RRF + Stage-2 Re-Ranking Engine.
    Automatically indexes all valid files in the Mobile Sales project root.
    """

    def __init__(self, project_root: str, memory_store: SelfLearningMemoryStore, uploads_dir: str):
        self.project_root = os.path.abspath(project_root)
        self.memory_store = memory_store
        self.uploads_dir = os.path.abspath(uploads_dir)
        os.makedirs(self.uploads_dir, exist_ok=True)

        # Never index this application's own folder (server code, build scripts,
        # dashboard HTML and DB). The old folder was named "RAG_Chatbot_Dashboard",
        # which SKIP_DIR_NAMES still covers, but it was renamed to
        # "THE ULTIMATE CHATBOT DASHBOARD" - so resolve and exclude it by path too.
        self._exclude_dirs: set[str] = set()
        server_dir = os.path.dirname(self.uploads_dir)
        if server_dir and server_dir != self.project_root and server_dir.lower().startswith(
            self.project_root.rstrip(os.sep).lower() + os.sep
        ):
            self._exclude_dirs.add(server_dir)
        for sibling in (
            "03. THE CHATBOT  (UI NORMAL)",
            "04. THE CHATBOT  (UI ADVANCED)",
            "THE ULTIMATE CHATBOT DASHBOARD",
        ):
            sib_path = os.path.abspath(os.path.join(self.project_root, sibling))
            if os.path.isdir(sib_path):
                self._exclude_dirs.add(sib_path)

        self._lock = threading.RLock()
        self._chunks: List[Dict[str, Any]] = []
        self._parents: Dict[str, Dict[str, Any]] = {}
        self._parent_list: List[Dict[str, Any]] = []
        self._bm25: Optional[PureOkapiBM25] = None

        self.auto_index_project(force=False)

    def _discover_valid_files(self) -> List[Tuple[str, str, str]]:
        """Discover all valid data, docs, code, and uploaded files in project_root."""
        discovered: List[Tuple[str, str, str]] = []

        for root, dirs, files in os.walk(self.project_root):
            dirs[:] = [
                d
                for d in sorted(dirs)
                if d not in SKIP_DIR_NAMES
                and os.path.abspath(os.path.join(root, d)) not in self._exclude_dirs
            ]
            for fname in sorted(files):
                ext = os.path.splitext(fname)[1].lower()
                if ext not in VALID_EXTENSIONS:
                    continue
                if "raw_mobile_sales" in fname.lower():
                    # Dirty source export (malformed dates, 14 columns). The cleaned
                    # dataset is canonical; indexing both produces wrong lookups.
                    continue
                full_path = os.path.join(root, fname)
                rel = os.path.relpath(full_path, self.project_root).replace("\\", "/")
                if rel.startswith("02. THE HTML WAY/") or rel.startswith("THE HTML WAY/"):
                    cat = "HTML Way"
                elif rel.startswith("01. THE STREAMLIT WAY/") or rel.startswith("THE STREAMLIT WAY/"):
                    cat = "Streamlit Way"
                else:
                    cat = "Project Root"
                discovered.append((full_path, rel, cat))

        if os.path.isdir(self.uploads_dir):
            for fname in sorted(os.listdir(self.uploads_dir)):
                ext = os.path.splitext(fname)[1].lower()
                if ext in VALID_EXTENSIONS:
                    full_path = os.path.join(self.uploads_dir, fname)
                    if os.path.isfile(full_path):
                        discovered.append((full_path, f"Uploaded/{fname}", "Uploaded Docs"))
        return discovered

    def auto_index_project(self, force: bool = False) -> Dict[str, Any]:
        """Scan project_root and index any new/modified files into SQLite + memory."""
        with self._lock:
            manifest = self.memory_store.get_indexed_file_manifest()
            files = self._discover_valid_files()
            valid_paths = {p for p, _, _ in files}
            self.memory_store.remove_missing_files(valid_paths)

            reindexed_count = 0
            for full_path, rel_name, category in files:
                st = os.stat(full_path)
                prev = manifest.get(full_path)
                if (
                    not force
                    and prev is not None
                    and abs(prev["file_mtime"] - st.st_mtime) < 1e-3
                    and prev["file_size"] == st.st_size
                ):
                    continue

                pages = extract_file_pages(full_path, rel_name)
                chunks: List[Dict[str, Any]] = []
                for page_num, ptxt, custom_children in pages:
                    chunks.extend(
                        create_parent_child_chunks(
                            ptxt, rel_name, page_num, custom_children=custom_children
                        )
                    )
                self.memory_store.replace_file_chunks(
                    source_path=full_path,
                    display_name=rel_name,
                    category=category,
                    file_mtime=st.st_mtime,
                    file_size=st.st_size,
                    chunks=chunks,
                )
                reindexed_count += 1

            self._reload_in_memory_index()
            return {
                "total_files": len(files),
                "reindexed_files": reindexed_count,
                "total_chunks": len(self._chunks),
                "total_parents": len(self._parent_list),
            }

    def index_uploaded_bytes(self, filename: str, raw_bytes: bytes) -> Dict[str, Any]:
        """Save an uploaded document to uploads_dir and immediately index it."""
        safe_name = os.path.basename(filename).strip()
        target = os.path.join(self.uploads_dir, safe_name)
        with open(target, "wb") as f:
            f.write(raw_bytes)
        stats = self.auto_index_project(force=False)
        return {"filename": safe_name, **stats}

    def _reload_in_memory_index(self) -> None:
        self._chunks = self.memory_store.load_all_chunks()
        parents: Dict[str, Dict[str, Any]] = {}
        for c in self._chunks:
            pid = c["parent_id"]
            if pid not in parents:
                parents[pid] = {
                    "parent_id": pid,
                    "parent_text": c["parent_text"],
                    "source": c["source"],
                    "category": c["category"],
                    "page": c["page"],
                    "child_clues": [c["child_text"]],
                }
            else:
                parents[pid]["child_clues"].append(c["child_text"])

        self._parents = parents
        self._parent_list = list(parents.values())
        tokenized_corpus = [tokenize_text(p["parent_text"]) for p in self._parent_list]
        self._bm25 = PureOkapiBM25(tokenized_corpus) if tokenized_corpus else None

    def total_chunks(self) -> int:
        return len(self._chunks)

    def get_sources_summary(self) -> List[Dict[str, Any]]:
        manifest = self.memory_store.get_indexed_file_manifest()
        return list(manifest.values())

    def retrieve(
        self,
        original_query: str,
        top_k: int = 5,
        query_variations: Optional[List[str]] = None,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        """
        Execute Parent-Child + Weighted RRF + Stage-2 Joint Relevance Re-Ranking.
        Returns (top_results, all_candidates, telemetry).
        """
        with self._lock:
            if not self._parent_list:
                return [], [], {
                    "baseline_avg_score": 0.0,
                    "final_avg_score": 0.0,
                    "top_score": 0.0,
                    "dense_top_avg": 0.0,
                    "bm25_top_avg": 0.0,
                    "enhancement_delta": 0.0,
                    "enhancement_factor": 1.0,
                    "reranker_used": "None",
                    "queries_executed": [],
                }

            queries = [original_query] + [
                q for q in (query_variations or []) if q and q.strip() != original_query.strip()
            ]

            # 1. Dense Cosine Search across child clues
            dense_scores_map: Dict[str, float] = {}
            baseline_dense_top_scores: List[float] = []
            dense_rank_lists: List[List[str]] = []
            child_clue_matched: Dict[str, Tuple[str, float]] = {}

            for q_idx, q_str in enumerate(queries):
                q_emb = compute_local_hash_embedding(q_str)
                scored_children: List[Tuple[Dict[str, Any], float]] = []
                for ch in self._chunks:
                    sim = max(0.0, cosine_similarity(q_emb, ch["embedding"])) * 100.0
                    scored_children.append((ch, round(sim, 1)))
                scored_children.sort(key=lambda x: x[1], reverse=True)

                q_ranking: List[str] = []
                for ch, pct in scored_children[:40]:
                    pid = ch["parent_id"]
                    if q_idx == 0 and len(baseline_dense_top_scores) < top_k and pid not in q_ranking:
                        baseline_dense_top_scores.append(pct)
                    if pid not in q_ranking:
                        q_ranking.append(pid)
                    if pct > dense_scores_map.get(pid, -1.0):
                        dense_scores_map[pid] = pct
                        child_clue_matched[pid] = (ch["child_text"], pct)
                if q_ranking:
                    dense_rank_lists.append(q_ranking[:25])

            baseline_avg = round(
                sum(baseline_dense_top_scores) / max(len(baseline_dense_top_scores), 1), 1
            )

            # 2. Okapi BM25 Lexical Search across parent blocks
            bm25_scores_map: Dict[str, float] = {}
            bm25_rank_lists: List[List[str]] = []

            if self._bm25 is not None:
                for q_str in queries:
                    q_tokens = tokenize_text(q_str)
                    raw_scores = self._bm25.get_scores(q_tokens)
                    max_raw = max(raw_scores) if raw_scores and max(raw_scores) > 0 else 1.0
                    scored_pairs = sorted(
                        zip(self._parent_list, raw_scores), key=lambda x: x[1], reverse=True
                    )
                    bm25_rank: List[str] = []
                    for p_obj, sc in scored_pairs[:25]:
                        norm_bm25 = round((float(sc) / float(max_raw)) * 100.0, 1) if max_raw > 0 else 0.0
                        pid = p_obj["parent_id"]
                        if norm_bm25 > bm25_scores_map.get(pid, -1.0):
                            bm25_scores_map[pid] = norm_bm25
                        if sc > 0.05:
                            bm25_rank.append(pid)
                    if bm25_rank:
                        bm25_rank_lists.append(bm25_rank)

            # 3. Adaptive Weighted Reciprocal Rank Fusion (RRF)
            rrf_k = 60
            rrf_scores: Dict[str, float] = {}
            for d_list in dense_rank_lists:
                for rank, pid in enumerate(d_list):
                    rrf_scores[pid] = rrf_scores.get(pid, 0.0) + (dense_weight / (rrf_k + rank + 1))
            for b_list in bm25_rank_lists:
                for rank, pid in enumerate(b_list):
                    rrf_scores[pid] = rrf_scores.get(pid, 0.0) + (bm25_weight / (rrf_k + rank + 1))

            fused_ids = sorted(rrf_scores.keys(), key=lambda pid: rrf_scores[pid], reverse=True)[:18]
            if not fused_ids:
                fused_ids = [p["parent_id"] for p in self._parent_list[:15]]

            # Deterministic exact-ID prefilter: "transaction 1" / "txn 25" must
            # land on the row batch that literally contains Transaction_ID=1,
            # even when hash embeddings rank generic batch headers higher.
            txn_lookup = re.search(
                r"(?:transaction|txn|invoice|order)\s*#?\s*(\d{1,6})", original_query.lower()
            )
            if txn_lookup:
                needle = f"transaction_id={txn_lookup.group(1)}"
                direct_ids = [
                    p["parent_id"]
                    for p in self._parent_list
                    if re.search(rf"\b{re.escape(needle)}\b", p["parent_text"].lower())
                ]
                if direct_ids:
                    fused_ids = (direct_ids[:5] + [pid for pid in fused_ids if pid not in direct_ids])[:18]

            candidate_items = [self._parents[pid] for pid in fused_ids if pid in self._parents]
            max_rrf = max(rrf_scores.values()) if rrf_scores else 1.0

            # 4. Stage-2 Joint Attention Heuristic Re-Ranking
            scored_final: List[Dict[str, Any]] = []
            reranker_used = "Joint Attention Heuristic + Adaptive RRF"
            for c in candidate_items:
                pid = c["parent_id"]
                d_sc = dense_scores_map.get(pid, 0.0)
                b_sc = bm25_scores_map.get(pid, 0.0)
                r_sc = round((rrf_scores.get(pid, 0.0) / (max_rrf or 1.0)) * 100.0, 1)
                joint_best = max(
                    _compute_joint_heuristic_relevance(qv, c["parent_text"], r_sc) for qv in queries
                )
                scored_final.append(
                    {
                        "item": c,
                        "score": joint_best,
                        "dense_score": d_sc,
                        "bm25_score": b_sc,
                        "rrf_score": r_sc,
                        "rerank_score": joint_best,
                        "chunk_delta": round(joint_best - d_sc, 1),
                        "method": reranker_used,
                        "child_clue": child_clue_matched.get(pid, (c["child_clues"][0], d_sc)),
                    }
                )

            scored_final.sort(key=lambda x: x["score"], reverse=True)
            top_results = scored_final[:top_k]

            if top_results:
                final_avg = round(sum(r["score"] for r in top_results) / len(top_results), 1)
                dense_top_avg = round(sum(r["dense_score"] for r in top_results) / len(top_results), 1)
                bm25_top_avg = round(sum(r["bm25_score"] for r in top_results) / len(top_results), 1)
                top_score = top_results[0]["score"]
            else:
                final_avg = dense_top_avg = bm25_top_avg = top_score = 0.0

            enh_delta = round(final_avg - baseline_avg, 1)
            enh_factor = round(max(final_avg, 1.0) / max(baseline_avg, 1.0), 2)

            telemetry = {
                "baseline_avg_score": baseline_avg,
                "final_avg_score": final_avg,
                "top_score": top_score,
                "dense_top_avg": dense_top_avg,
                "bm25_top_avg": bm25_top_avg,
                "enhancement_delta": enh_delta,
                "enhancement_factor": enh_factor,
                "reranker_used": reranker_used,
                "queries_executed": queries,
            }
            return top_results, scored_final, telemetry
