
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import uuid
import warnings

# SQLite / DB utilities
def _get_db_path() -> str:
    env_path = os.getenv("SNS_DB_PATH") or os.getenv("DATABASE_PATH")
    if env_path:
        return env_path
    here = Path(__file__).resolve().parent
    for candidate in [here / "sns_analysis.db", Path.cwd() / "sns_analysis.db"]:
        if candidate.exists():
            return str(candidate)
    return str(here / "sns_analysis.db")


def _connect_db(db_path: Optional[str] = None) -> sqlite3.Connection:
    path = db_path or _get_db_path()
    conn = sqlite3.connect(path, timeout=15.0)
    conn.row_factory = sqlite3.Row
    return conn


def _table_columns(conn: sqlite3.Connection, table_name: str) -> List[str]:
    try:
        rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        return [str(r["name"]) for r in rows]
    except Exception:
        return []


def _list_tables(conn: sqlite3.Connection) -> List[str]:
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        return [str(r["name"]) for r in rows]
    except Exception:
        return []


def _pick_posts_table(conn: sqlite3.Connection) -> Optional[str]:
    tables = _list_tables(conn)
    preferred = [
        "posts",
        "sns_posts",
        "x_posts",
        "tweets",
        "analyzed_posts",
        "kobe_posts",
        "items",
    ]
    for name in preferred:
        if name in tables:
            cols = set(_table_columns(conn, name))
            if cols & {"post_text", "text", "content", "body", "tweet_text", "message"}:
                return name
    for name in tables:
        cols = set(_table_columns(conn, name))
        if cols & {"post_text", "text", "content", "body", "tweet_text", "message"}:
            return name
    return None


def _extract_text_from_row(row_dict: Dict[str, Any]) -> str:
    for col in ("post_text", "text", "content", "body", "tweet_text", "message", "title"):
        val = row_dict.get(col)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _parse_float_safe(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if fval == fval else None
    s = str(val).strip()
    if not s:
        return None
    try:
        fval = float(s)
        return fval if fval == fval else None
    except ValueError:
        return None


def _parse_int_safe(val: Any, default: int = 0) -> int:
    fval = _parse_float_safe(val)
    if fval is None:
        return default
    return int(round(fval))


def _normalize_sentiment_score(row_dict: Dict[str, Any]) -> Optional[float]:
    for col in (
        "sentiment_score",
        "score",
        "polarity",
        "emotion_score",
        "sentiment",
    ):
        if col in row_dict and row_dict[col] is not None:
            raw = row_dict[col]
            fval = _parse_float_safe(raw)
            if fval is not None:
                return max(-1.0, min(1.0, fval))
            s = str(raw).strip().lower()
            if s in ("positive", "pos", "ポジティブ", "賛成"):
                return 0.65
            if s in ("negative", "neg", "ネガティブ", "不満", "批判"):
                return -0.65
            if s in ("neutral", "neu", "中立"):
                return 0.0
    return None


# Security / WAF / IDS / IPS helpers
_SQLI_PATTERNS = [
    re.compile(r"(?i)( UNION \s+(ALL\s+)? SELECT )"),
    re.compile(r"(?i)( OR \s+1\s*=\s*1| AND \s+1\s*=\s*1)"),
    re.compile(r"(?i)(--\s*$|/\*[\s\S]*?\*/|;\s*(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|ATTACH) )"),
    re.compile(r"(?i)( SLEEP\s*\(| BENCHMARK\s*\(| PG_SLEEP\s*\(| WAITFOR\s+DELAY )"),
    re.compile(r"(?i)( INFORMATION_SCHEMA | SQLITE_MASTER | PG_CATALOG )"),
]

_XSS_PATTERNS = [
    re.compile(r"(?i)<\s*script [^>]*>"),
    re.compile(r"(?i)</\s*script\s*>"),
    re.compile(r"(?i)javascript\s*:"),
    re.compile(r"(?i)on(error|load|click|mouseover|focus|submit)\s*="),
    re.compile(r"(?i)<\s*(iframe|object|embed|svg|img) [^>]*>"),
]

_PATH_TRAVERSAL_PATTERNS = [
    re.compile(r"(?i)(\.\./|\.\.\|%2e%2e%2f|%2e%2e/)"),
    re.compile(r"(?i)(/etc/passwd|/etc/shadow|win\.ini|boot\.ini)"),
]

_CMDI_PATTERNS = [
    re.compile(r"(?i)(;\s*(cat|ls|id|whoami|uname|curl|wget|nc|bash|sh|rm|chmod) )"),
    re.compile(r"(\$\([^)]*\)|`[^`]*`)"),
]


def _scan_payload_for_threats(value: str) -> Optional[str]:
    if not value:
        return None
    for pat in _SQLI_PATTERNS:
        if pat.search(value):
            return "SQLI"
    for pat in _XSS_PATTERNS:
        if pat.search(value):
            return "XSS"
    for pat in _PATH_TRAVERSAL_PATTERNS:
        if pat.search(value):
            return "PATH_TRAVERSAL"
    for pat in _CMDI_PATTERNS:
        if pat.search(value):
            return "CMDI"
    return None


def _ensure_security_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS security_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            client_ip TEXT,
            method TEXT,
            path TEXT,
            threat_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            action TEXT NOT NULL,
            matched_sample TEXT,
            user_agent TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS blocked_ips (
            ip TEXT PRIMARY KEY,
            reason TEXT NOT NULL,
            blocked_at TEXT NOT NULL,
            expires_at TEXT
        )
        """
    )
    conn.commit()


def _record_security_event(
    client_ip: str,
    method: str,
    path: str,
    threat_type: str,
    severity: str,
    action: str,
    matched_sample: str,
    user_agent: str,
) -> Dict[str, Any]:
    now_iso = datetime.now(timezone.utc).isoformat()
    event_id = str(uuid.uuid4())
    sample_clean = (matched_sample or "")[:240]
    event_record = {
        "event_id": event_id,
        "timestamp": now_iso,
        "client_ip": client_ip,
        "method": method,
        "path": path,
        "threat_type": threat_type,
        "severity": severity,
        "action": action,
        "matched_sample": sample_clean,
        "user_agent": (user_agent or "")[:180],
    }
    try:
        with _connect_db() as conn:
            _ensure_security_tables(conn)
            conn.execute(
                """
                INSERT INTO security_events
                (event_id, timestamp, client_ip, method, path, threat_type, severity, action, matched_sample, user_agent)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_record["event_id"],
                    event_record["timestamp"],
                    event_record["client_ip"],
                    event_record["method"],
                    event_record["path"],
                    event_record["threat_type"],
                    event_record["severity"],
                    event_record["action"],
                    event_record["matched_sample"],
                    event_record["user_agent"],
                ),
            )
            conn.commit()
    except Exception:
        pass
    return event_record


def _is_ip_blocked(client_ip: str) -> Optional[Dict[str, Any]]:
    if not client_ip:
        return None
    try:
        with _connect_db() as conn:
            _ensure_security_tables(conn)
            row = conn.execute(
                "SELECT ip, reason, blocked_at, expires_at FROM blocked_ips WHERE ip = ?",
                (client_ip,),
            ).fetchone()
            if row:
                return dict(row)
    except Exception:
        pass
    return None


def _block_ip(client_ip: str, reason: str, ttl_seconds: Optional[int] = None) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    blocked_at = now.isoformat()
    expires_at = None
    if ttl_seconds and ttl_seconds > 0:
        from datetime import timedelta

        expires_at = (now + timedelta(seconds=ttl_seconds)).isoformat()
    with _connect_db() as conn:
        _ensure_security_tables(conn)
        conn.execute(
            """
            INSERT INTO blocked_ips (ip, reason, blocked_at, expires_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(ip) DO UPDATE SET
                reason = excluded.reason,
                blocked_at = excluded.blocked_at,
                expires_at = excluded.expires_at
            """,
            (client_ip, reason, blocked_at, expires_at),
        )
        conn.commit()
    return {
        "ip": client_ip,
        "reason": reason,
        "blocked_at": blocked_at,
        "expires_at": expires_at,
    }


def _unblock_ip(client_ip: str) -> bool:
    with _connect_db() as conn:
        _ensure_security_tables(conn)
        cur = conn.execute("DELETE FROM blocked_ips WHERE ip = ?", (client_ip,))
        conn.commit()
        return cur.rowcount > 0


# Report sanitization helpers
def _sanitize_report_item(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    cleaned = dict(item)
    for key in ("summary", "ai_summary"):
        if key in cleaned:
            cleaned[key] = ""
    return cleaned


def _sanitize_report_payload(payload: Any) -> Any:
    if isinstance(payload, list):
        return [_sanitize_report_item(x) for x in payload]
    if isinstance(payload, dict):
        result = dict(payload)
        for list_key in ("posts", "items", "results", "data", "issues", "records"):
            if list_key in result and isinstance(result[list_key], list):
                result[list_key] = [_sanitize_report_item(x) for x in result[list_key]]
        return result
    return payload


# Keyword & search logic
DEFAULT_DETECT_KEYWORDS = [
    "神戸市",
    "三宮",
    "元町",
    "兵庫区",
    "長田区",
    "須磨区",
    "垂水区",
    "北区",
    "西区",
    "東灘区",
    "灘区",
    "中央区",
    "道路",
    "渋滞",
    "市バス",
    "地下鉄",
    "防災",
    "子育て",
    "再開発",
    "ゴミ",
    "街灯",
    "不満",
    "改善",
]


def match_keywords_in_text(text: str, keywords: Optional[List[str]] = None) -> List[str]:
    if not text:
        return []
    kw_list = keywords if keywords else DEFAULT_DETECT_KEYWORDS
    matched: List[str] = []
    seen = set()
    for kw in kw_list:
        k = str(kw or "").strip()
        if not k or k in seen:
            continue
        if k.lower() in text.lower():
            seen.add(k)
            matched.append(k)
    return matched


def _parse_query_terms(q: str) -> List[str]:
    if not q:
        return []
    normalized = str(q).strip()
    if not normalized:
        return []
    parts = [p.strip() for p in re.split(r"[\s\u3000]+", normalized) if p.strip()]
    return [p for p in parts if p.upper() != "AND"]


def _run_search_items(
    q: str = "",
    mode: str = "and",
    limit: int = 100,
    sentiment: str = "all",
    ward: str = "",
    topic: str = "",
) -> Tuple[List[Dict[str, Any]], int]:
    norm_mode = "or" if str(mode or "").strip().lower() == "or" else "and"
    terms = _parse_query_terms(q)
    posts: List[Dict[str, Any]] = []

    try:
        with _connect_db() as conn:
            table = _pick_posts_table(conn)
            if not table:
                return [], 0
            cols = _table_columns(conn, table)
            col_set = set(cols)

            where_clauses: List[str] = []
            params: List[Any] = []

            text_cols = [
                c
                for c in ("post_text", "text", "content", "body", "tweet_text", "message", "title")
                if c in col_set
            ]
            if terms and text_cols:
                term_clauses: List[str] = []
                for term in terms:
                    per_term = [f"COALESCE({c}, '') LIKE ?" for c in text_cols]
                    term_clauses.append("(" + " OR ".join(per_term) + ")")
                    for _ in per_term:
                        params.append(f"%{term}%")
                joiner = " OR " if norm_mode == "or" else " AND "
                where_clauses.append("(" + joiner.join(term_clauses) + ")")

            ward_cols = [c for c in ("ward", "matched_area", "area", "district") if c in col_set]
            if ward and ward_cols:
                w_clauses = [f"COALESCE({c}, '') LIKE ?" for c in ward_cols]
                where_clauses.append("(" + " OR ".join(w_clauses) + ")")
                for _ in w_clauses:
                    params.append(f"%{ward}%")

            topic_cols = [c for c in ("topic_key", "category", "topic", "platform") if c in col_set]
            if topic and topic_cols:
                t_clauses = [f"COALESCE({c}, '') LIKE ?" for c in topic_cols]
                where_clauses.append("(" + " OR ".join(t_clauses) + ")")
                for _ in t_clauses:
                    params.append(f"%{topic}%")

            score_col = next(
                (c for c in ("sentiment_score", "score", "polarity", "emotion_score") if c in col_set),
                None,
            )
            sent_norm = str(sentiment or "all").strip().lower()
            if score_col and sent_norm in ("positive", "pos"):
                where_clauses.append(f"CAST({score_col} AS REAL) > 0.15")
            elif score_col and sent_norm in ("negative", "neg"):
                where_clauses.append(f"CAST({score_col} AS REAL) < -0.15")
            elif score_col and sent_norm in ("neutral", "neu"):
                where_clauses.append(f"CAST({score_col} AS REAL) BETWEEN -0.15 AND 0.15")
            elif score_col and sent_norm in ("zone", "constructive", "silent"):
                where_clauses.append(f"CAST({score_col} AS REAL) BETWEEN -0.50 AND -0.30")

            sql = f"SELECT * FROM {table}"
            if where_clauses:
                sql += " WHERE " + " AND ".join(where_clauses)

            order_col = next(
                (c for c in ("collected_at", "created_at", "timestamp", "id") if c in col_set),
                None,
            )
            if order_col:
                sql += f" ORDER BY {order_col} DESC"

            safe_limit = max(1, min(1000, int(limit or 100)))
            sql += " LIMIT ?"
            params.append(safe_limit)

            rows = conn.execute(sql, params).fetchall()
            for r in rows:
                d = dict(r)
                text = _extract_text_from_row(d)
                if not text:
                    continue
                area_val = d.get("matched_area") or d.get("area") or d.get("ward") or ""
                ward_val = d.get("ward") or d.get("matched_area") or d.get("area") or ""
                cat_val = d.get("category") or d.get("topic") or ""
                plat_val = d.get("platform") or ""
                likes_val = d.get("likes") or d.get("like_count") or d.get("favorite_count") or 0
                sentiment_float = _normalize_sentiment_score(d)
                priority_val = (
                    d.get("priority_score")
                    or d.get("priority")
                    or d.get("urgency_score")
                    or 0
                )

                posts.append(
                    {
                        "id": d.get("id"),
                        "post_text": text,
                        "matched_keywords": match_keywords_in_text(
                            text, keywords=terms + DEFAULT_DETECT_KEYWORDS
                        ),
                        "matched_area": str(area_val) if area_val is not None else "",
                        "ward": str(ward_val) if ward_val is not None else "",
                        "responsible_bureau": d.get("responsible_bureau"),
                        "responsible_unit": d.get("responsible_unit"),
                        "likes": _parse_int_safe(likes_val, 0),
                        "topic_key": str(cat_val) if cat_val else (str(plat_val) if plat_val else "X"),
                        "collected_at": d.get("collected_at") or d.get("created_at"),
                        "sentiment_score": sentiment_float,
                        "priority_score": _parse_int_safe(priority_val, 0),
                    }
                )
    except Exception:
        return [], 0

    return posts, len(posts)


# FastAPI app setup
app = FastAPI(title="神戸市SNS分析ダッシュボード API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_waf_ids_ips_middleware(request: Request, call_next):
    client_ip = request.client.host if request.client else "unknown"
    method = request.method.upper()
    path = request.url.path
    query_str = str(request.url.query or "")
    user_agent = request.headers.get("user-agent", "")

    blocked = _is_ip_blocked(client_ip)
    if blocked and not path.startswith("/api/security/"):
        _record_security_event(
            client_ip=client_ip,
            method=method,
            path=path,
            threat_type="BLOCKED_IP",
            severity="HIGH",
            action="DROP",
            matched_sample=blocked.get("reason", "IP blocked"),
            user_agent=user_agent,
        )
        return JSONResponse(
            status_code=403,
            content={"detail": "Access denied by IPS policy.", "ip": client_ip},
        )

    threat = _scan_payload_for_threats(path) or _scan_payload_for_threats(query_str)
    body_text = ""
    if not threat and method in ("POST", "PUT", "PATCH"):
        try:
            raw_body = await request.body()
            if raw_body:
                body_text = raw_body.decode("utf-8", errors="ignore")
                threat = _scan_payload_for_threats(body_text)
        except Exception:
            threat = None

    if threat:
        sample = query_str if _scan_payload_for_threats(query_str) else (body_text[:160] if body_text else path)
        _record_security_event(
            client_ip=client_ip,
            method=method,
            path=path,
            threat_type=threat,
            severity="HIGH",
            action="BLOCK_WAF",
            matched_sample=sample,
            user_agent=user_agent,
        )
        return JSONResponse(
            status_code=400,
            content={
                "detail": "Request blocked by WAF security policy.",
                "threat_type": threat,
            },
        )

    response = await call_next(request)
    return response


# Static files & page routes
STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _render_html_file(filename: str) -> HTMLResponse:
    target = STATIC_DIR / filename
    if target.exists():
        return HTMLResponse(content=target.read_text(encoding="utf-8"), status_code=200)
    fallback = Path(__file__).resolve().parent / filename
    if fallback.exists():
        return HTMLResponse(content=fallback.read_text(encoding="utf-8"), status_code=200)
    return HTMLResponse(content=f"<h1>{filename} not found</h1>", status_code=404)


@app.get("/", response_class=HTMLResponse)
async def root_page():
    return _render_html_file("main.html")


@app.get("/login.html", response_class=HTMLResponse)
async def login_page():
    return _render_html_file("login.html")


@app.get("/main.html", response_class=HTMLResponse)
async def main_page():
    return _render_html_file("main.html")


# Search & history endpoints
@app.get("/api/search")
async def api_search(
    q: str = Query(default=""),
    mode: str = Query(default="and"),
    logic: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    sentiment: str = Query(default="all"),
    ward: str = Query(default=""),
    topic: str = Query(default=""),
):
    effective_mode = (logic or mode or "and").strip().lower()
    posts, total = _run_search_items(
        q=q,
        mode=effective_mode,
        limit=limit,
        sentiment=sentiment,
        ward=ward,
        topic=topic,
    )
    history_id = str(uuid.uuid4())
    return {
        "query": q,
        "mode": "or" if effective_mode == "or" else "and",
        "history_id": history_id,
        "total": total,
        "results": {
            "posts": posts,
            "total": total,
        },
    }


@app.get("/api/search/and")
async def api_search_and(
    q: str = Query(default=""),
    limit: int = Query(default=100, ge=1, le=1000),
    sentiment: str = Query(default="all"),
    ward: str = Query(default=""),
    topic: str = Query(default=""),
):
    posts, total = _run_search_items(
        q=q,
        mode="and",
        limit=limit,
        sentiment=sentiment,
        ward=ward,
        topic=topic,
    )
    return {
        "query": q,
        "mode": "and",
        "total": total,
        "results": {
            "posts": posts,
            "total": total,
        },
    }


@app.get("/api/history/{history_id}")
async def api_history_detail(
    history_id: str,
    sentiment: str = Query(default="all"),
    q: str = Query(default=""),
    mode: str = Query(default="and"),
    limit: int = Query(default=100, ge=1, le=1000),
):
    posts, total = _run_search_items(
        q=q,
        mode=mode,
        limit=limit,
        sentiment=sentiment,
    )
    return {
        "history_id": history_id,
        "sentiment": sentiment,
        "total": total,
        "results": {
            "posts": posts,
            "total": total,
        },
    }


@app.get("/api/tree/post/{post_id}")
async def api_tree_post(post_id: str):
    return {
        "post_id": post_id,
        "nodes": [],
        "edges": [],
    }


# Issues & Kobe ward endpoints
@app.get("/api/kobe-issues")
async def api_kobe_issues(
    ward: str = Query(default=""),
    limit: int = Query(default=100, ge=1, le=500),
):
    posts, total = _run_search_items(q="", mode="and", limit=limit, ward=ward)
    payload = _sanitize_report_payload({"ward": ward, "total": total, "issues": posts})
    return payload


@app.get("/api/issues")
async def api_issues(
    q: str = Query(default=""),
    ward: str = Query(default=""),
    topic: str = Query(default=""),
    limit: int = Query(default=100, ge=1, le=500),
):
    posts, total = _run_search_items(q=q, mode="and", limit=limit, ward=ward, topic=topic)
    payload = _sanitize_report_payload({"query": q, "total": total, "items": posts})
    return payload


# Collection & AI analysis control endpoints
_ACTIVE_PROCESSES: Dict[str, subprocess.Popen] = {}


def _spawn_script_if_exists(name: str, candidates: List[Path], args: Optional[List[str]] = None) -> Dict[str, Any]:
    existing = _ACTIVE_PROCESSES.get(name)
    if existing and existing.poll() is None:
        return {"started": False, "already_running": True, "pid": existing.pid, "name": name}

    script_path = next((p for p in candidates if p.exists() and p.is_file()), None)
    if not script_path:
        return {"started": False, "script_found": False, "name": name}

    cmd = [sys.executable, str(script_path)] + (args or [])
    proc = subprocess.Popen(
        cmd,
        cwd=str(script_path.parent),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _ACTIVE_PROCESSES[name] = proc
    return {"started": True, "pid": proc.pid, "script": str(script_path), "name": name}


def _stop_script_if_running(name: str) -> Dict[str, Any]:
    proc = _ACTIVE_PROCESSES.get(name)
    if not proc or proc.poll() is not None:
        return {"stopped": False, "running": False, "name": name}
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    return {"stopped": True, "pid": proc.pid, "name": name}


@app.post("/api/collect")
async def api_collect(request: Request):
    body: Dict[str, Any] = {}
    try:
        body = await request.json()
    except Exception:
        body = {}

    tags = body.get("tags") or []
    here = Path(__file__).resolve().parent
    spawn_info = _spawn_script_if_exists(
        "x_collect",
        [here / "collect_x.py", here / "x_collector.py", here / "scraper.py"],
        args=["--tags", ",".join(str(t) for t in tags)] if tags else None,
    )
    return {
        "status": "accepted",
        "message": "Xデータ収集リクエストを受け付けました。",
        "tags": tags,
        "process": spawn_info,
    }


@app.post("/api/stop-x")
async def api_stop_x():
    res = _stop_script_if_running("x_collect")
    return {
        "status": "ok",
        "message": "X収集の停止処理を実行しました。",
        "process": res,
    }


@app.post("/api/run-ai-analysis")
async def api_run_ai_analysis():
    here = Path(__file__).resolve().parent
    spawn_info = _spawn_script_if_exists(
        "ai_analysis",
        [here / "ai.py", here / "run_ai.py", here / "analyze.py"],
    )
    return {
        "status": "accepted",
        "message": "AI一括解析リクエストを受け付けました。",
        "process": spawn_info,
    }


@app.post("/api/stop-ai")
async def api_stop_ai():
    res = _stop_script_if_running("ai_analysis")
    return {
        "status": "ok",
        "message": "AI解析の停止処理を実行しました。",
        "process": res,
    }


# Auth & health endpoints
@app.post("/api/logout")
async def api_logout():
    return {"status": "ok", "message": "ログアウトしました。"}


@app.get("/api/health")
async def api_health():
    db_path = _get_db_path()
    db_exists = os.path.exists(db_path)
    tables: List[str] = []
    if db_exists:
        try:
            with _connect_db(db_path) as conn:
                tables = _list_tables(conn)
        except Exception:
            tables = []
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "db_path": db_path,
        "db_exists": db_exists,
        "tables": tables,
    }


# Security monitoring & IPS management endpoints
@app.get("/api/security/status")
async def api_security_status():
    events_count = 0
    blocked_count = 0
    try:
        with _connect_db() as conn:
            _ensure_security_tables(conn)
            r1 = conn.execute("SELECT COUNT(*) AS cnt FROM security_events").fetchone()
            r2 = conn.execute("SELECT COUNT(*) AS cnt FROM blocked_ips").fetchone()
            events_count = int(r1["cnt"]) if r1 else 0
            blocked_count = int(r2["cnt"]) if r2 else 0
    except Exception:
        pass
    return {
        "waf_enabled": True,
        "ids_enabled": True,
        "ips_enabled": True,
        "security_events_total": events_count,
        "blocked_ips_total": blocked_count,
    }


@app.get("/api/security/events")
async def api_security_events(limit: int = Query(default=50, ge=1, le=500)):
    try:
        with _connect_db() as conn:
            _ensure_security_tables(conn)
            rows = conn.execute(
                "SELECT * FROM security_events ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return {"events": [dict(r) for r in rows]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/security/block-ip")
async def api_security_block_ip(request: Request):
    body = await request.json()
    ip = str(body.get("ip", "")).strip()
    reason = str(body.get("reason", "Manual IPS block")).strip()
    ttl = body.get("ttl_seconds")
    if not ip:
        raise HTTPException(status_code=400, detail="ip is required")
    record = _block_ip(ip, reason, _parse_int_safe(ttl, 0) if ttl is not None else None)
    return {"status": "blocked", "record": record}


@app.post("/api/security/unblock-ip")
async def api_security_unblock_ip(request: Request):
    body = await request.json()
    ip = str(body.get("ip", "")).strip()
    if not ip:
        raise HTTPException(status_code=400, detail="ip is required")
    removed = _unblock_ip(ip)
    return {"status": "ok", "ip": ip, "removed": removed}


@app.get("/login")
async def redirect_login():
    return RedirectResponse(url="/login.html")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)