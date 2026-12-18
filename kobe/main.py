import json
import os
import re
import time
import traceback
import uuid
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Literal, Optional, Pattern, Set, Tuple

import resend
import uvicorn
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.base import BaseHTTPMiddleware
from supabase import Client

from ai import KOBE_ORG_STRUCTURE, IntegratedAnalysisEngine
from database import get_supabase_admin_client, get_supabase_client
from stop_flag import request_stop_ai, request_stop_x
from x import *

try:
    import redis  # type: ignore
except ImportError:
    redis = None


# =====================================================================
# システム定義（精製フィルター位置づけ・前提注記 / AND条件固定）
# =====================================================================
SEARCH_MATCH_MODE: Literal["and"] = "and"
FILTER_ROLE_DESCRIPTION = (
    "精製フィルター（SNSノイズから神戸市2026年10月組織の施策対応可能シグナルを抽出・AND条件固定）"
)
SAMPLING_NOTE_TEXT = (
    "SNS投稿から抽出された初期シグナルであり、サイレントマジョリティを含む全市民の世論比率を示すものではありません。"
)


# =====================================================================
# テスト用投稿文（posts_test）＆ キーワード抽出・AND検索ヘルパー
# =====================================================================
POSTS_TEST: List[str] = [
    "今日所用で兵庫県県庁行ったら左翼のジジイとババアが歩道と歩道橋占拠してやめろ〜ってやってたけど県庁の業務を妨害し近隣の会社にも住民の騒音、どうせ道路の使用許可も取ってない",
    "またもや六甲トンネル下ってきた交差点で事故ほんまに危険⚠️午前8時って通学の時間で神戸市バスに追突なんでトラックを通行禁止にしないのか？トンネル抜けたら標高500mそこから",
    "人口減少は兵庫県神戸市が全国No.1。札幌市や川崎市に追い抜かれて全国5位から全国🐭ワースト1位に輝いた。市民としてメリットとデメリットの両方の感情ありますね!?仕方がないけど",
    "神戸を盛り上げようが話題やけど、ぶっちゃけパイ山があって東急ハンズがあって駅にオーパがあって神戸阪急がそごうで神戸阪急はハーバーランドにあった時代に戻してほしいですね。",
    "@div86621833 工事費が安価なモノレールや新交通システムは、つくばエクスプレスみたいに、簡単に本数や両数を増やせないので、舎人ライナーや、神戸ポートライナーみたいな 地獄",
    "@noiehoie @YouTube 阪神・淡路後の低金利時代に先行投資した防災・減災のインフラ整備の借金を含め、全体の県残高は４兆８１４１億円。長期金利が上昇しており、今後、多額の",
    "12日記者会見で齋藤知事が、大企業誘致補助金見直しに言及！日本共産党県議団だけが、唯一一貫して求めてきたこと。齋藤知事就任以降、補助率をこれまでの3%から、業種に応じて7",
    "寒い中の雨天で 神戸マラソン当日で 案の定投票率２８％とかいう低さで 現職・全組織票相手にかなりの善戦してますね しかも尼崎はずーっと左派が強い地域だし 有権者は見てないようで",
    "あんなにどこでも、走りながらも自撮りをしていた知事のマナー的な話は聞かなかったんですかね。齋藤元彦知事「携われた方々の思い傷つける」神戸マラソンでの抗議に苦言 スタート",
    "#斎藤元彦カルタ 【し】 写真撮影はマナーを守ってお願いします！#斎藤元彦 #神戸マラソン #神戸マラソン2026 https://t.co/U4qRkIAUcS",
]
posts_test = POSTS_TEST

DEFAULT_DETECT_KEYWORDS: List[str] = [
    "神戸", "神戸市", "東灘区", "灘区", "中央区", "兵庫区", "長田区",
    "須磨区", "垂水区", "北区", "西区", "三宮", "三ノ宮", "元町", "新長田",
    "ハーバーランド", "ポートライナー", "六甲トンネル", "県庁", "神戸マラソン",
    "不満", "改善", "要望", "問題", "危険", "道路", "インフラ",
    "渋滞", "混雑", "バス", "電車", "公園", "ゴミ", "子育て", "行政",
    "事故", "騒音", "人口減少", "補助金",
]

_AND_OPERATOR_RE = re.compile(r"(?:\s+(?:AND|and|OR|or|＆|&&)\s+|＆＆)")
_KEYWORD_SPLIT_RE = re.compile(r"[\s,、，\u3000]+")


def parse_and_keywords(query: Optional[str]) -> List[str]:
    """
    AND検索用のクエリ文字列をキーワードリストに分割する（重複除去・順序維持）。
    例: "神戸市 バス" / "神戸市,危険" / "神戸市、バス" / "神戸市 AND 危険"
    """
    raw = str(query or "").strip()
    if not raw:
        return []
    normalized = _AND_OPERATOR_RE.sub(" ", raw)
    parts = _KEYWORD_SPLIT_RE.split(normalized)
    keywords: List[str] = []
    for part in parts:
        token = part.strip()
        if token and token not in keywords:
            keywords.append(token)
    return keywords


def matches_all_keywords(text: Optional[str], keywords: List[str]) -> bool:
    """投稿文（post_text）が指定されたANDキーワードをすべて含む場合のみ True を返す"""
    raw = str(text or "").strip()
    valid_keywords = [str(k).strip() for k in (keywords or []) if str(k).strip()]
    if not raw or not valid_keywords:
        return False
    lowered = raw.lower()
    return all((kw in raw) or (kw.lower() in lowered) for kw in valid_keywords)


def match_keywords_in_text(
    text: Optional[str],
    keywords: Optional[List[str]] = None,
) -> List[str]:
    """投稿文（post_text）から一致するキーワードを抽出し、引っかかった順で返す"""
    raw = str(text or "").strip()
    if not raw:
        return []
    lowered = raw.lower()
    target_keywords = keywords if keywords is not None else DEFAULT_DETECT_KEYWORDS
    matched: List[str] = []
    for kw in target_keywords:
        k = str(kw or "").strip()
        if not k:
            continue
        if (k in raw) or (k.lower() in lowered):
            if k not in matched:
                matched.append(k)
    return matched


def filter_posts_by_keywords_and(
    posts: List[str],
    keywords: Optional[List[str]] = None,
    only_matched: bool = True,
) -> List[Dict[str, Any]]:
    """投稿文リストに対してAND条件（指定キーワードすべて一致）で照合し、条件に合う投稿を返す"""
    results: List[Dict[str, Any]] = []
    target_keywords = parse_and_keywords(" ".join(keywords)) if keywords else []

    for idx, raw_text in enumerate(posts or [], start=1):
        text = str(raw_text or "").strip()
        if not text:
            continue

        is_hit = matches_all_keywords(text, target_keywords) if target_keywords else True
        hit_keywords = (
            match_keywords_in_text(text, keywords=target_keywords + DEFAULT_DETECT_KEYWORDS)
            if is_hit
            else []
        )

        if only_matched and not is_hit:
            continue

        results.append(
            {
                "index": idx,
                "post_text": text,
                "matched_keywords": hit_keywords,
                "matched_count": len(hit_keywords),
            }
        )
    return results


# =====================================================================
# セキュリティ＆運用設定（環境変数で段階的に厳格化可能）
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent
SECURITY_LOG_PATH = Path(
    os.environ.get("SECURITY_LOG_PATH", str(BASE_DIR / "security_events.jsonl"))
)

# ステップ1: WAF モード ("monitor" = 記録のみ, "block" = 403で遮断)
WAF_MODE = os.environ.get("WAF_MODE", "monitor").lower()

# アプリ防御: レート制限＆リクエストボディ上限（デフォルト 1MB）
RATE_LIMIT_WINDOW_SEC = int(os.environ.get("RATE_LIMIT_WINDOW_SEC", "60"))
RATE_LIMIT_MAX_REQUESTS = int(os.environ.get("RATE_LIMIT_MAX_REQUESTS", "120"))
MAX_REQUEST_BODY_BYTES = int(os.environ.get("MAX_REQUEST_BODY_BYTES", str(1024 * 1024)))

# ステップ2: IDS 検知しきい値（直近 IDS_WINDOW_SEC 秒間）
IDS_WINDOW_SEC = int(os.environ.get("IDS_WINDOW_SEC", "60"))
IDS_401_THRESHOLD = int(os.environ.get("IDS_401_THRESHOLD", "8"))
IDS_WAF_THRESHOLD = int(os.environ.get("IDS_WAF_THRESHOLD", "5"))
IDS_ERROR_THRESHOLD = int(os.environ.get("IDS_ERROR_THRESHOLD", "15"))

# ステップ3: IPS 一時ブロック設定
IPS_ENABLED = os.environ.get("IPS_ENABLED", "false").lower() == "true"
IPS_BLOCK_DURATION_SEC = int(os.environ.get("IPS_BLOCK_DURATION_SEC", "300"))
REDIS_URL = os.environ.get("REDIS_URL", "").strip()

# 検証中に自分を締め出さないためのホワイトリスト（カンマ区切り）
WHITELIST_IPS: Set[str] = {
    ip.strip()
    for ip in os.environ.get("WHITELIST_IPS", "127.0.0.1,::1").split(",")
    if ip.strip()
}

# セキュリティ管理API用トークン
ADMIN_SECURITY_TOKEN = os.environ.get("ADMIN_SECURITY_TOKEN", "dev-admin-token")

# 既存画面・APIの互換性を保ちつつ、認証を必須化するフラグ（本番は "true" 推奨）
REQUIRE_AUTH_FOR_SENSITIVE_APIS = (
    os.environ.get("REQUIRE_AUTH_FOR_SENSITIVE_APIS", "false").lower() == "true"
)

# 内部エラー詳細をレスポンスに露出するかどうか（本番は "false" 推奨）
EXPOSE_ERROR_DETAILS = (
    os.environ.get("EXPOSE_ERROR_DETAILS", "false").lower() == "true"
)

APP_BASE_URL = os.environ.get(
    "APP_BASE_URL",
    "https://kobe-city.bid",
).rstrip("/")


def _parse_allowed_origins() -> List[str]:
    """CORS許可オリジン一覧を生成（未指定時は APP_BASE_URL とローカル開発URL）"""
    raw = os.environ.get("ALLOWED_ORIGINS", "").strip()
    if raw:
        return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
    defaults = [
        APP_BASE_URL,
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    return list(dict.fromkeys([u for u in defaults if u]))


ALLOWED_ORIGINS = _parse_allowed_origins()


# =====================================================================
# 構造化ログ（security_events.jsonl）＆ WAF 検査
# =====================================================================
@dataclass
class SecurityEvent:
    timestamp: str
    client_ip: str
    method: str
    path: str
    query: str
    user_agent: str
    status_code: int
    event_type: str
    rule_name: str = ""
    detail: str = ""


XSS_PATTERNS: List[Pattern[str]] = [
    re.compile(r"<\s*script\b", re.IGNORECASE),
    re.compile(r"javascript\s*:", re.IGNORECASE),
    re.compile(r"on(error|onload|onclick|mouseover)\s*=", re.IGNORECASE),
]

SQLI_PATTERNS: List[Pattern[str]] = [
    re.compile(
        r"(\bUNION\s+SELECT\b|\bSELECT\b.+\bFROM\b|\bDROP\s+TABLE\b|\bINSERT\s+INTO\b)",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(r"(--|/\*|\*/|;\s*(shutdown|xp_cmdshell))", re.IGNORECASE),
    re.compile(r"('\s*OR\s+'1'\s*=\s*'1'|\"\s*OR\s+\"1\"\s*=\s*\"1\")", re.IGNORECASE),
]

TRAVERSAL_PATTERNS: List[Pattern[str]] = [
    re.compile(r"(\.\./|\.\.\\|%2e%2e%2f|%2e%2e/)", re.IGNORECASE),
    re.compile(r"(/etc/passwd|/windows/win\.ini)", re.IGNORECASE),
]

SUSPICIOUS_UA_PATTERNS: List[Pattern[str]] = [
    re.compile(r"(sqlmap|nikto|nmap|masscan|acunetix|dirbuster|gobuster)", re.IGNORECASE),
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def extract_client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def write_security_event(event: SecurityEvent) -> None:
    SECURITY_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SECURITY_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")


def inspect_request_for_waf(
    path: str,
    query: str,
    headers: Dict[str, str],
    body_text: str,
) -> Optional[Tuple[str, str]]:
    ua = headers.get("user-agent", "")
    for pat in SUSPICIOUS_UA_PATTERNS:
        if pat.search(ua):
            return ("SUSPICIOUS_UA", f"User-Agent matched: {ua[:80]}")

    target_path_query = f"{path}?{query}" if query else path
    for pat in TRAVERSAL_PATTERNS:
        if pat.search(target_path_query) or pat.search(body_text):
            return ("PATH_TRAVERSAL", f"Path/Body matched traversal pattern on {path}")

    combined_input = f"{target_path_query}\n{body_text}"
    for pat in XSS_PATTERNS:
        if pat.search(combined_input):
            return ("XSS", f"XSS pattern detected on {path}")

    for pat in SQLI_PATTERNS:
        if pat.search(combined_input):
            return ("SQLI", f"SQLi pattern detected on {path}")

    return None


# =====================================================================
# IPS（インメモリ / Redis 一時ブロック）＆ IDS（ログ集計・異常検知）
# =====================================================================
class IPSBlockManager:
    def __init__(self, whitelist: Set[str], default_ttl: int = 300, redis_url: str = ""):
        self.whitelist = whitelist
        self.default_ttl = default_ttl
        self._memory_blocks: Dict[str, float] = {}
        self._redis_client: Optional[Any] = None

        if redis_url and redis is not None:
            try:
                client = redis.Redis.from_url(redis_url, decode_responses=True)
                client.ping()
                self._redis_client = client
            except Exception as exc:
                print(f"[IPS] Redis接続失敗のためインメモリブロックリストを使用します: {exc}")
                self._redis_client = None

    def _key(self, ip: str) -> str:
        return f"ips:blocked:{ip}"

    @staticmethod
    def _to_positive_int_ttl(ttl_val: Any) -> int:
        if isinstance(ttl_val, bool) or ttl_val is None:
            return 0
        if isinstance(ttl_val, (int, float)):
            return int(ttl_val) if ttl_val > 0 else 0
        if isinstance(ttl_val, (str, bytes)):
            try:
                parsed = int(float(ttl_val))
                return parsed if parsed > 0 else 0
            except (ValueError, TypeError):
                return 0
        return 0

    def is_blocked(self, ip: str) -> Tuple[bool, int]:
        if not IPS_ENABLED or ip in self.whitelist:
            return (False, 0)

        now = time.time()
        if self._redis_client is not None:
            try:
                raw_ttl = self._redis_client.ttl(self._key(ip))
                ttl_sec = self._to_positive_int_ttl(raw_ttl)
                if ttl_sec > 0:
                    return (True, ttl_sec)
                return (False, 0)
            except Exception as exc:
                print(f"[IPS] Redis TTL確認エラー（インメモリへフォールバック）: {exc}")

        exp = self._memory_blocks.get(ip)
        if exp is None:
            return (False, 0)
        if exp <= now:
            del self._memory_blocks[ip]
            return (False, 0)
        return (True, int(exp - now))

    def block_ip(self, ip: str, reason: str, duration_sec: Optional[int] = None) -> bool:
        if ip in self.whitelist:
            print(f"[IPS] ホワイトリスト対象IPのためブロックをスキップ: {ip} ({reason})")
            return False

        ttl = duration_sec or self.default_ttl
        now = time.time()
        if self._redis_client is not None:
            try:
                self._redis_client.setex(self._key(ip), ttl, reason)
            except Exception as exc:
                print(f"[IPS] Redis ブロック保存エラー（インメモリへフォールバック）: {exc}")
                self._memory_blocks[ip] = now + ttl
        else:
            self._memory_blocks[ip] = now + ttl

        write_security_event(
            SecurityEvent(
                timestamp=utc_now_iso(),
                client_ip=ip,
                method="SYSTEM",
                path="/ips/block",
                query="",
                user_agent="SecurityIPS",
                status_code=403,
                event_type="ips_block",
                rule_name="IPS_TEMP_BLOCK",
                detail=f"Blocked for {ttl}s. Reason: {reason}",
            )
        )
        print(f"🚫 [IPS ALERT] IP {ip} を {ttl}秒間ブロックしました（理由: {reason}）")
        return True

    def unblock_ip(self, ip: str) -> None:
        if self._redis_client is not None:
            try:
                self._redis_client.delete(self._key(ip))
            except Exception as exc:
                print(f"[IPS] Redis ブロック解除エラー: {exc}")
        self._memory_blocks.pop(ip, None)
        print(f"✅ [IPS] IP {ip} のブロックを解除しました")

    def list_blocked_ips(self) -> Dict[str, int]:
        now = time.time()
        result: Dict[str, int] = {}
        if self._redis_client is not None:
            try:
                for k in self._redis_client.scan_iter(match="ips:blocked:*"):
                    key_str = str(k)
                    ip = key_str.replace("ips:blocked:", "", 1)
                    raw_ttl = self._redis_client.ttl(key_str)
                    ttl_sec = self._to_positive_int_ttl(raw_ttl)
                    if ttl_sec > 0:
                        result[ip] = ttl_sec
                return result
            except Exception as exc:
                print(f"[IPS] Redis 一覧取得エラー（インメモリへフォールバック）: {exc}")

        expired = [ip for ip, exp in self._memory_blocks.items() if exp <= now]
        for ip in expired:
            del self._memory_blocks[ip]
        for ip, exp in self._memory_blocks.items():
            result[ip] = int(exp - now)
        return result


class IDSEngine:
    def __init__(
        self,
        log_path: Path = SECURITY_LOG_PATH,
        window_sec: int = IDS_WINDOW_SEC,
        ips_manager: Optional[IPSBlockManager] = None,
    ):
        self.log_path = log_path
        self.window_sec = window_sec
        self.ips_manager = ips_manager
        self._last_pos = 0
        self._alerted_keys: Set[str] = set()
        self._401_by_ip: Dict[str, Deque[float]] = defaultdict(deque)
        self._waf_by_ip: Dict[str, Deque[float]] = defaultdict(deque)
        self._err_by_ip: Dict[str, Deque[float]] = defaultdict(deque)

    @staticmethod
    def _prune(dq: Deque[float], cutoff: float) -> None:
        while dq and dq[0] < cutoff:
            dq.popleft()

    def _emit_alert(self, alert_type: str, ip: str, count: int, message: str) -> None:
        bucket = int(time.time() // max(1, self.window_sec // 2))
        dedup_key = f"{alert_type}:{ip}:{bucket}"
        if dedup_key in self._alerted_keys:
            return
        self._alerted_keys.add(dedup_key)

        print(f"⚠️ [IDS ALERT][{alert_type}] IP={ip} count={count} in {self.window_sec}s - {message}")
        if self.ips_manager is not None and IPS_ENABLED:
            self.ips_manager.block_ip(ip=ip, reason=f"IDS:{alert_type} ({message})")

    def poll_and_analyze(self) -> List[Dict[str, Any]]:
        if not self.log_path.exists():
            return []

        file_size = self.log_path.stat().st_size
        if file_size < self._last_pos:
            self._last_pos = 0

        new_events: List[Dict[str, Any]] = []
        with self.log_path.open("r", encoding="utf-8") as f:
            f.seek(self._last_pos)
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    new_events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
            self._last_pos = f.tell()

        now = time.time()
        cutoff = now - self.window_sec

        for ev in new_events:
            ip = str(ev.get("client_ip") or "unknown")
            ev_type = str(ev.get("event_type") or "")
            status = int(ev.get("status_code") or 0)

            if ev_type == "auth_fail" or status == 401:
                self._401_by_ip[ip].append(now)
            if ev_type == "waf_hit":
                self._waf_by_ip[ip].append(now)
            if status >= 400:
                self._err_by_ip[ip].append(now)

        alerts_triggered: List[Dict[str, Any]] = []
        all_ips = set(self._401_by_ip.keys()) | set(self._waf_by_ip.keys()) | set(self._err_by_ip.keys())

        for ip in all_ips:
            self._prune(self._401_by_ip[ip], cutoff)
            self._prune(self._waf_by_ip[ip], cutoff)
            self._prune(self._err_by_ip[ip], cutoff)

            c401 = len(self._401_by_ip[ip])
            cwaf = len(self._waf_by_ip[ip])
            cerr = len(self._err_by_ip[ip])

            if c401 >= IDS_401_THRESHOLD:
                msg = f"短時間の401認証失敗連発 ({c401}回)"
                self._emit_alert("BRUTE_FORCE_401", ip, c401, msg)
                alerts_triggered.append({"type": "BRUTE_FORCE_401", "ip": ip, "count": c401})

            if cwaf >= IDS_WAF_THRESHOLD:
                msg = f"WAF不審パターン検知が急増 ({cwaf}回)"
                self._emit_alert("WAF_SPIKE", ip, cwaf, msg)
                alerts_triggered.append({"type": "WAF_SPIKE", "ip": ip, "count": cwaf})

            if cerr >= IDS_ERROR_THRESHOLD:
                msg = f"4xx/5xxエラー急増・スキャンの疑い ({cerr}回)"
                self._emit_alert("SCAN_ERROR_SPIKE", ip, cerr, msg)
                alerts_triggered.append({"type": "SCAN_ERROR_SPIKE", "ip": ip, "count": cerr})

        return alerts_triggered


class SecurityDefenseMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, ips_manager: IPSBlockManager, ids_engine: IDSEngine):
        super().__init__(app)
        self.ips_manager = ips_manager
        self.ids_engine = ids_engine
        self._rate_buckets: Dict[str, Deque[float]] = defaultdict(deque)

    def _check_rate_limit(self, ip: str) -> bool:
        if ip in WHITELIST_IPS:
            return True
        now = time.time()
        cutoff = now - RATE_LIMIT_WINDOW_SEC
        dq = self._rate_buckets[ip]
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= RATE_LIMIT_MAX_REQUESTS:
            return False
        dq.append(now)
        return True

    @staticmethod
    def _apply_security_headers(response, is_https: bool) -> None:
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self' 'unsafe-inline' https:; "
            "style-src 'self' 'unsafe-inline' https:; img-src 'self' data: https:; "
            "connect-src 'self' https:;"
        )
        if is_https:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"

    async def dispatch(self, request: Request, call_next):
        client_ip = extract_client_ip(request)
        path = request.url.path
        query = str(request.url.query or "")
        headers_dict = {k.lower(): v for k, v in request.headers.items()}
        is_https = (
            request.url.scheme == "https"
            or headers_dict.get("x-forwarded-proto", "").lower() == "https"
        )

        blocked, retry_after = self.ips_manager.is_blocked(client_ip)
        if blocked:
            resp = JSONResponse(
                status_code=403,
                content={"detail": "Access temporarily blocked by IPS.", "retry_after_sec": retry_after},
                headers={"Retry-After": str(retry_after)},
            )
            self._apply_security_headers(resp, is_https)
            return resp

        content_length_raw = headers_dict.get("content-length")
        if content_length_raw and content_length_raw.isdigit():
            if int(content_length_raw) > MAX_REQUEST_BODY_BYTES and client_ip not in WHITELIST_IPS:
                resp = JSONResponse(status_code=413, content={"detail": "Request body too large."})
                self._apply_security_headers(resp, is_https)
                return resp

        if not self._check_rate_limit(client_ip):
            write_security_event(
                SecurityEvent(
                    timestamp=utc_now_iso(),
                    client_ip=client_ip,
                    method=request.method,
                    path=path,
                    query=query,
                    user_agent=headers_dict.get("user-agent", ""),
                    status_code=429,
                    event_type="rate_limit",
                    rule_name="RATE_LIMIT_EXCEEDED",
                    detail=f"Exceeded {RATE_LIMIT_MAX_REQUESTS} req/{RATE_LIMIT_WINDOW_SEC}s",
                )
            )
            self.ids_engine.poll_and_analyze()
            resp = JSONResponse(status_code=429, content={"detail": "Too many requests."})
            self._apply_security_headers(resp, is_https)
            return resp

        body_bytes = await request.body()
        if len(body_bytes) > MAX_REQUEST_BODY_BYTES and client_ip not in WHITELIST_IPS:
            resp = JSONResponse(status_code=413, content={"detail": "Request body too large."})
            self._apply_security_headers(resp, is_https)
            return resp

        body_text = body_bytes.decode("utf-8", errors="ignore")[:4096] if body_bytes else ""

        waf_hit = inspect_request_for_waf(path=path, query=query, headers=headers_dict, body_text=body_text)
        if waf_hit is not None:
            rule_name, detail = waf_hit
            should_block = (WAF_MODE == "block") and (client_ip not in WHITELIST_IPS)
            status_for_log = 403 if should_block else 200

            write_security_event(
                SecurityEvent(
                    timestamp=utc_now_iso(),
                    client_ip=client_ip,
                    method=request.method,
                    path=path,
                    query=query,
                    user_agent=headers_dict.get("user-agent", ""),
                    status_code=status_for_log,
                    event_type="waf_hit",
                    rule_name=rule_name,
                    detail=f"mode={WAF_MODE} | {detail}",
                )
            )
            self.ids_engine.poll_and_analyze()

            if should_block:
                resp = JSONResponse(
                    status_code=403,
                    content={"detail": "Request blocked by WAF.", "rule": rule_name},
                )
                self._apply_security_headers(resp, is_https)
                return resp

        response = await call_next(request)
        self._apply_security_headers(response, is_https)

        ev_type = "access"
        if response.status_code == 401:
            ev_type = "auth_fail"
        elif response.status_code >= 400:
            ev_type = "http_error"

        write_security_event(
            SecurityEvent(
                timestamp=utc_now_iso(),
                client_ip=client_ip,
                method=request.method,
                path=path,
                query=query,
                user_agent=headers_dict.get("user-agent", ""),
                status_code=response.status_code,
                event_type=ev_type,
                detail=f"status={response.status_code}",
            )
        )
        self.ids_engine.poll_and_analyze()
        return response


# =====================================================================
# FastAPI アプリ初期化・エラー隠蔽・認証依存関係
# =====================================================================
ips_manager = IPSBlockManager(
    whitelist=WHITELIST_IPS,
    default_ttl=IPS_BLOCK_DURATION_SEC,
    redis_url=REDIS_URL,
)
ids_engine = IDSEngine(
    log_path=SECURITY_LOG_PATH,
    window_sec=IDS_WINDOW_SEC,
    ips_manager=ips_manager,
)

app = FastAPI(
    title="Unmute City Backend",
    description=(
        "ノイズだらけのSNS投稿を、2026年10月現在の神戸市組織と施策レバーに照らして"
        "「行政がすぐ扱える初期シグナル」へ精製するフィルターAPI（AND条件固定）"
    ),
    version="1.2.2-and",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

_allow_all_origins = "*" in ALLOWED_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if _allow_all_origins else ALLOWED_ORIGINS,
    allow_credentials=not _allow_all_origins,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Admin-Token"],
)
app.add_middleware(SecurityDefenseMiddleware, ips_manager=ips_manager, ids_engine=ids_engine)

supabase: Client = get_supabase_client()
x_client = KobeMultiCSVAnalyzer()
RESEND_FROM = os.environ.get(
    "RESEND_FROM_EMAIL",
    "神戸市SNS分析ダッシュボード <info@kobe-city.bid>",
)
ENABLE_SIGNUP_PAGE = os.environ.get("ENABLE_SIGNUP_PAGE", "false").lower() == "true"


def safe_error_detail(exc: Exception, fallback_message: str) -> str:
    if EXPOSE_ERROR_DETAILS:
        return f"{fallback_message}: {str(exc)}"
    return fallback_message


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    print("========== 未処理例外発生 ==========")
    traceback.print_exc()
    print("====================================")
    return JSONResponse(
        status_code=500,
        content={"detail": safe_error_detail(exc, "サーバー内部エラーが発生しました。")},
    )


def _extract_bearer_token(authorization: Optional[str]) -> Optional[str]:
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
        return token or None
    return None


def _verify_supabase_token(token: str) -> Dict[str, Any]:
    user_res = supabase.auth.get_user(token)
    authed_user = getattr(user_res, "user", None)
    user_id = getattr(authed_user, "id", None)
    if not user_id:
        raise HTTPException(status_code=401, detail="認証トークンが無効または期限切れです。")
    return {
        "id": str(user_id),
        "email": getattr(authed_user, "email", None),
    }


def require_authenticated_user(
    authorization: Optional[str] = Header(None),
) -> Optional[Dict[str, Any]]:
    token = _extract_bearer_token(authorization)
    if not token:
        if REQUIRE_AUTH_FOR_SENSITIVE_APIS:
            raise HTTPException(status_code=401, detail="認証が必要です。")
        return None

    try:
        return _verify_supabase_token(token)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=401, detail="認証に失敗しました。")


def _verify_security_admin(token: Optional[str]) -> None:
    if not token or token != ADMIN_SECURITY_TOKEN:
        raise HTTPException(status_code=403, detail="Forbidden")


# =====================================================================
# 入力モデル（Pydantic 厳格化・文字数制限・不正フィールド拒否 / AND固定）
# =====================================================================
class StrictBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class IssueCatalogCreate(StrictBaseModel):
    history_id: Optional[str] = Field(default=None, max_length=64)
    main_category: str = Field(..., min_length=1, max_length=100)
    sub_category: str = Field(..., min_length=1, max_length=100)
    detail_category: str = Field(..., min_length=1, max_length=150)
    ai_summary: str = Field(..., min_length=1, max_length=2000)
    total_priority_score: int = Field(..., ge=0, le=10000)


class UserSchema(StrictBaseModel):
    name: Optional[str] = Field(default="", max_length=100)
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=6, max_length=256)


class SignupSchema(StrictBaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=8, max_length=256)


class PostCreate(StrictBaseModel):
    post_text: str = Field(..., min_length=1, max_length=5000)
    platform: str = Field(default="WebDashboard", min_length=1, max_length=50)


class JudgeTextRequest(StrictBaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


class PasswordResetSchema(StrictBaseModel):
    new_password: str = Field(..., min_length=8, max_length=256)
    access_token: Optional[str] = Field(default=None, max_length=4096)


class PasswordResetRequestSchema(StrictBaseModel):
    email: str = Field(..., min_length=3, max_length=254)


class CollectionRequest(StrictBaseModel):
    tags: List[str] = Field(default_factory=list, max_length=20)
    mode: Literal["and"] = "and"
    target_total: int = Field(default=100, ge=1, le=100)

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, v: List[str]) -> List[str]:
        cleaned: List[str] = []
        for tag in v:
            t = str(tag).strip()
            if not t:
                continue
            if len(t) > 60:
                raise ValueError("各タグは60文字以内で指定してください。")
            cleaned.append(t)
        return cleaned


class UnblockIPRequest(StrictBaseModel):
    ip: str = Field(..., min_length=3, max_length=64)


# =====================================================================
# テキストノイズ・URL・ニュース/外部話題・スパム・重複除外ヘルパー
# =====================================================================
_URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|t\.co/\S+|youtu\.be/\S+|youtube\.com/\S+)",
    re.IGNORECASE,
)
_MENTION_OR_TAG_RE = re.compile(r"[@＠]\S+|[#＃]\S+")
_MEANINGFUL_CHAR_RE = re.compile(r"[ぁ-んァ-ヶ一-龥A-Za-z0-9]")

_NEWS_AND_EXTERNAL_KW: Tuple[str, ...] = (
    "【速報】",
    "速報",
    "#yahooニュース",
    "yahooニュース",
    "#newsdigest",
    "newsdigest",
    "@youtube",
    "youtubeより",
    "切り抜き",
    "告発",
    "緊急告発",
    "市長選",
    "知事",
    "選挙",
    "期日前投票",
    "熊本市長選挙",
    "東大和市議会",
    "桜井誠",
    "在特会",
    "日本第一党",
)

_NEWS_AND_EXTERNAL_RE = re.compile(
    r"(【\s*速報\s*】|yahoo\s*ニュース|newsdigest|youtube\.com|youtu\.be|@youtube|"
    r"市長選|知事選|市議選|衆院選|参院選|期日前投票|切り抜き|告発)",
    re.IGNORECASE,
)

_SPAM_OR_NOISE_KW: Tuple[str, ...] = (
    "無料プレゼント",
    "懸賞",
    "rtで応募",
    "フォロー＆rt",
    "フォロー&rt",
    "副業",
    "稼げる",
    "月収",
    "即日入金",
    "案件紹介",
    "アフィリエイト",
    "クーポンコード",
    "初回限定",
    "限定特価",
    "キャバクラ",
    "ガールズバー",
    "風俗",
    "パチンコ",
    "オンラインカジノ",
    "競馬予想",
    "競艇予想",
    "投資サロン",
    "仮想通貨",
)

_YAJI_OR_INCIDENT_RE = re.compile(
    r"(逮捕|容疑|胸ぐら|書類送検|元気やないか|働けや|知らんけど)"
)


def _collect_item_text(item: Any) -> str:
    """dict またはオブジェクトから判定対象テキストをまとめて取り出す"""
    if isinstance(item, dict):
        fields = [
            item.get("post_text"),
            item.get("text"),
            item.get("content"),
            item.get("body"),
            item.get("title"),
            item.get("summary"),
            item.get("ai_summary"),
            item.get("reason"),
            item.get("source_type"),
            item.get("signal_type"),
        ]
    else:
        fields = [
            getattr(item, "post_text", None),
            getattr(item, "text", None),
            getattr(item, "content", None),
            getattr(item, "body", None),
            getattr(item, "title", None),
            getattr(item, "summary", None),
            getattr(item, "ai_summary", None),
            getattr(item, "reason", None),
            getattr(item, "source_type", None),
            getattr(item, "signal_type", None),
        ]
    return "\n".join(str(f).strip() for f in fields if f is not None and str(f).strip())


def is_filtered_noise_text(text: str) -> Tuple[bool, str]:
    """URLを含む投稿やニュース・外部話題・スパム・野次・無意味投稿を弾く（除外なら (True, reason)）"""
    raw = str(text or "").strip()
    if not raw:
        return True, "empty_text"

    if _URL_RE.search(raw):
        return True, "contains_url"

    if len(_MEANINGFUL_CHAR_RE.findall(raw)) < 2:
        return True, "no_meaningful_text"

    lowered = raw.lower()

    if _NEWS_AND_EXTERNAL_RE.search(raw):
        return True, "news_or_external_pattern"

    for kw in _NEWS_AND_EXTERNAL_KW:
        if kw in lowered:
            return True, f"news_or_external_kw:{kw}"

    if re.search(r"(?<![a-z0-9])pr(?![a-z0-9])", lowered):
        return True, "pr_keyword"

    for kw in _SPAM_OR_NOISE_KW:
        if kw in lowered:
            return True, f"spam_kw:{kw}"

    if _YAJI_OR_INCIDENT_RE.search(raw):
        return True, "incident_or_yaji"

    body_no_tags = _MENTION_OR_TAG_RE.sub("", raw).strip()
    if len(body_no_tags) < 4 and ("#" in raw or "＃" in raw or "@" in raw or "＠" in raw):
        return True, "tag_only_post"

    return False, ""


def is_excluded_web_item(item: Any) -> Tuple[bool, str]:
    """Webサイトに表示しない投稿（URLあり / ニュース・外部話題 / ノイズ）なら (True, reason) を返す"""
    combined = _collect_item_text(item)
    return is_filtered_noise_text(combined)


def _extract_sns_post_text(row: Dict[str, Any]) -> str:
    """ai_analysis_results の行から結合された sns_posts の本文を安全に抽出する"""
    post_obj = row.get("sns_posts")
    if isinstance(post_obj, dict):
        return str(post_obj.get("post_text") or "")
    if isinstance(post_obj, list) and post_obj:
        first = post_obj[0]
        if isinstance(first, dict):
            return str(first.get("post_text") or "")
    return ""


def _filter_noise_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """辞書リストからURL・ニュース/外部話題・スパム・ノイズ投稿を除外する"""
    if not isinstance(items, list):
        return []
    kept: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        noisy, _ = is_excluded_web_item(item)
        if noisy:
            continue
        kept.append(item)
    return kept


def _sanitize_report_payload(report: Any) -> Any:
    """レポート辞書内に含まれる投稿リストにもWeb除外・重複除去を適用する"""
    if not isinstance(report, dict):
        return report

    sanitized = dict(report)
    list_keys = ("items", "posts", "complaints", "signals", "entries")
    for key in list_keys:
        val = sanitized.get(key)
        if isinstance(val, list):
            dict_items = [x for x in val if isinstance(x, dict)]
            cleaned = deduplicate_similar_items(_filter_noise_items(dict_items), threshold=0.75)
            sanitized[key] = cleaned
            if key == "items" and "count" in sanitized and isinstance(sanitized["count"], int):
                sanitized["count"] = len(cleaned)
    return sanitized


_SIMILARITY_STOP_CHARS_RE = re.compile(r"[\s\W_]+", flags=re.UNICODE)
_URL_MENTION_HASHTAG_RE = re.compile(r"(https?://\S+|@[\w_]+|#[\w -ヿ一-龯]+)")


def _normalize_similarity_text(text: str) -> str:
    if not text:
        return ""
    stripped = _URL_MENTION_HASHTAG_RE.sub(" ", str(text).lower())
    return _SIMILARITY_STOP_CHARS_RE.sub("", stripped).strip()


def _char_bigrams(norm_text: str) -> Set[str]:
    if not norm_text:
        return set()
    if len(norm_text) == 1:
        return {norm_text}
    return {norm_text[i : i + 2] for i in range(len(norm_text) - 1)}


def _compute_text_similarity(text_a: str, text_b: str) -> float:
    norm_a = _normalize_similarity_text(text_a)
    norm_b = _normalize_similarity_text(text_b)
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0

    shorter, longer = (norm_a, norm_b) if len(norm_a) <= len(norm_b) else (norm_b, norm_a)
    if len(shorter) >= 8 and shorter in longer:
        ratio = len(shorter) / len(longer)
        return 0.92 if ratio >= 0.65 else 0.78

    grams_a = _char_bigrams(norm_a)
    grams_b = _char_bigrams(norm_b)
    if not grams_a or not grams_b:
        return 0.0

    overlap = len(grams_a & grams_b)
    return (2.0 * overlap) / (len(grams_a) + len(grams_b))


def deduplicate_similar_items(
    items: List[Dict[str, Any]],
    threshold: float = 0.75,
) -> List[Dict[str, Any]]:
    """本文・要約が類似する重複投稿を除外し、代表的な1件のみを残す"""
    if not isinstance(items, list):
        return []

    unique_items: List[Dict[str, Any]] = []
    seen_signatures: List[str] = []

    for item in items:
        if not isinstance(item, dict):
            continue
        combined = " ".join(
            part
            for part in [
                str(item.get("post_text") or item.get("title") or "").strip(),
                str(item.get("summary") or item.get("ai_summary") or "").strip(),
            ]
            if part
        ).strip()
        norm_sig = _normalize_similarity_text(combined)
        if not norm_sig:
            unique_items.append(item)
            continue

        is_similar = any(
            _compute_text_similarity(norm_sig, existing_sig) >= threshold
            for existing_sig in seen_signatures
        )
        if not is_similar:
            seen_signatures.append(norm_sig)
            unique_items.append(item)

    return unique_items


def _run_search_items_and(
    q: str,
    bureau: Optional[str] = None,
    unit: Optional[str] = None,
) -> Tuple[str, List[str], List[Dict[str, Any]]]:
    """AND条件のみでキーワード検索を実行し、(表示用クエリ, ANDキーワード一覧, 抽出投稿リスト) を返す"""
    cleaned_q = str(q or "").strip()
    if not cleaned_q:
        raise HTTPException(status_code=400, detail="検索キーワードを入力してください。")

    and_keywords = parse_and_keywords(cleaned_q)
    if not and_keywords:
        raise HTTPException(status_code=400, detail="有効な検索キーワードを入力してください。")

    engine = IntegratedAnalysisEngine()
    solvable_items = _filter_noise_items(
        engine.extract_policy_complaints(limit=None, bureau=bureau, unit=unit)
    )

    seen_texts = set()
    posts: List[Dict[str, Any]] = []

    for item in solvable_items:
        if not isinstance(item, dict):
            continue

        raw_text = item.get("post_text")
        text = str(raw_text).strip() if raw_text is not None else ""
        if not text:
            continue

        if not matches_all_keywords(text, and_keywords):
            continue
        if text in seen_texts:
            continue
        seen_texts.add(text)

        likes_val = item.get("likes_count")
        likes_int = (
            int(float(likes_val))
            if isinstance(likes_val, (int, float, str)) and str(likes_val).strip()
            else 0
        )

        sentiment_val = item.get("sentiment_score")
        sentiment_float = (
            float(sentiment_val)
            if isinstance(sentiment_val, (int, float, str)) and str(sentiment_val).strip()
            else 0.0
        )

        priority_val = item.get("total_priority_score")
        priority_int = (
            int(float(priority_val))
            if isinstance(priority_val, (int, float, str)) and str(priority_val).strip()
            else 0
        )

        summary_val = item.get("ai_summary")
        summary_str = str(summary_val).strip() if summary_val else "（要約なし）"

        area_val = item.get("matched_area")
        ward_val = item.get("ward")
        cat_val = item.get("main_category")
        plat_val = item.get("platform")

        posts.append(
            {
                "id": item.get("id"),
                "summary": summary_str,
                "post_text": text,
                "matched_keywords": match_keywords_in_text(
                    text, keywords=and_keywords + DEFAULT_DETECT_KEYWORDS
                ),
                "matched_area": str(area_val) if area_val is not None else "",
                "ward": str(ward_val) if ward_val is not None else "",
                "responsible_bureau": item.get("responsible_bureau"),
                "responsible_unit": item.get("responsible_unit"),
                "likes": likes_int,
                "topic_key": str(cat_val) if cat_val else (str(plat_val) if plat_val else "X"),
                "collected_at": item.get("collected_at"),
                "sentiment_score": sentiment_float,
                "priority_score": priority_int,
            }
        )

    posts = deduplicate_similar_items(posts, threshold=0.75)
    return cleaned_q, and_keywords, posts


# =====================================================================
# セキュリティ運用管理エンドポイント
# =====================================================================
@app.post("/api/security/ids/scan")
def run_ids_scan(x_admin_token: Optional[str] = Header(None)):
    _verify_security_admin(x_admin_token)
    alerts = ids_engine.poll_and_analyze()
    return {"alerts": alerts, "blocked_ips": ips_manager.list_blocked_ips()}


@app.get("/api/security/ips/blocked")
def get_blocked_ips(x_admin_token: Optional[str] = Header(None)):
    _verify_security_admin(x_admin_token)
    return {"ips_enabled": IPS_ENABLED, "blocked_ips": ips_manager.list_blocked_ips()}


@app.post("/api/security/ips/unblock")
def unblock_ip(payload: UnblockIPRequest, x_admin_token: Optional[str] = Header(None)):
    _verify_security_admin(x_admin_token)
    ips_manager.unblock_ip(payload.ip)
    return {"message": f"Unblocked {payload.ip}", "blocked_ips": ips_manager.list_blocked_ips()}


# =====================================================================
# 静的ファイル・フロントエンド配信設定
# =====================================================================
STATIC_DIR = BASE_DIR / "static"
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

ALLOWED_STATIC_HTML = {
    "login.html",
    "reset.html",
    "main.html",
    "reset2.html",
    "signup.html",
    "delete.html",
}


def serve_static_html(filename: str):
    if filename not in ALLOWED_STATIC_HTML:
        raise HTTPException(status_code=404, detail="Requested page not found.")
    file_path = (STATIC_DIR / filename).resolve()
    if not file_path.is_relative_to(STATIC_DIR.resolve()) or not file_path.exists():
        raise HTTPException(status_code=404, detail=f"{filename} not found in static folder.")
    return FileResponse(str(file_path))


@app.get("/", include_in_schema=False)
def serve_root():
    return serve_static_html("login.html")


# =====================================================================
# 認証系 API
# =====================================================================
@app.post("/api/signup")
def signup(user: SignupSchema):
    try:
        response = supabase.auth.sign_up({
            "email": user.email,
            "password": user.password,
            "options": {"data": {"full_name": user.name}},
        })
        return {"message": "登録成功", "data": response}
    except Exception as e:
        raise HTTPException(status_code=400, detail=safe_error_detail(e, "ユーザー登録に失敗しました。"))


@app.get("/api/auth-config")
def get_auth_config():
    return {
        "supabase_url": os.environ.get("SUPABASE_URL", ""),
        "supabase_anon_key": os.environ.get("SUPABASE_KEY", ""),
    }


@app.post("/api/login")
def login(user: UserSchema):
    try:
        response = supabase.auth.sign_in_with_password({
            "email": user.email,
            "password": user.password,
        })
        return {"message": "ログイン成功", "data": response}
    except Exception as e:
        raise HTTPException(status_code=401, detail=safe_error_detail(e, "メールアドレスまたはパスワードが正しくありません。"))


@app.post("/api/logout")
def logout():
    return {"message": "ログアウトしました"}


@app.put("/api/users/password-reset")
def reset_password(
    data: PasswordResetSchema,
    authorization: Optional[str] = Header(None),
):
    token = data.access_token or _extract_bearer_token(authorization)
    if not token:
        raise HTTPException(
            status_code=401,
            detail="パスワード再設定には認証トークン（access_token）が必要です。",
        )

    try:
        authed = _verify_supabase_token(token)
        user_id = authed["id"]
        admin_supabase = get_supabase_admin_client()
        response = admin_supabase.auth.admin.update_user_by_id(
            user_id,
            {"password": data.new_password},
        )
        return {"message": "パスワードが正常に更新されました", "data": response}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=safe_error_detail(e, "パスワードの更新に失敗しました。"))


@app.post("/api/forgot-password")
def forgot_password(data: PasswordResetRequestSchema):
    try:
        resend.api_key = os.environ.get("RESEND_API_KEY", "")
        admin_supabase = get_supabase_admin_client()
        redirect_to = f"{APP_BASE_URL}/reset2.html"

        link_response = admin_supabase.auth.admin.generate_link({
            "type": "recovery",
            "email": data.email,
            "options": {
                "redirect_to": redirect_to,
            },
        })

        reset_link = None
        if isinstance(link_response, dict):
            props = link_response.get("properties") or {}
            reset_link = props.get("action_link") or link_response.get("action_link")
        else:
            props = getattr(link_response, "properties", None)
            reset_link = getattr(props, "action_link", None) or getattr(link_response, "action_link", None)

        if reset_link:
            params = {
                "from": RESEND_FROM,
                "to": [data.email],
                "subject": "【神戸市SNS分析ダッシュボード】パスワード再設定のご案内",
                "html": f"""
                    <div style="font-family: sans-serif; color: #333; padding: 20px; max-width: 600px; margin: 0 auto;">
                        <h2 style="color: #1a73e8;">パスワード再設定のご案内</h2>
                        <p>神戸市SNS分析ダッシュボードをご利用いただきありがとうございます。</p>
                        <p>パスワード再設定のリクエストを受け付けました。以下のボタンをクリックして設定してください。</p>
                        <p style="margin: 30px 0; text-align: center;">
                            <a href="{reset_link}" style="background-color: #1a73e8; color: #ffffff; padding: 12px 24px; text-decoration: none; border-radius: 6px; font-weight: bold; display: inline-block;">
                                パスワードを再設定する
                            </a>
                        </p>
                        <p style="font-size: 12px; color: #666;">※このリンクには有効期限があります。心当たりがない場合はこのメールを破棄してください。</p>
                    </div>
                """,
            }
            send_res = resend.Emails.send(params)  # type: ignore
            print(f"[RESEND] send_res={send_res}")
        else:
            print(f"[FORGOT_PASSWORD] reset_link is empty for {data.email}: {link_response}")

        return {"message": "パスワード再設定メールを送信しました"}

    except HTTPException:
        raise
    except Exception as e:
        print(f"Password reset error: {str(e)}")
        raise HTTPException(status_code=400, detail=safe_error_detail(e, "パスワード再設定メールの送信に失敗しました。"))


# =====================================================================
# 分析・精製フィルター・データ取得・履歴・キーワード API（AND条件固定）
# =====================================================================
@app.get("/api/posts/test")
def get_posts_test_matched(
    q: Optional[str] = Query(default=None, max_length=200, description="AND検索キーワード（空白・カンマ・AND区切りで複数指定可）"),
    only_matched: bool = Query(default=True, description="TrueならAND条件に一致した投稿のみ表示"),
):
    """posts_test の投稿文をAND条件（指定キーワードすべて一致）で照合して返す"""
    target_keywords = parse_and_keywords(q) if (q and q.strip()) else []

    matched_posts = filter_posts_by_keywords_and(
        POSTS_TEST,
        keywords=target_keywords,
        only_matched=only_matched,
    )
    return {
        "source": "posts_test",
        "match_mode": "and",
        "keywords": target_keywords,
        "only_matched": only_matched,
        "count": len(matched_posts),
        "posts_test": [item["post_text"] for item in matched_posts],
        "posts": matched_posts,
    }


@app.post("/api/collect")
async def trigger_collection(
    background_tasks: BackgroundTasks,
    req: Optional[CollectionRequest] = None,
    _user: Optional[Dict[str, Any]] = Depends(require_authenticated_user),
):
    tags = req.tags if req and req.tags else ["神戸", "三宮", "道路", "不満"]
    mode: Literal["and"] = "and"
    target_total = max(1, min(int(req.target_total), 100)) if req else 100

    def run_pipeline():
        print(f"=== 【x.py 連携】タグ収集開始 (モード: AND固定, 上限: {target_total}件, タグ: {tags}) ===")
        try:
            x_client.run_scan_with_tags(tags=tags, mode=mode, target_total=target_total)
        except Exception as e:
            print(f"💥 X収集パイプライン実行エラー: {e}")

        print("=== 【ai.py 連携】収集完了後のSNS精製フィルター自動開始（未分析全件対象） ===")
        try:
            ai_engine = IntegratedAnalysisEngine()
            ai_engine.analyze_and_classify_posts(limit=None)
        except Exception as e:
            print(f"💥 AI分析パイプライン実行エラー: {e}")

    background_tasks.add_task(run_pipeline)
    return {
        "message": f"タグ ({tags}) を用いた AND 条件でのXデータ収集（最大{target_total}件）とSNS精製フィルター（全件）を開始しました。",
        "tags": tags,
        "mode": "and",
        "target_total": target_total,
    }


@app.get("/api/kobe-issues/organizations")
def get_kobe_organizations():
    return {
        "as_of": "2026-10",
        "match_mode": "and",
        "filter_role": FILTER_ROLE_DESCRIPTION,
        "sampling_note": SAMPLING_NOTE_TEXT,
        "bureaus": list(KOBE_ORG_STRUCTURE.keys()),
        "organization_tree": KOBE_ORG_STRUCTURE,
    }


@app.post("/api/kobe-issues/judge")
def judge_single_kobe_issue(payload: JudgeTextRequest):
    try:
        engine = IntegratedAnalysisEngine()
        result = engine.judge_kobe_issue(payload.text)
        matched_keywords = match_keywords_in_text(payload.text)
        return {
            "filter_role": FILTER_ROLE_DESCRIPTION,
            "sampling_note": SAMPLING_NOTE_TEXT,
            "matched_keywords": matched_keywords,
            **result,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_error_detail(e, "単発テキストの精製判定に失敗しました。"))


@app.get("/api/kobe-issues")
def get_kobe_solvable_issues(
    limit: Optional[int] = Query(default=100, ge=1, le=1000),
    bureau: Optional[str] = Query(default=None, max_length=60, description="神戸市所管組織名（例: 建設局, 交通局, こども家庭局）"),
    unit: Optional[str] = Query(default=None, max_length=80, description="担当部・課・支所名（例: 道路管理課, 市バス経営課）"),
    q: Optional[str] = Query(default=None, max_length=200, description="AND検索キーワード（指定時はすべて含む投稿のみ抽出）"),
):
    """Webサイト表示用：URL・ニュース/外部話題・ノイズを除外し、AND条件で神戸市組織適合シグナルを返す"""
    try:
        and_keywords = parse_and_keywords(q) if (q and q.strip()) else []
        engine = IntegratedAnalysisEngine()
        raw_items = engine.extract_policy_complaints(limit=None if and_keywords else limit, bureau=bureau, unit=unit)
        filtered_items = _filter_noise_items(raw_items)
        if and_keywords:
            filtered_items = [
                item for item in filtered_items
                if matches_all_keywords(item.get("post_text"), and_keywords)
            ]
        issues = deduplicate_similar_items(filtered_items, threshold=0.75)
        if limit is not None:
            issues = issues[:limit]
        for item in issues:
            item["matched_keywords"] = match_keywords_in_text(
                item.get("post_text"),
                keywords=and_keywords + DEFAULT_DETECT_KEYWORDS if and_keywords else DEFAULT_DETECT_KEYWORDS,
            )
        return {
            "filter_role": FILTER_ROLE_DESCRIPTION,
            "sampling_note": SAMPLING_NOTE_TEXT,
            "match_mode": "and",
            "keywords": and_keywords,
            "count": len(issues),
            "bureau": bureau,
            "unit": unit,
            "items": issues,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_error_detail(e, "神戸市課題シグナルの取得に失敗しました。"))


@app.get("/api/kobe-issues/report")
def get_kobe_solvable_report(
    limit: Optional[int] = Query(default=None, ge=1, le=2000),
    bureau: Optional[str] = Query(default=None, max_length=60),
    unit: Optional[str] = Query(default=None, max_length=80),
    use_llm_summary: bool = Query(default=True),
):
    """Webサイト表示用：URL・ニュース/外部話題を除外した集計・政策分析レポートを返す"""
    try:
        engine = IntegratedAnalysisEngine()
        report = engine.analyze_policy_complaints(
            limit=limit,
            bureau=bureau,
            unit=unit,
            use_llm_summary=use_llm_summary,
        )
        return _sanitize_report_payload(report)
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_error_detail(e, "神戸市政策レポートの生成に失敗しました。"))


@app.get("/api/issues")
def get_issues(
    history_id: Optional[str] = Query(default=None, max_length=64),
    bureau: Optional[str] = Query(default=None, max_length=60),
    unit: Optional[str] = Query(default=None, max_length=80),
    q: Optional[str] = Query(default=None, max_length=200),
):
    """Webサイト表示用：URL・ニュース/外部話題を除外し、AND条件で課題シグナルのみを返す"""
    try:
        and_keywords = parse_and_keywords(q) if (q and q.strip()) else []
        engine = IntegratedAnalysisEngine()
        items = _filter_noise_items(engine.extract_policy_complaints(limit=None, bureau=bureau, unit=unit))
        if history_id:
            items = [item for item in items if str(item.get("history_id") or "") == history_id]
        if and_keywords:
            items = [item for item in items if matches_all_keywords(item.get("post_text"), and_keywords)]
        deduped = deduplicate_similar_items(items, threshold=0.75)
        for item in deduped:
            item["matched_keywords"] = match_keywords_in_text(
                item.get("post_text"),
                keywords=and_keywords + DEFAULT_DETECT_KEYWORDS if and_keywords else DEFAULT_DETECT_KEYWORDS,
            )
        return deduped
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_error_detail(e, "課題データの取得に失敗しました。"))


@app.get("/api/analysis/{post_id}")
def get_analysis_result(post_id: int):
    if post_id <= 0:
        raise HTTPException(status_code=400, detail="不正な投稿IDです。")
    try:
        response = supabase.table("ai_analysis_results").select("*").eq("sns_post_id", post_id).execute()
        if not response.data:
            raise HTTPException(status_code=404, detail="Analysis result not found for this post.")
        return response.data[0]
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_error_detail(e, "分析結果の取得に失敗しました。"))


@app.get("/api/histories")
def get_chat_histories():
    try:
        response = (
            supabase.table("chat_histories")
            .select("id, query, created_at")
            .order("created_at", desc=True)
            .execute()
        )
        return response.data
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_error_detail(e, "履歴一覧の取得に失敗しました。"))


@app.delete("/api/history/{history_id}")
def delete_chat_history(
    history_id: str,
    _user: Optional[Dict[str, Any]] = Depends(require_authenticated_user),
):
    if not history_id or len(history_id) > 64 or not re.fullmatch(r"[A-Za-z0-9_-]+", history_id):
        raise HTTPException(status_code=400, detail="不正な履歴IDです。")
    try:
        response = supabase.table("chat_histories").delete().eq("id", history_id).execute()
        return {"message": "履歴を削除しました", "data": response.data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_error_detail(e, "履歴の削除に失敗しました。"))


@app.get("/api/ai-analyses/complaints")
def get_complaint_analyses(
    q: Optional[str] = Query(default=None, max_length=200, description="AND検索キーワード"),
):
    try:
        and_keywords = parse_and_keywords(q) if (q and q.strip()) else []
        response = (
            supabase.table("ai_analysis_results")
            .select(
                "id, is_valid_issue, post_type, sentiment_score, priority_score, analyzed_at, "
                "sns_posts(id, platform, post_text, likes_count, collected_at)"
            )
            .eq("post_type", "policy_complaint")
            .eq("is_valid_issue", True)
            .order("priority_score", desc=True)
            .execute()
        )
        rows = []
        for r in (response.data or []):
            if not isinstance(r, dict):
                continue
            post_body = _extract_sns_post_text(r)
            if is_filtered_noise_text(post_body)[0]:
                continue
            if and_keywords and not matches_all_keywords(post_body, and_keywords):
                continue
            rows.append(r)
        return {"match_mode": "and", "keywords": and_keywords, "complaints": rows}
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_error_detail(e, "不満分析データの取得に失敗しました。"))


@app.get("/api/ai-analyses")
def get_ai_analyses_with_posts(
    q: Optional[str] = Query(default=None, max_length=200, description="AND検索キーワード"),
):
    try:
        and_keywords = parse_and_keywords(q) if (q and q.strip()) else []
        response = (
            supabase.table("ai_analysis_results")
            .select(
                "id, is_valid_issue, sentiment_score, priority_score, analyzed_at, "
                "sns_posts(id, platform, post_text, likes_count, collected_at)"
            )
            .order("analyzed_at", desc=True)
            .execute()
        )
        rows = []
        for r in (response.data or []):
            if not isinstance(r, dict):
                continue
            post_body = _extract_sns_post_text(r)
            if is_filtered_noise_text(post_body)[0]:
                continue
            if and_keywords and not matches_all_keywords(post_body, and_keywords):
                continue
            rows.append(r)
        return {"match_mode": "and", "keywords": and_keywords, "analyses": rows}
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_error_detail(e, "AI分析一覧の取得に失敗しました。"))


# --- 個別HTMLファイル配信設定 ---
@app.get("/auth/callback", include_in_schema=False)
def serve_auth_callback():
    return serve_static_html("login.html")


@app.get("/login.html", include_in_schema=False)
def serve_login():
    return serve_static_html("login.html")


@app.get("/reset.html", include_in_schema=False)
def serve_reset():
    return serve_static_html("reset.html")


@app.get("/main.html", include_in_schema=False)
def serve_main_html():
    return serve_static_html("main.html")


@app.get("/app", include_in_schema=False)
def serve_app_dashboard():
    return serve_static_html("main.html")


@app.get("/app/{history_id}", include_in_schema=False)
def serve_app_history_dashboard(history_id: str):
    return serve_static_html("main.html")


@app.get("/reset2.html", include_in_schema=False)
def serve_reset2():
    return serve_static_html("reset2.html")


@app.get("/signup.html", include_in_schema=False)
def serve_signup():
    if not ENABLE_SIGNUP_PAGE:
        raise HTTPException(status_code=404, detail="Requested page not found.")
    return serve_static_html("signup.html")


@app.get("/delete.html")
async def delete_page():
    for candidate in [
        BASE_DIR / "delete.html",
        BASE_DIR / "templates" / "delete.html",
        BASE_DIR / "static" / "delete.html",
    ]:
        if candidate.is_file():
            return FileResponse(candidate)
    raise HTTPException(status_code=404, detail="delete.html not found")


# --- キーワード検索（AND条件固定）& Web表示用API ---
@app.get("/api/search/and")
def search_issues_and(
    q: str = Query(..., min_length=1, max_length=200, description="AND検索キーワード（空白・カンマ・AND区切りで複数指定可）"),
    bureau: Optional[str] = Query(default=None, max_length=60),
    unit: Optional[str] = Query(default=None, max_length=80),
):
    """指定されたすべてのキーワードを含む投稿のみを返すAND検索API"""
    try:
        cleaned_q, and_keywords, posts = _run_search_items_and(
            q=q,
            bureau=bureau,
            unit=unit,
        )
        history_id = str(uuid.uuid4())[:16]
        try:
            supabase.table("chat_histories").insert({
                "id": history_id,
                "query": f"AND: {' & '.join(and_keywords)}",
                "results": {"posts": posts},
            }).execute()
        except Exception as insert_err:
            print(f"History save error: {insert_err}")

        return {
            "filter_role": FILTER_ROLE_DESCRIPTION,
            "sampling_note": SAMPLING_NOTE_TEXT,
            "match_mode": "and",
            "query": cleaned_q,
            "keywords": and_keywords,
            "count": len(posts),
            "history_id": history_id,
            "posts": posts,
        }

    except HTTPException:
        raise
    except Exception as e:
        print("========== AND検索APIエラー発生 ==========")
        traceback.print_exc()
        print("==========================================")
        raise HTTPException(status_code=500, detail=safe_error_detail(e, "AND検索処理に失敗しました。"))


@app.get("/api/search")
def search_issues(
    q: str = Query(..., min_length=1, max_length=200, description="AND検索キーワード（空白・カンマ・AND区切りで複数指定可）"),
    bureau: Optional[str] = Query(default=None, max_length=60),
    unit: Optional[str] = Query(default=None, max_length=80),
):
    """AND条件のみでキーワード検索を実行するAPI"""
    try:
        cleaned_q, and_keywords, posts = _run_search_items_and(
            q=q,
            bureau=bureau,
            unit=unit,
        )
        history_id = str(uuid.uuid4())[:16]
        try:
            supabase.table("chat_histories").insert({
                "id": history_id,
                "query": f"AND: {' & '.join(and_keywords)}",
                "results": {"posts": posts},
            }).execute()
        except Exception as insert_err:
            print(f"History save error: {insert_err}")

        return {
            "filter_role": FILTER_ROLE_DESCRIPTION,
            "sampling_note": SAMPLING_NOTE_TEXT,
            "match_mode": "and",
            "query": cleaned_q,
            "keywords": and_keywords,
            "count": len(posts),
            "history_id": history_id,
            "posts": posts,
        }

    except HTTPException:
        raise
    except Exception as e:
        print("========== 検索APIエラー発生 ==========")
        traceback.print_exc()
        print("========================================")
        raise HTTPException(status_code=500, detail=safe_error_detail(e, "検索処理に失敗しました。"))


@app.get("/api/tree/post/{post_id}")
def get_post_tree(post_id: str):
    if not post_id.isdigit() or len(post_id) > 19:
        raise HTTPException(status_code=400, detail="不正な投稿IDです。")
    try:
        analysis_dict: Optional[Dict[str, Any]] = None
        res = (
            supabase.table("ai_analysis_results")
            .select("*")
            .eq("sns_post_id", int(post_id))
            .limit(1)
            .execute()
        )
        if res.data and isinstance(res.data, list) and isinstance(res.data[0], dict):
            analysis_dict = res.data[0]

        catalog_dict: Optional[Dict[str, Any]] = None
        cat_res = (
            supabase.table("issue_catalog")
            .select("*")
            .eq("id", int(post_id))
            .limit(1)
            .execute()
        )
        if cat_res.data and isinstance(cat_res.data, list) and isinstance(cat_res.data[0], dict):
            catalog_dict = cat_res.data[0]

        if not analysis_dict and not catalog_dict:
            return {"name": "データなし", "children": []}

        main_cat = (catalog_dict or {}).get("main_category") or "分類なし"
        sub_cat = (catalog_dict or {}).get("sub_category") or (
            f"感情スコア: {analysis_dict.get('sentiment_score')}" if analysis_dict else "詳細なし"
        )
        detail_cat = (catalog_dict or {}).get("detail_category") or (
            f"優先度: {analysis_dict.get('priority_score')}" if analysis_dict else ""
        )

        sub_node: Dict[str, Any] = {"name": str(sub_cat)}
        if detail_cat:
            sub_node["children"] = [{"name": str(detail_cat)}]

        return {
            "name": str(main_cat),
            "children": [sub_node],
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_error_detail(e, "ツリーデータの取得に失敗しました。"))


@app.post("/api/posts")
def create_post(
    post: PostCreate,
    _user: Optional[Dict[str, Any]] = Depends(require_authenticated_user),
):
    noisy, noise_reason = is_filtered_noise_text(post.post_text)
    if noisy:
        raise HTTPException(
            status_code=400,
            detail=f"URLやニュース・外部話題・ノイズに該当する投稿は登録できません（理由: {noise_reason}）。",
        )
    try:
        response = supabase.table("sns_posts").insert({
            "platform": post.platform,
            "post_text": post.post_text,
            "original_post_id": f"web_{uuid.uuid4()}",
        }).execute()
        return {
            "message": "投稿が保存されました",
            "matched_keywords": match_keywords_in_text(post.post_text),
            "data": response.data,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_error_detail(e, "投稿の保存に失敗しました。"))


@app.get("/api/posts")
def get_posts(
    q: Optional[str] = Query(default=None, max_length=200, description="AND検索キーワード"),
):
    try:
        and_keywords = parse_and_keywords(q) if (q and q.strip()) else []
        response = supabase.table("sns_posts").select("*").order("id", desc=True).execute()
        raw_rows = response.data if isinstance(response.data, list) else []
        rows: List[Dict[str, Any]] = [
            row for row in raw_rows if isinstance(row, dict)
        ]
        cleaned_rows = _filter_noise_items(rows)
        if and_keywords:
            cleaned_rows = [
                row for row in cleaned_rows
                if matches_all_keywords(row.get("post_text"), and_keywords)
            ]
        deduped = deduplicate_similar_items(cleaned_rows, threshold=0.75)
        for row in deduped:
            row["matched_keywords"] = match_keywords_in_text(
                row.get("post_text"),
                keywords=and_keywords + DEFAULT_DETECT_KEYWORDS if and_keywords else DEFAULT_DETECT_KEYWORDS,
            )
        return {"match_mode": "and", "keywords": and_keywords, "posts": deduped}
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_error_detail(e, "投稿一覧の取得に失敗しました。"))


@app.post("/api/run-ai-analysis")
def run_ai_analysis(
    limit: Optional[int] = None,
    batch_size: int = 50,
    force_reanalyze: bool = False,
):
    engine = IntegratedAnalysisEngine()
    engine.analyze_and_classify_posts(
        limit=limit,
        batch_size=batch_size,
        force_reanalyze=force_reanalyze,
    )
    return {
        "status": "started",
        "filter_role": FILTER_ROLE_DESCRIPTION,
    }


@app.get("/api/history/{history_id}")
def get_history_detail(
    history_id: str,
    sentiment: Literal["all", "positive", "negative", "neutral"] = "all",
    q: Optional[str] = Query(default=None, max_length=200, description="AND検索キーワード"),
):
    if not history_id or len(history_id) > 64 or not re.fullmatch(r"[A-Za-z0-9_-]+", history_id):
        raise HTTPException(status_code=400, detail="不正な履歴IDです。")
    try:
        and_keywords = parse_and_keywords(q) if (q and q.strip()) else []
        response = supabase.table("chat_histories").select("*").eq("id", history_id).execute()
        if not response.data:
            raise HTTPException(status_code=404, detail="指定された履歴が見つかりません")

        raw_data = response.data[0]
        history_data: dict = raw_data if isinstance(raw_data, dict) else {}

        results_obj = history_data.get("results")
        posts = results_obj.get("posts") if isinstance(results_obj, dict) else []
        if not isinstance(posts, list):
            posts = []

        posts = _filter_noise_items(posts)
        if and_keywords:
            posts = [
                p for p in posts
                if isinstance(p, dict) and matches_all_keywords(p.get("post_text"), and_keywords)
            ]

        if sentiment == "positive":
            filtered_posts = [p for p in posts if isinstance(p, dict) and float(p.get("sentiment_score", 0) or 0) > 0]
        elif sentiment == "negative":
            filtered_posts = [p for p in posts if isinstance(p, dict) and float(p.get("sentiment_score", 0) or 0) < 0]
        elif sentiment == "neutral":
            filtered_posts = [p for p in posts if isinstance(p, dict) and float(p.get("sentiment_score", 0) or 0) == 0]
        else:
            filtered_posts = posts

        filtered_posts = deduplicate_similar_items(filtered_posts, threshold=0.75)
        return {
            "match_mode": "and",
            "keywords": and_keywords,
            "query": history_data.get("query", ""),
            "results": {"posts": filtered_posts},
            "summary": history_data.get("summary"),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_error_detail(e, "履歴詳細の取得に失敗しました。"))


@app.post("/api/stop-x")
def stop_x_collection(_user: Optional[Dict[str, Any]] = Depends(require_authenticated_user)):
    request_stop_x()
    return {"message": "Xデータ収集の中断リクエストを送信しました。"}


@app.post("/api/stop-ai")
def stop_ai_analysis(_user: Optional[Dict[str, Any]] = Depends(require_authenticated_user)):
    request_stop_ai()
    return {"message": "SNS精製フィルター一括解析の中断リクエストを送信しました。"}


@app.get("/api/keywords")
def get_keywords():
    try:
        kobe_keywords = [
            "神戸", "神戸市", "東灘区", "灘区", "中央区", "兵庫区", "長田区",
            "須磨区", "垂水区", "北区", "西区", "三宮", "三ノ宮", "元町", "新長田",
        ]
        complaint_keywords = [
            "不満", "改善", "要望", "問題", "危険", "道路", "インフラ",
            "渋滞", "混雑", "バス", "電車", "公園", "ゴミ", "子育て", "行政",
        ]
        return {
            "kobe_keywords": kobe_keywords,
            "complaint_keywords": complaint_keywords,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=safe_error_detail(e, "キーワード一覧の取得に失敗しました。"))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)