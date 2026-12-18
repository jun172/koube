import csv
import json
import math
import os
import pickle
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.cloud import language_v1
from google.genai import types

from database import (
    get_supabase_admin_client,
    insert_ai_analysis,
    link_issue_and_post,
    upsert_issue_catalog,
)
from stop_flag import is_ai_stop_requested, reset_stop_ai

try:
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from sklearn.model_selection import train_test_split

    SKLEARN_AVAILABLE = True
    ML_CLASSIFIER_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    ML_CLASSIFIER_AVAILABLE = False

try:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    HF_TRANSFORMERS_AVAILABLE = True
except ImportError:
    HF_TRANSFORMERS_AVAILABLE = False

load_dotenv()

# 各種クライアントの初期化（必要な時のみ利用）
nl_client = language_v1.LanguageServiceClient()
genai_client = genai.Client()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")

# Hugging Face / Gemini 切り替え設定
DEFAULT_HF_SENTIMENT_MODEL = os.environ.get(
    "KOBE_HF_SENTIMENT_MODEL",
    "japan-opendata/ja-sentiment-v1",
)
USE_HF_SENTIMENT = os.environ.get("USE_HF_SENTIMENT", "true").strip().lower() in {"1", "true", "yes"}
USE_GEMINI_CLASSIFIER = os.environ.get("USE_GEMINI_CLASSIFIER", "true").strip().lower() in {"1", "true", "yes"}
GEMINI_ML_SKIP_THRESHOLD = float(os.environ.get("GEMINI_ML_SKIP_THRESHOLD", "0.15"))

# ポジティブ・中立・ネガティブを含めて精製対象とするため、デフォルトは全感情レンジ（-1.0 〜 +1.0）
POLICY_COMPLAINT_SCORE_MIN = -0.5
POLICY_COMPLAINT_SCORE_MAX = -0.4
DEFAULT_SENTIMENT_SCORE_MIN = -1.0
DEFAULT_SENTIMENT_SCORE_MAX = 1.0
DEFAULT_BATCH_SIZE = 50
FETCH_PAGE_SIZE = 1000
DEFAULT_LABEL_TXT_PATH = os.environ.get("KOBE_LABEL_TXT_PATH", "Label.txt")
DEFAULT_ML_MODEL_PATH = os.environ.get("KOBE_ML_MODEL_PATH", "kobe_signal_ml.pkl")
DEFAULT_EXCLUDE_CSV_PATH = os.environ.get("KOBE_EXCLUDE_CSV_PATH", "exclude_keywords.csv")

VALID_RESPONSIBLE_ENTITIES = {"神戸市", "兵庫県", "国", "民間・個人", "判定不能"}
UNCLASSIFIED_CATEGORIES = {"", "その他", "未分類", "none", "null"}

# 明確なスパム・広告・アフィリエイト・無意味投稿の事前判定キーワード
SPAM_KEYWORDS_DEFAULT = [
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
    "pr",
    "広告",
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
]

NEWS_OR_PROMO_HEADLINE_PATTERN = re.compile(
    r"[（(][^）()\r\n]{2,28}(ニュース|新聞|テレビ|放送|通信|速報|記事|WEB|Web|ONLINE|Online|ABC|NHK|MBS|KTV|YTV|TBS)[）)]"
    r"|【[^】\r\n]{1,16}(速報|PR|広告|募集|拡散希望|重要)】"
    r"|#(?:yahooニュース|ニュース|速報|pr|広告)",
    re.IGNORECASE,
)
INCIDENT_OR_YAJI_PATTERN = re.compile(
    r"(逮捕|容疑|胸ぐら|書類送検|元気やないか|働けや|知らんけど)"
)
PERSONAL_DIARY_OR_IMPRESSION_PATTERN = re.compile(
    r"(おい自分|なんで自分|自分が悪い|知ってるだろ|だいたい.{0,12}にいる|"
    r".{0,10}なときが多いんだよね|.{0,10}ことが多いんだよね|"
    r"発車メロディーが.{0,12}(良すぎ|最高|好き)|"
    r"おいしいものいっぱい|うらやましい[♡♥笑ｗw]*|甘えさせて|"
    r"ほんわか楽しかった|#ハンナよふかし|#ホワスピ|#HANNA)",
    re.IGNORECASE,
)
BUS_OPERATION_LOG_PATTERN = re.compile(r"#神戸市バス運用")
BUS_TROUBLE_SIGNAL_PATTERN = re.compile(r"(故障|遅延|運休|事故|渋滞|危険|迷惑|騒音)")
URL_PATTERN = re.compile(r"https?://\S+")
MENTION_OR_TAG_PATTERN = re.compile(r"[@＠]\S+|[#＃]\S+")
MEANINGFUL_CHAR_PATTERN = re.compile(r"[ぁ-んァ-ヶ一-龥A-Za-z0-9]")

# 2026年（令和8年）10月現在の神戸市全組織マスタ
KOBE_ORG_STRUCTURE: Dict[str, List[str]] = {
    "危機管理局": ["防災企画課", "危機対策課", "防犯対策課"],
    "会計室": ["会計課", "区会計管理者（東灘・灘・中央・兵庫・北・長田・須磨・垂水・西）"],
    "企画調整局": [
        "企画課", "政策課", "調整課", "都市デザイン課", "大学・教育連携推進課",
        "東京事務所", "秘書室", "秘書課", "広報戦略部", "デジタル戦略部",
        "行政事務センター", "医療産業都市部",
    ],
    "地域協働局": [
        "地域協働課", "地域活性課", "SDGs推進課", "企業連携推進課", "区役所課",
        "住民課", "三宮証明サービスコーナー", "男女共同参画課", "男女共同参画センター",
        "市民情報サービス課", "消費生活センター",
    ],
    "行財政局": [
        "総務課", "チャレンジドオフィス", "歴史公文書館", "業務改革課", "庁舎課",
        "法務支援課", "人事課", "組織編成課", "給与課", "厚生課", "総務事務センター",
        "財務課", "契約監理課", "資産活用課", "職員研修所", "税務部", "市税事務所",
        "税務課", "税制企画課", "市民税企画課", "市民税第1課", "市民税第2課",
        "法人税務課", "固定資産税調整課", "固定資産税土地課", "固定資産税家屋課",
        "収税企画課", "収税第1課", "収税第2課", "収税第3課", "収税第4課",
        "特別滞納整理課", "収納管理課",
    ],
    "文化スポーツ局": [
        "総務課", "公民館7館", "スポーツ交流課", "文化交流課", "文化財課",
        "小磯記念美術館", "神戸ゆかりの美術館", "博物館", "事業課", "学芸課",
        "中央図書館", "利用サービス課", "地域図書館11館",
    ],
    "福祉局": [
        "政策課", "相談支援課", "人権推進課", "くらし支援課", "更生センター",
        "更生援護相談所", "高齢福祉課", "介護保険課", "国保年金医療課",
        "保険年金事務センター", "障害福祉課", "障害者支援課", "障害者更生相談所",
        "監査指導課",
    ],
    "健康局": [
        "政策課", "地域医療課", "食品衛生課", "環境衛生課", "動物管理センター",
        "斎園管理課", "墓園管理センター", "斎場管理センター", "精神保健福祉センター",
        "保健センター", "保健所", "保健課", "口腔保健支援センター", "医務薬務課",
        "家庭支援課", "衛生監視事務所", "食品衛生検査所", "食肉衛生検査所",
        "健康科学研究所", "第1衛生研究部", "第2衛生研究部",
    ],
    "こども家庭局": [
        "こども企画課", "こども未来課", "こども青少年課", "家庭支援課", "子育て支援課",
        "若葉学園", "総合療育センター", "東部療育センター", "西部療育センター",
        "幼保振興課", "保育所（市立57園）", "幼保事業課", "こども家庭センター（児童相談所）",
    ],
    "環境局": [
        "環境企画課", "脱炭素推進課", "業務課", "淡河環境センター", "資源リサイクルセンター",
        "資源循環課", "施設課", "妙賀山クリーンセンター", "苅藻島クリーンセンター",
        "落合クリーンセンター", "事業所（9区各事業所）", "自動車管理事務所", "クリーンセンター",
        "布施畑環境センター", "環境保全課", "事業系廃棄物対策課", "自然環境課",
    ],
    "経済観光局": [
        "経済政策課", "企業立地課", "国際課", "新産業・科学技術課", "シアトルビジネスオフィス",
        "ものづくり産業課", "商業流通課", "観光企画課", "農政計画課", "農水産課",
        "西農業振興センター", "北農業振興センター", "中央卸売市場運営本部", "経営課",
        "本場", "東部市場", "西部市場",
    ],
    "建設局": [
        "総務課", "事業用地課", "技術管理課", "職員技術研修所", "道路管理課",
        "道路計画課", "道路工務課", "駅前魅力創造課", "自転車課", "建設事務所",
        "森林・防災部", "防災課", "河川課", "森林課", "湾岸・広域幹線道路本部",
        "推進課", "下水道部", "経営管理課", "計画課", "管路課", "施設課",
        "水環境センター", "公園部", "管理課", "企画課", "魅力創造課", "整備課",
        "森林整備事務所", "王子公園再整備本部", "王子公園再整備課", "王子動物園",
    ],
    "都市局": [
        "総務課", "都市計画課", "都市づくり課", "未来都市推進課", "交通政策課",
        "景観政策課", "まち再生推進課", "駅まち推進課", "都心再整備本部", "都心再整備部",
        "都心三宮再整備課", "地域整備推進課", "用地活用推進課", "工務課",
        "内陸・臨海振興課", "産業団地整備課",
    ],
    "建築住宅局": [
        "政策課", "住宅整備課", "住宅建設課", "住宅管理課", "技術管理課",
        "建築課", "設備課", "保全課", "建築指導部", "建築調整課", "建築安全課",
        "安全対策課",
    ],
    "港湾局": [
        "経営企画課", "振興課", "経営課", "海務課", "神戸港管理事務所", "港湾計画課",
        "物流戦略課", "工務課", "海岸防災課", "ウォーターフロント再開発部",
        "ウォーターフロント再開発推進課", "空港戦略部", "空港調整課", "空港整備課",
        "誘致戦略課",
    ],
    "9区役所": [
        "総務部", "地域協働課", "市民課", "保険年金医療課", "保健福祉部（福祉事務所）",
        "保健福祉課", "生活支援課",
    ],
    "北神区役所・支所": [
        "北神区役所", "市民課", "地域協働課", "保健福祉課", "須磨区役所 北須磨支所",
        "保険年金医療課", "生活支援課", "西区役所 玉津支所",
    ],
    "消防局": [
        "総務部", "総務課", "職員課", "施設課", "予防部", "予防課", "査察課",
        "危険物保安課", "警防部", "警防課", "消防団支援課", "司令課", "航空機動隊",
        "救急部", "救急課", "市民防災総合センター", "消防署", "総務査察課", "消防防災課",
    ],
    "水道局": [
        "経営企画課", "営業課", "技術企画課", "配水課", "給水課", "水質試験所",
        "水道管理事務所", "浄水統括事務所", "施設課", "設備課", "上ヶ原浄水事務所",
        "千刈浄水事務所",
    ],
    "交通局": [
        "経営企画課", "人事総務課", "営業課", "自動車部", "市バス経営課", "市バス車両課",
        "営業所（石屋川・中央）", "高速鉄道部", "地下鉄経営課", "運輸課", "地下鉄職員研修所",
        "施設課（保線区）", "電気システム課", "地下鉄車両課",
    ],
    "教育委員会事務局": [
        "教育総務課", "教職員人事課", "教職員給与課", "学校経営支援課", "学校環境整備課",
        "健康教育課", "学びの推進課", "児童生徒課", "特別支援教育課", "教職員研修所",
    ],
    "選挙管理委員会事務局": ["市選挙管理委員会事務局", "区選挙管理委員会事務局（9区）"],
    "人事委員会事務局": ["調査課", "任用課"],
    "監査事務局": ["第1課", "第2課", "第3課"],
    "農業委員会事務局": ["事務局直轄運営"],
    "市会事務局": ["総務課", "議事課", "政策調査課"],
    "固定資産評価審査委員会": ["固定資産評価審査委員会"],
}

VALID_KOBE_BUREAUS: Set[str] = set(KOBE_ORG_STRUCTURE.keys())
VALID_KOBE_UNITS: Set[str] = {
    unit for units in KOBE_ORG_STRUCTURE.values() for unit in units
}

_ORG_CATALOG_TEXT = "\n".join(
    f"- {bureau}: {', '.join(units)}"
    for bureau, units in KOBE_ORG_STRUCTURE.items()
)

SYSTEM_PROMPT = f"""あなたは神戸市の政策企画・広聴分析およびノイズ除去の専門家です。
本システムの使命は、SNSの雑多な投稿から「2026年（令和8年）10月現在の神戸市組織が、具体的に調査・対応・政策検討を行える『実質的な市民シグナル』」のみを極めて厳格に抽出することです。

【基本原則：迷ったら必ず除外（False）にする】
「神戸市に関係があるかもしれない」「少しは参考になるかもしれない」レベルの曖昧な投稿は、すべてノイズとして除外してください。以下の【合格条件（すべて満たす必要あり）】を100%満たす投稿のみを抽出対象とします。

# 1. 合格条件（ホワイトリスト：これらを全て満たさない投稿は即除外）
1. **明確な主語・対象**：投稿文（text）単体から、神戸市役所・市立施設・市営交通・神戸市事業・市内の公共インフラのいずれかに対する言及であることが客観的に読み取れること（他都市の同名地名や文脈不明な指示語「これ」「あれ」のみの投稿は除外）。
2. **具体的な事象・意見の存在**：単なる感情（「好き」「最悪」「やばい」）、日常の報告・通過メモ（「〜に行った」「〜を通った」「〜食べた」）、気象実況（「雨すごい」）、運行・車両メモではなく、**「何が・どうなっているか（具体的事実・体験・要望・評価）」**が記述されていること。
3. **神戸市の所管権限**：兵庫県・国・民間企業・個人の問題ではなく、以下の神戸市組織のいずれかが権限を持って対応・検討できる内容であること。

{_ORG_CATALOG_TEXT}

# 2. 厳格除外ルール（以下に1つでも該当すれば即座に is_kobe_issue: false）
- **スパム・商業・宣伝**：懸賞、副業/投資、アフィリエイト、ハッシュタグ羅列、URLのみ、民間店舗・イベントの集客/セール告知。
- **ニュース転載・野次・大喜利**：事件/事故/逮捕のニュース見出しのコピペ、それに対する単なる野次・冷やかし。
- **個人の日記・独り言・感想・応援**：自分へのツッコミ、行動/通過メモ、グルメ・景色・駅メロディ・テレビ/推し/イベント実況への単なる感想・応援。
- **単なる運用ログ・気象実況**：`#神戸市バス運用` 等の系統・車両番号の記録のみ、単なる天気・地震の体感実況。
- **他機関の所管**：
  - 兵庫県知事・県議会・兵庫県警・県道・県立施設 → `responsible_entity: "兵庫県"`
  - 国政・消費税・年金・医療保険制度・防衛・外交 → `responsible_entity: "国"`
  - JR・阪急・阪神・山陽・神鉄・ポートライナー以外の私鉄、商業施設、民間企業、個人間トラブル → `responsible_entity: "民間・個人"`

# 出力フォーマット
解説や前置きは一切含めず、必ず以下のJSON配列形式のみで出力してください。入力テキスト（text）は含めないでください。

[
  {{
    "id": "ポストのID",
    "is_kobe_issue": true,
    "is_city_actionable": true,
    "city_action_reason": "道路管理課による市道補修・安全対策の検討対象",
    "responsible_entity": "神戸市",
    "responsible_bureau": "建設局",
    "responsible_unit": "道路管理課",
    "sentiment_polarity": "positive",
    "is_policy_actionable": true,
    "policy_lever": "インフラ・公共事業整備",
    "is_valid": true,
    "is_policy_usable": true,
    "is_policy_complaint": false,
    "policy_domain": "公共事業",
    "category": "インフラ・防災",
    "kobe_issue_reason": "建設局 道路管理課の市道・歩道整備に関する市民評価のため"
  }}
]
"""

POLICY_SUMMARY_PROMPT = """あなたは神戸市の政策分析官です。
ノイズを除外したSNS投稿の「投稿文（text）」から抽出された神戸市関連シグナルをもとに、
所管局・担当課別の傾向をJSONオブジェクトのみで返してください。要約文や理由文は簡潔な見出しのみにとどめ、前置きや解説は入れないでください。

出力フォーマット：
{
  "key_themes": [
    {
      "theme": "テーマ名",
      "responsible_bureau": "所管局・機関名",
      "responsible_unit": "担当部・課・支所名（不明時はnull）",
      "count": 1
    }
  ]
}
"""

_STOPWORDS_JA = {
    "神戸", "神戸市", "こと", "もの", "ため", "よう", "これ", "それ", "あれ",
    "ここ", "そこ", "あそこ", "の", "に", "は", "を", "が", "で", "と", "も",
    "な", "だ", "である", "です", "ます", "する", "した", "して", "いる",
    "ある", "なる", "ない", "から", "まで", "より", "など", "や", "か",
    "おい", "自分", "わたし", "あたし", "ぼく", "俺", "みんな", "皆",
    "今日", "昨日", "明日", "さっき", "今", "いつも", "だいたい",
    "すごい", "最高", "良すぎ", "うらやましい", "かわいい", "ほんま", "めっちゃ",
}


class HuggingFaceSentimentAnalyzer:
    """Hugging Face の日本語感情分析モデルで投稿文のスコアと極性を算出する"""

    def __init__(self, model_name: str = DEFAULT_HF_SENTIMENT_MODEL):
        if not HF_TRANSFORMERS_AVAILABLE:
            raise RuntimeError(
                "transformers / torch がインストールされていません。"
                "`pip install transformers torch` を実行してください。"
            )
        self.model_name = model_name
        print(f"🤗 Hugging Face 感情モデルをロード中: {model_name}", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()

        id2label = getattr(self.model.config, "id2label", {}) or {}
        self.id2label = {int(k): str(v).lower() for k, v in id2label.items()}

    def _probs_to_score(self, probs: List[float]) -> Tuple[float, str]:
        neg_prob = 0.0
        pos_prob = 0.0
        neu_prob = 0.0

        for idx, p in enumerate(probs):
            label = self.id2label.get(idx, f"label_{idx}")
            if "neg" in label or label in {"0", "label_0"}:
                neg_prob += p
            elif "pos" in label or label in {"2", "label_2"}:
                pos_prob += p
            else:
                neu_prob += p

        score = max(-1.0, min(1.0, float(pos_prob - neg_prob)))
        if pos_prob >= neg_prob and pos_prob >= neu_prob and score > 0.15:
            polarity = "positive"
        elif neg_prob > pos_prob and neg_prob >= neu_prob and score < -0.15:
            polarity = "negative"
        else:
            polarity = "neutral"
        return round(score, 4), polarity

    def predict_batch(self, texts: List[str], batch_size: int = 32) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if not texts:
            return results

        safe_bs = max(1, int(batch_size))
        for start in range(0, len(texts), safe_bs):
            chunk = [sanitize_post_text_only(t) for t in texts[start : start + safe_bs]]
            encoded = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self.model(**encoded).logits
                probs_tensor = torch.softmax(logits, dim=-1)

            for row_probs in probs_tensor.cpu().tolist():
                score, polarity = self._probs_to_score(row_probs)
                confidence = round(max(row_probs), 4) if row_probs else 0.0
                results.append(
                    {
                        "score": score,
                        "magnitude": round(abs(score) * 2.0, 4),
                        "polarity": polarity,
                        "confidence": confidence,
                    }
                )
        return results


def sanitize_post_text_only(text: Any) -> str:
    if text is None or isinstance(text, bool):
        return ""
    raw = str(text).strip()
    if not raw:
        return ""
    stripped = re.sub(r"^\[[^\]]+\]\s*", "", raw)
    stripped = re.sub(r"\s*\((?:カテゴリ|根拠|対応):[^()]*\)\s*$", "", stripped)
    return stripped.strip()


def has_literal_keyword_in_post_text(text: Any, keyword: str = "不満") -> bool:
    body = sanitize_post_text_only(text)
    if not body or not keyword:
        return False
    return str(keyword) in body


def load_exclude_keywords(csv_path: str = DEFAULT_EXCLUDE_CSV_PATH) -> List[Tuple[str, str]]:
    exclude_list: List[Tuple[str, str]] = []
    candidate = Path(csv_path)
    if not candidate.exists():
        alt = Path(__file__).resolve().parent / csv_path
        if alt.exists():
            candidate = alt
        else:
            return exclude_list

    try:
        with candidate.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                kw = (row.get("keyword") or "").strip()
                reason = (row.get("reason") or "除外ワード該当").strip()
                if kw:
                    exclude_list.append((kw.lower(), reason))
    except Exception as e:
        print(f"⚠️ 除外キーワードCSV読み込みエラー: {e}", flush=True)
    return exclude_list


EXCLUDE_KEYWORDS: List[Tuple[str, str]] = load_exclude_keywords()


def detect_spam_or_noise(text: Any) -> Tuple[bool, str]:
    stripped = sanitize_post_text_only(text)
    if not stripped:
        return True, "spam_or_noise:empty_text"

    meaningful_chars = MEANINGFUL_CHAR_PATTERN.findall(stripped)
    if len(meaningful_chars) < 2:
        return True, "spam_or_noise:no_meaningful_text"

    lowered = stripped.lower()

    for kw, reason in EXCLUDE_KEYWORDS:
        if kw in lowered:
            return True, f"spam_or_noise:csv({kw}:{reason})"

    for spam_kw in SPAM_KEYWORDS_DEFAULT:
        if spam_kw == "pr":
            if re.search(r"(?<![a-z0-9])pr(?![a-z0-9])", lowered):
                return True, "spam_or_noise:pr_keyword"
        elif spam_kw in lowered:
            return True, f"spam_or_noise:kw({spam_kw})"

    if NEWS_OR_PROMO_HEADLINE_PATTERN.search(stripped):
        return True, "spam_or_noise:news_or_promo_headline"

    if INCIDENT_OR_YAJI_PATTERN.search(stripped):
        return True, "spam_or_noise:incident_or_yaji"

    if PERSONAL_DIARY_OR_IMPRESSION_PATTERN.search(stripped):
        return True, "spam_or_noise:personal_diary_or_impression"

    if BUS_OPERATION_LOG_PATTERN.search(stripped) and not BUS_TROUBLE_SIGNAL_PATTERN.search(stripped):
        return True, "spam_or_noise:bus_operation_log"

    if "http://" in lowered or "https://" in lowered:
        clean_body = URL_PATTERN.sub("", stripped)
        clean_body = MENTION_OR_TAG_PATTERN.sub("", clean_body).strip()
        if len(clean_body) < 10:
            return True, "spam_or_noise:short_url_post"

    body_without_tags = MENTION_OR_TAG_PATTERN.sub("", URL_PATTERN.sub("", stripped)).strip()
    if len(body_without_tags) < 4 and ("#" in stripped or "＃" in stripped or "@" in stripped or "＠" in stripped):
        return True, "spam_or_noise:tag_only_post"

    return False, ""


def _tokenize_for_clustering(text: Any) -> List[str]:
    cleaned = re.sub(
        r"https?://\S+|@\w+|#[\w\u3000-\u30ff\u4e00-\u9faf]+",
        " ",
        sanitize_post_text_only(text),
    )
    tokens = re.findall(
        r"[A-Za-z0-9_]+|[\u4e00-\u9faf]{2,}|[\u30a0-\u30ff]{2,}|[\u3040-\u309f]{2,}",
        cleaned,
    )
    return [t for t in tokens if t not in _STOPWORDS_JA and len(t) >= 2]


def is_in_policy_complaint_score_range(score: float) -> bool:
    rounded = round(float(score), 2)
    return POLICY_COMPLAINT_SCORE_MIN <= rounded <= POLICY_COMPLAINT_SCORE_MAX


def is_in_target_sentiment_range(
    score: float,
    min_score: float = DEFAULT_SENTIMENT_SCORE_MIN,
    max_score: float = DEFAULT_SENTIMENT_SCORE_MAX,
) -> bool:
    rounded = round(float(score), 2)
    return round(float(min_score), 2) <= rounded <= round(float(max_score), 2)


def _normalize_bureau_and_unit(
    raw_bureau: Optional[str],
    raw_unit: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    bureau = str(raw_bureau or "").strip() or None
    unit = str(raw_unit or "").strip() or None

    if bureau and bureau not in VALID_KOBE_BUREAUS:
        for b_name, units in KOBE_ORG_STRUCTURE.items():
            if bureau in units or any(bureau in u or u in bureau for u in units):
                unit = bureau
                bureau = b_name
                break
        else:
            bureau = None

    if unit and bureau:
        allowed_units = KOBE_ORG_STRUCTURE.get(bureau, [])
        if unit not in allowed_units:
            unit = next((u for u in allowed_units if unit in u or u in unit), None)
    elif unit and not bureau:
        for b_name, units in KOBE_ORG_STRUCTURE.items():
            if unit in units:
                bureau = b_name
                break

    return bureau, unit


def load_posts_from_txt(txt_path: str) -> List[Dict[str, Any]]:
    path = Path(txt_path)
    if not path.exists():
        raise FileNotFoundError(f"投稿テキストファイルが見つかりません: {txt_path}")

    raw_text = path.read_text(encoding="utf-8")
    blocks = [sanitize_post_text_only(blk) for blk in re.split(r"\n\s*\n+", raw_text) if blk.strip()]
    return [
        {"id": idx + 1, "post_text": blk, "source_file": path.name}
        for idx, blk in enumerate(blocks)
        if blk
    ]


def export_label_template_txt(
    posts: List[Dict[str, Any]],
    output_path: str = DEFAULT_LABEL_TXT_PATH,
) -> Path:
    out = Path(output_path)
    lines = [
        "# format: id<TAB>is_kobe_issue(0/1)<TAB>polarity(positive/neutral/negative/none)<TAB>bureau(局名orNONE)<TAB>is_complaint(0/1)<TAB>text"
    ]
    for post in posts:
        pid = post.get("id", "")
        text = (
            sanitize_post_text_only(post.get("post_text"))
            .replace("\t", " ")
            .replace("\r", "")
            .replace("\n", " ")
            .strip()
        )
        if not text:
            continue
        lines.append(f"{pid}\t0\tnone\tNONE\t0\t{text}")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def load_labels_from_txt(
    label_path: str = DEFAULT_LABEL_TXT_PATH,
    posts_txt_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    path = Path(label_path)
    if not path.exists():
        raise FileNotFoundError(f"正解ラベルファイルが見つかりません: {label_path}")

    fallback_by_id: Dict[str, str] = {}
    fallback_by_index: List[str] = []
    if posts_txt_path:
        for post in load_posts_from_txt(posts_txt_path):
            pid_str = str(post.get("id") or "").strip()
            txt_str = sanitize_post_text_only(post.get("post_text"))
            if pid_str:
                fallback_by_id[pid_str] = txt_str
            fallback_by_index.append(txt_str)

    records: List[Dict[str, Any]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        parts = line.split("\t")
        if len(parts) < 5:
            raise ValueError(
                f"{label_path} の {line_no} 行目の列数が足りません（最低5列必要）: {line}"
            )

        post_id = parts[0].strip()
        is_kobe_raw = parts[1].strip().lower()
        polarity = parts[2].strip().lower()
        bureau_raw = parts[3].strip()
        complaint_raw = parts[4].strip().lower()
        text = sanitize_post_text_only("\t".join(parts[5:]).strip()) if len(parts) >= 6 else ""

        if not text:
            if post_id in fallback_by_id:
                text = fallback_by_id[post_id]
            elif post_id.isdigit() and 1 <= int(post_id) <= len(fallback_by_index):
                text = fallback_by_index[int(post_id) - 1]

        is_kobe_issue = 1 if is_kobe_raw in {"1", "true", "yes", "kobe"} else 0
        is_policy_complaint = 1 if complaint_raw in {"1", "true", "yes", "complaint"} else 0

        if polarity not in {"positive", "neutral", "negative", "none"}:
            polarity = "none" if is_kobe_issue == 0 else "neutral"

        if not bureau_raw or bureau_raw.upper() in {"NONE", "NULL", "-"}:
            bureau: Optional[str] = None
        else:
            norm_b, _ = _normalize_bureau_and_unit(bureau_raw, None)
            bureau = norm_b or bureau_raw

        records.append(
            {
                "id": post_id,
                "is_kobe_issue": is_kobe_issue,
                "sentiment_polarity": polarity,
                "responsible_bureau": bureau,
                "is_policy_complaint": is_policy_complaint,
                "post_text": text,
            }
        )

    return records


class KobeSignalMLClassifier:
    """投稿文をもとに神戸市関連シグナル・施策不満・所管局を学習・推論する機械学習モデル"""

    def __init__(self):
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.kobe_model: Optional[LogisticRegression] = None
        self.complaint_model: Optional[LogisticRegression] = None
        self.bureau_model: Optional[LogisticRegression] = None
        self.bureau_classes_: List[str] = []
        self.trained_at: Optional[str] = None
        self.train_metrics: Dict[str, Any] = {}

    def fit(self, records: List[Dict[str, Any]], test_size: float = 0.2) -> Dict[str, Any]:
        if not ML_CLASSIFIER_AVAILABLE:
            raise RuntimeError(
                "scikit-learn がインストールされていません。`pip install scikit-learn` を実行してください。"
            )

        valid_rows = [
            {**r, "post_text": sanitize_post_text_only(r.get("post_text"))}
            for r in records
            if sanitize_post_text_only(r.get("post_text"))
        ]
        if len(valid_rows) < 6:
            raise ValueError(
                f"学習に必要なテキスト付き正解ラベルが少なすぎます（現在 {len(valid_rows)} 件、最低6件必要）。"
            )

        texts = [str(r["post_text"]).strip() for r in valid_rows]
        y_kobe = np.array([int(r.get("is_kobe_issue", 0)) for r in valid_rows])
        y_complaint = np.array([int(r.get("is_policy_complaint", 0)) for r in valid_rows])

        self.vectorizer = TfidfVectorizer(
            tokenizer=_tokenize_for_clustering,
            lowercase=False,
            ngram_range=(1, 2),
            max_features=1500,
        )
        X = self.vectorizer.fit_transform(texts)

        metrics: Dict[str, Any] = {
            "train_samples": len(valid_rows),
            "kobe_positive_count": int(np.sum(y_kobe == 1)),
            "complaint_positive_count": int(np.sum(y_complaint == 1)),
        }

        if len(np.unique(y_kobe)) >= 2:
            if len(valid_rows) >= 10:
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y_kobe, test_size=test_size, random_state=42, stratify=y_kobe
                )
                eval_model = LogisticRegression(max_iter=1000, class_weight="balanced")
                eval_model.fit(X_tr, y_tr)
                preds = eval_model.predict(X_te)
                metrics["is_kobe_issue"] = {
                    "accuracy": round(float(accuracy_score(y_te, preds)), 3),
                    "precision": round(float(precision_score(y_te, preds, zero_division=0)), 3),
                    "recall": round(float(recall_score(y_te, preds, zero_division=0)), 3),
                    "f1": round(float(f1_score(y_te, preds, zero_division=0)), 3),
                }
            self.kobe_model = LogisticRegression(max_iter=1000, class_weight="balanced")
            self.kobe_model.fit(X, y_kobe)

        if len(np.unique(y_complaint)) >= 2:
            if len(valid_rows) >= 10:
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y_complaint, test_size=test_size, random_state=42, stratify=y_complaint
                )
                eval_c_model = LogisticRegression(max_iter=1000, class_weight="balanced")
                eval_c_model.fit(X_tr, y_tr)
                c_preds = eval_c_model.predict(X_te)
                metrics["is_policy_complaint"] = {
                    "accuracy": round(float(accuracy_score(y_te, c_preds)), 3),
                    "precision": round(float(precision_score(y_te, c_preds, zero_division=0)), 3),
                    "recall": round(float(recall_score(y_te, c_preds, zero_division=0)), 3),
                    "f1": round(float(f1_score(y_te, c_preds, zero_division=0)), 3),
                }
            self.complaint_model = LogisticRegression(max_iter=1000, class_weight="balanced")
            self.complaint_model.fit(X, y_complaint)

        bureau_rows = [
            (str(r["post_text"]).strip(), str(r["responsible_bureau"]).strip())
            for r in valid_rows
            if r.get("responsible_bureau")
        ]
        bureau_counts = Counter(b for _, b in bureau_rows)
        trainable_bureaus = {b for b, cnt in bureau_counts.items() if cnt >= 2}
        filtered_bureau = [(t, b) for t, b in bureau_rows if b in trainable_bureaus]

        if len({b for _, b in filtered_bureau}) >= 2 and len(filtered_bureau) >= 6:
            X_b = self.vectorizer.transform([t for t, _ in filtered_bureau])
            y_b = [b for _, b in filtered_bureau]
            b_model = LogisticRegression(max_iter=1000, class_weight="balanced")
            b_model.fit(X_b, y_b)
            self.bureau_model = b_model
            self.bureau_classes_ = list(b_model.classes_)
            metrics["responsible_bureau_classes"] = self.bureau_classes_

        self.trained_at = datetime.now(timezone.utc).isoformat()
        self.train_metrics = metrics
        return metrics

    def predict(self, texts: List[Any]) -> List[Dict[str, Any]]:
        if self.vectorizer is None:
            raise RuntimeError("機械学習モデルが学習または読み込みされていません。")

        clean_texts = [sanitize_post_text_only(t) for t in texts]
        X = self.vectorizer.transform(clean_texts)
        kobe_probs = (
            self.kobe_model.predict_proba(X)[:, 1]
            if self.kobe_model is not None and len(self.kobe_model.classes_) == 2
            else None
        )
        complaint_probs = (
            self.complaint_model.predict_proba(X)[:, 1]
            if self.complaint_model is not None and len(self.complaint_model.classes_) == 2
            else None
        )
        bureau_preds = self.bureau_model.predict(X) if self.bureau_model is not None else None

        results: List[Dict[str, Any]] = []
        for idx in range(len(clean_texts)):
            k_prob = float(kobe_probs[idx]) if kobe_probs is not None else 0.5
            c_prob = float(complaint_probs[idx]) if complaint_probs is not None else 0.5
            b_pred = str(bureau_preds[idx]) if bureau_preds is not None else None
            results.append(
                {
                    "ml_is_kobe_prob": round(k_prob, 3),
                    "ml_is_kobe_pred": bool(k_prob >= 0.5),
                    "ml_is_complaint_prob": round(c_prob, 3),
                    "ml_is_complaint_pred": bool(c_prob >= 0.5),
                    "ml_responsible_bureau": b_pred,
                }
            )
        return results

    def save(self, model_path: str = DEFAULT_ML_MODEL_PATH) -> None:
        out_path = Path(model_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            pickle.dump(
                {
                    "vectorizer": self.vectorizer,
                    "kobe_model": self.kobe_model,
                    "complaint_model": self.complaint_model,
                    "bureau_model": self.bureau_model,
                    "bureau_classes_": self.bureau_classes_,
                    "trained_at": self.trained_at,
                    "train_metrics": self.train_metrics,
                },
                f,
            )

    @classmethod
    def load(cls, model_path: str = DEFAULT_ML_MODEL_PATH) -> "KobeSignalMLClassifier":
        in_path = Path(model_path)
        if not in_path.exists():
            raise FileNotFoundError(f"機械学習モデルファイルが見つかりません: {model_path}")
        with in_path.open("rb") as f:
            payload = pickle.load(f)
        obj = cls()
        obj.vectorizer = payload.get("vectorizer")
        obj.kobe_model = payload.get("kobe_model")
        obj.complaint_model = payload.get("complaint_model")
        obj.bureau_model = payload.get("bureau_model")
        obj.bureau_classes_ = payload.get("bureau_classes_") or []
        obj.trained_at = payload.get("trained_at")
        obj.train_metrics = payload.get("train_metrics") or {}
        return obj


class IntegratedAnalysisEngine:
    def __init__(
        self,
        ml_model_path: Optional[str] = DEFAULT_ML_MODEL_PATH,
        hf_model_name: str = DEFAULT_HF_SENTIMENT_MODEL,
        use_hf_sentiment: bool = USE_HF_SENTIMENT,
        use_gemini_classifier: bool = USE_GEMINI_CLASSIFIER,
        gemini_ml_skip_threshold: float = GEMINI_ML_SKIP_THRESHOLD,
    ):
        self.supabase = get_supabase_admin_client()
        self.ml_model_path = ml_model_path
        self.ml_classifier: Optional[KobeSignalMLClassifier] = None
        self.use_gemini_classifier = use_gemini_classifier
        self.gemini_ml_skip_threshold = gemini_ml_skip_threshold

        if ml_model_path and Path(ml_model_path).exists():
            try:
                self.ml_classifier = KobeSignalMLClassifier.load(ml_model_path)
            except Exception as e:
                print(f"⚠️ 機械学習モデルの読み込みをスキップしました: {e}", flush=True)

        self.hf_analyzer: Optional[HuggingFaceSentimentAnalyzer] = None
        if use_hf_sentiment and HF_TRANSFORMERS_AVAILABLE:
            try:
                self.hf_analyzer = HuggingFaceSentimentAnalyzer(model_name=hf_model_name)
            except Exception as e:
                print(f"⚠️ Hugging Face 感情モデルの読み込みに失敗したため Cloud NL API にフォールバックします: {e}", flush=True)
                self.hf_analyzer = None

    def train_ml_from_label_txt(
        self,
        label_path: str = DEFAULT_LABEL_TXT_PATH,
        posts_txt_path: Optional[str] = None,
        model_path: Optional[str] = None,
        test_size: float = 0.2,
    ) -> Dict[str, Any]:
        records = load_labels_from_txt(label_path=label_path, posts_txt_path=posts_txt_path)
        clf = KobeSignalMLClassifier()
        metrics = clf.fit(records, test_size=test_size)
        save_target = model_path or self.ml_model_path or DEFAULT_ML_MODEL_PATH
        clf.save(save_target)
        self.ml_classifier = clf
        self.ml_model_path = save_target
        return {
            "model_path": save_target,
            "loaded_records": len(records),
            "metrics": metrics,
        }

    def predict_with_ml(self, texts: List[Any]) -> List[Dict[str, Any]]:
        if self.ml_classifier is None:
            model_target = self.ml_model_path or DEFAULT_ML_MODEL_PATH
            self.ml_classifier = KobeSignalMLClassifier.load(model_target)
        return self.ml_classifier.predict([sanitize_post_text_only(t) for t in texts])

    def evaluate_against_label_txt(
        self,
        label_path: str = DEFAULT_LABEL_TXT_PATH,
        posts_txt_path: Optional[str] = None,
        use_ml_model: bool = True,
    ) -> Dict[str, Any]:
        records = [
            {**r, "post_text": sanitize_post_text_only(r.get("post_text"))}
            for r in load_labels_from_txt(label_path=label_path, posts_txt_path=posts_txt_path)
            if sanitize_post_text_only(r.get("post_text"))
        ]
        if not records:
            return {
                "evaluated_count": 0,
                "kobe_accuracy": None,
                "complaint_accuracy": None,
                "bureau_accuracy": None,
                "details": [],
            }

        texts = [str(r["post_text"]) for r in records]
        ml_preds: List[Dict[str, Any]] = []
        if use_ml_model:
            try:
                ml_preds = self.predict_with_ml(texts)
            except Exception as e:
                print(f"⚠️ ML推論評価をスキップしました: {e}", flush=True)
                ml_preds = []

        kobe_correct = 0
        complaint_correct = 0
        bureau_total = 0
        bureau_correct = 0
        details: List[Dict[str, Any]] = []

        for idx, rec in enumerate(records):
            gt_kobe = int(rec.get("is_kobe_issue", 0))
            gt_complaint = int(rec.get("is_policy_complaint", 0))
            gt_bureau = rec.get("responsible_bureau")

            ml_item = ml_preds[idx] if idx < len(ml_preds) else {}
            pred_kobe = int(bool(ml_item.get("ml_is_kobe_pred", False)))
            pred_complaint = int(bool(ml_item.get("ml_is_complaint_pred", False)))
            pred_bureau = ml_item.get("ml_responsible_bureau")

            if pred_kobe == gt_kobe:
                kobe_correct += 1
            if pred_complaint == gt_complaint:
                complaint_correct += 1
            if gt_bureau:
                bureau_total += 1
                if pred_bureau == gt_bureau:
                    bureau_correct += 1

            details.append(
                {
                    "id": rec.get("id"),
                    "gt_is_kobe": gt_kobe,
                    "pred_is_kobe": pred_kobe,
                    "gt_is_complaint": gt_complaint,
                    "pred_is_complaint": pred_complaint,
                    "gt_bureau": gt_bureau,
                    "pred_bureau": pred_bureau,
                    "post_text": str(rec.get("post_text") or ""),
                }
            )

        total = len(records)
        return {
            "evaluated_count": total,
            "kobe_accuracy": round(kobe_correct / total, 3),
            "complaint_accuracy": round(complaint_correct / total, 3),
            "bureau_accuracy": round(bureau_correct / bureau_total, 3) if bureau_total > 0 else None,
            "details": details,
        }

    def _calculate_priority_with_ml(
        self,
        ai_base_priority: int,
        likes: int,
        replies: int,
        impressions: int,
        is_policy_complaint: bool,
    ) -> int:
        raw_features = np.array([[float(likes), float(replies), float(impressions)]])
        weights = np.array([0.4, 0.4, 0.2])

        engagement_score = np.dot(raw_features, weights)[0]
        engagement_boost = min(30.0, float(engagement_score) * 0.5)
        complaint_bonus = 20 if is_policy_complaint else 10

        total_score = int((ai_base_priority * 0.6) + engagement_boost + complaint_bonus)
        return max(0, min(100, total_score))

    def _get_analyzed_post_ids(self) -> Set[int]:
        """ai_analysis_results に既に記録されている sns_post_id を取得する"""
        analyzed_ids: Set[int] = set()
        offset = 0
        try:
            while True:
                res = (
                    self.supabase.table("ai_analysis_results")
                    .select("sns_post_id")
                    .range(offset, offset + FETCH_PAGE_SIZE - 1)
                    .execute()
                )
                rows = res.data if res.data and isinstance(res.data, list) else []
                if not rows:
                    break
                for row in rows:
                    if isinstance(row, dict) and row.get("sns_post_id") is not None:
                        try:
                            analyzed_ids.add(int(str(row["sns_post_id"])))
                        except (ValueError, TypeError):
                            pass
                if len(rows) < FETCH_PAGE_SIZE:
                    break
                offset += FETCH_PAGE_SIZE
        except Exception as e:
            print(f"⚠️ 既分析ID取得エラー: {e}", flush=True)
        return analyzed_ids

    def _get_unclassified_post_keys(self) -> Tuple[Set[str], Set[str]]:
        """issue_catalog 内で main_category が未分類・空・その他になっている投稿キーを取得する"""
        unclassified_original_ids: Set[str] = set()
        unclassified_texts: Set[str] = set()
        offset = 0
        try:
            while True:
                res = (
                    self.supabase.table("issue_catalog")
                    .select("original_post_id,post_text,main_category")
                    .range(offset, offset + FETCH_PAGE_SIZE - 1)
                    .execute()
                )
                rows = res.data if res.data and isinstance(res.data, list) else []
                if not rows:
                    break
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    cat = str(row.get("main_category") or "").strip().lower()
                    if cat in UNCLASSIFIED_CATEGORIES:
                        orig_id = str(row.get("original_post_id") or "").strip()
                        if orig_id:
                            unclassified_original_ids.add(orig_id)
                        clean_txt = sanitize_post_text_only(row.get("post_text"))
                        if clean_txt:
                            unclassified_texts.add(clean_txt)
                if len(rows) < FETCH_PAGE_SIZE:
                    break
                offset += FETCH_PAGE_SIZE
        except Exception as e:
            print(f"⚠️ 未分類カタログ取得エラー: {e}", flush=True)
        return unclassified_original_ids, unclassified_texts

    def _fetch_target_posts(
        self,
        limit: Optional[int] = None,
        force_reanalyze: bool = False,
    ) -> List[Dict[str, Any]]:
        """再分析は行わず、未分析または未分類の投稿のみを取得する"""
        analyzed_ids: Set[int] = set()
        unclassified_orig_ids: Set[str] = set()
        unclassified_texts: Set[str] = set()

        if not force_reanalyze:
            analyzed_ids = self._get_analyzed_post_ids()
            unclassified_orig_ids, unclassified_texts = self._get_unclassified_post_keys()

        target_posts: List[Dict[str, Any]] = []
        offset = 0

        while True:
            res = (
                self.supabase.table("sns_posts")
                .select("*")
                .order("collected_at", desc=True)
                .range(offset, offset + FETCH_PAGE_SIZE - 1)
                .execute()
            )
            rows = res.data if res.data and isinstance(res.data, list) else []
            if not rows:
                break

            for post in rows:
                if not isinstance(post, dict):
                    continue
                raw_id = post.get("id")
                try:
                    post_id_int = int(str(raw_id))
                except (ValueError, TypeError):
                    continue

                clean_text = sanitize_post_text_only(post.get("post_text"))
                orig_id_str = str(post.get("original_post_id") or "").strip()

                is_unanalyzed = post_id_int not in analyzed_ids
                is_unclassified = bool(
                    (orig_id_str and orig_id_str in unclassified_orig_ids)
                    or (clean_text and clean_text in unclassified_texts)
                )

                if force_reanalyze or is_unanalyzed or is_unclassified:
                    normalized_post = dict(post)
                    normalized_post["post_text"] = clean_text
                    target_posts.append(normalized_post)
                    if limit is not None and len(target_posts) >= limit:
                        return target_posts

            if len(rows) < FETCH_PAGE_SIZE:
                break
            offset += FETCH_PAGE_SIZE

        return target_posts

    def _analyze_sentiment_with_nl(self, text: Any) -> Tuple[float, float]:
        body_only = sanitize_post_text_only(text)
        document = language_v1.Document(
            content=body_only,
            type_=language_v1.Document.Type.PLAIN_TEXT,
        )
        sentiment_response = nl_client.analyze_sentiment(request={"document": document})
        sentiment = sentiment_response.document_sentiment
        return float(sentiment.score), float(sentiment.magnitude)

    def _analyze_sentiments_batch(self, texts: List[str]) -> List[Tuple[float, float]]:
        """Hugging Face を優先してバッチ感情分析を行い、未導入時は Cloud NL API にフォールバックする"""
        if not texts:
            return []
        if self.hf_analyzer is not None:
            hf_results = self.hf_analyzer.predict_batch(texts)
            return [(float(r["score"]), float(r["magnitude"])) for r in hf_results]
        return [self._analyze_sentiment_with_nl(t) for t in texts]

    def _classify_batch_with_gemini(
        self,
        batch_posts: List[Dict[str, Any]],
        batch_label: str = "",
    ) -> Dict[str, Dict[str, Any]]:
        if not self.use_gemini_classifier or not batch_posts:
            return {}

        input_data = [
            {
                "id": str(post.get("id")),
                "text": sanitize_post_text_only(post.get("post_text")),
            }
            for post in batch_posts
        ]
        input_text_json = json.dumps(input_data, ensure_ascii=False, separators=(",", ":"))
        prefix = f"[{batch_label}] " if batch_label else ""
        t0 = time.perf_counter()
        print(f"🤖 {prefix}Gemini判定開始 ({len(input_data)}件, model={GEMINI_MODEL})...", flush=True)

        response_gemini = genai_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=(
                "以下のSNS投稿バッチ（JSON形式・各要素のtextは投稿文のみ）を分析し、"
                "不要・無関係・ノイズ投稿を除いた神戸市関連シグナルのみJSON配列で出力してください。\n\n"
                f"# 入力テキスト\n{input_text_json}"
            ),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        elapsed = time.perf_counter() - t0
        print(f"✅ {prefix}Gemini応答完了 ({elapsed:.2f}s)", flush=True)

        response_text = response_gemini.text if response_gemini.text else "[]"
        try:
            gemini_results = json.loads(response_text)
        except json.JSONDecodeError:
            print("⚠️ JSONパースに失敗したため空リストとして扱います。", flush=True)
            gemini_results = []

        if not isinstance(gemini_results, list):
            gemini_results = []

        gemini_map: Dict[str, Dict[str, Any]] = {}
        for item in gemini_results:
            if isinstance(item, dict) and item.get("id") is not None:
                gemini_map[str(item.get("id")).strip()] = item
        return gemini_map

    def judge_kobe_issue(self, text: Any) -> Dict[str, Any]:
        clean_text = sanitize_post_text_only(text)
        has_literal_complaint = has_literal_keyword_in_post_text(clean_text, "不満")

        if not clean_text:
            return {
                "is_kobe_issue": False,
                "is_city_actionable": False,
                "responsible_entity": "判定不能",
                "responsible_bureau": None,
                "responsible_unit": None,
                "sentiment_polarity": "neutral",
                "is_policy_complaint": False,
                "has_literal_complaint_in_text": False,
                "category": None,
                "sentiment_score": 0.0,
            }

        is_spam, _ = detect_spam_or_noise(clean_text)
        if is_spam:
            return {
                "is_kobe_issue": False,
                "is_city_actionable": False,
                "responsible_entity": "判定不能",
                "responsible_bureau": None,
                "responsible_unit": None,
                "sentiment_polarity": "neutral",
                "is_policy_complaint": False,
                "has_literal_complaint_in_text": has_literal_complaint,
                "category": None,
                "sentiment_score": 0.0,
            }

        score, _ = self._analyze_sentiments_batch([clean_text])[0]
        gemini_map = (
            self._classify_batch_with_gemini([{"id": "single", "post_text": clean_text}], batch_label="single")
            if self.use_gemini_classifier
            else {}
        )
        info = gemini_map.get("single", {})

        entity = str(info.get("responsible_entity") or "判定不能").strip()
        if entity not in VALID_RESPONSIBLE_ENTITIES:
            entity = "判定不能"

        bureau, unit = _normalize_bureau_and_unit(
            info.get("responsible_bureau"),
            info.get("responsible_unit"),
        )

        is_kobe = (
            bool(info.get("is_kobe_issue", False))
            and entity == "神戸市"
            and bureau is not None
        )
        is_city_actionable = is_kobe and bool(info.get("is_city_actionable", True))
        is_complaint = is_city_actionable and bool(info.get("is_policy_complaint", False))

        raw_polarity = str(info.get("sentiment_polarity") or "").strip().lower()
        if raw_polarity in {"positive", "neutral", "negative"}:
            polarity = raw_polarity
        elif score > 0.15:
            polarity = "positive"
        elif score < -0.15:
            polarity = "negative"
        else:
            polarity = "neutral"

        return {
            "is_kobe_issue": is_kobe,
            "is_city_actionable": is_city_actionable,
            "responsible_entity": entity,
            "responsible_bureau": bureau if is_kobe else None,
            "responsible_unit": unit if is_kobe else None,
            "sentiment_polarity": polarity if is_kobe else "neutral",
            "is_policy_complaint": is_complaint,
            "has_literal_complaint_in_text": has_literal_complaint,
            "category": info.get("category") if is_kobe else None,
            "sentiment_score": round(score, 2),
        }

    def _emit_progress(
        self,
        on_progress: Optional[Callable[[Dict[str, Any]], None]],
        status: str,
        processed_count: int,
        total_count: int,
        nl_passed_count: int,
        saved_complaint_count: int,
        excluded_count: int,
        spam_skipped_count: int = 0,
    ) -> None:
        if on_progress is None:
            return
        try:
            on_progress(
                {
                    "status": status,
                    "processed_count": processed_count,
                    "total_count": total_count,
                    "nl_passed_count": nl_passed_count,
                    "saved_complaint_count": saved_complaint_count,
                    "excluded_count": excluded_count,
                    "spam_skipped_count": spam_skipped_count,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        except Exception as e:
            print(f"⚠️ 進捗コールバック通知エラー: {e}", flush=True)

    def reanalyze_posts(
        self,
        limit: Optional[int] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        skip_nl_filter: bool = False,
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """全件再分析は行わず、未分析・未分類の投稿のみを分析する"""
        return self.analyze_and_classify_posts(
            limit=limit,
            batch_size=batch_size,
            force_reanalyze=False,
            skip_nl_filter=skip_nl_filter,
            on_progress=on_progress,
        )

    def analyze_and_classify_posts(
        self,
        limit: Optional[int] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        force_reanalyze: bool = False,
        skip_nl_filter: bool = False,
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        run_start = time.perf_counter()
        processed_count = 0
        nl_passed_count = 0
        saved_complaint_count = 0
        excluded_count = 0
        spam_skipped_count = 0
        total_count = 0

        try:
            reset_stop_ai()

            # 再分析は行わず、未分析・未分類のみを対象とする
            posts = self._fetch_target_posts(limit=limit, force_reanalyze=False)
            if not posts:
                print("対象の未分析・未分類 sns_posts データがありません。", flush=True)
                self._emit_progress(on_progress, "completed", 0, 0, 0, 0, 0, 0)
                return {
                    "status": "completed",
                    "force_reanalyze": False,
                    "processed_count": 0,
                    "total_count": 0,
                    "nl_passed_count": 0,
                    "saved_complaint_count": 0,
                    "excluded_count": 0,
                    "spam_skipped_count": 0,
                }

            safe_batch_size = max(1, int(batch_size))
            total_count = len(posts)
            total_batches = (total_count + safe_batch_size - 1) // safe_batch_size
            self._emit_progress(
                on_progress,
                "running",
                processed_count,
                total_count,
                nl_passed_count,
                saved_complaint_count,
                excluded_count,
                spam_skipped_count,
            )

            stopped_early = False

            for batch_idx in range(total_batches):
                if is_ai_stop_requested():
                    stopped_early = True
                    break

                start_idx = batch_idx * safe_batch_size
                batch_posts = posts[start_idx : start_idx + safe_batch_size]
                non_spam_posts: List[Tuple[int, Dict[str, Any], str]] = []
                candidates_for_gemini: List[Dict[str, Any]] = []
                sentiment_by_post_id: Dict[int, Tuple[float, float]] = {}

                # 1. スパム・除外ワード判定
                for post in batch_posts:
                    if is_ai_stop_requested():
                        stopped_early = True
                        break

                    post_id = int(str(post.get("id")))
                    text = sanitize_post_text_only(post.get("post_text"))

                    is_spam, spam_reason = detect_spam_or_noise(text)
                    if is_spam:
                        insert_ai_analysis(
                            {
                                "sns_post_id": post_id,
                                "is_valid_issue": False,
                                "post_type": spam_reason,
                                "sentiment_score": 0.0,
                                "priority_score": 0,
                                "analyzed_at": datetime.now(timezone.utc).isoformat(),
                            }
                        )
                        processed_count += 1
                        excluded_count += 1
                        spam_skipped_count += 1
                        self._emit_progress(
                            on_progress,
                            "running",
                            processed_count,
                            total_count,
                            nl_passed_count,
                            saved_complaint_count,
                            excluded_count,
                            spam_skipped_count,
                        )
                        continue

                    non_spam_posts.append((post_id, post, text))

                if stopped_early:
                    break

                # 2. Hugging Face（優先）で感情スコアをバッチ算出
                if non_spam_posts:
                    texts_batch = [item[2] for item in non_spam_posts]
                    sentiments_batch = self._analyze_sentiments_batch(texts_batch)

                    for (post_id, post, text), (sent_score, sent_mag) in zip(non_spam_posts, sentiments_batch):
                        processed_count += 1
                        if not skip_nl_filter and not is_in_target_sentiment_range(sent_score):
                            insert_ai_analysis(
                                {
                                    "sns_post_id": post_id,
                                    "is_valid_issue": False,
                                    "post_type": "out_of_score_range",
                                    "sentiment_score": sent_score,
                                    "priority_score": 0,
                                    "analyzed_at": datetime.now(timezone.utc).isoformat(),
                                }
                            )
                            excluded_count += 1
                            continue

                        nl_passed_count += 1
                        sentiment_by_post_id[post_id] = (sent_score, sent_mag)
                        candidates_for_gemini.append({**post, "post_text": text})

                    self._emit_progress(
                        on_progress,
                        "running",
                        processed_count,
                        total_count,
                        nl_passed_count,
                        saved_complaint_count,
                        excluded_count,
                        spam_skipped_count,
                    )

                if stopped_early:
                    break

                # 3. ML推論で一次判定し、必要なものだけ Gemini に渡す
                if candidates_for_gemini:
                    ml_map: Dict[str, Dict[str, Any]] = {}
                    if self.ml_classifier is not None:
                        try:
                            ml_preds = self.ml_classifier.predict(
                                [sanitize_post_text_only(p.get("post_text")) for p in candidates_for_gemini]
                            )
                            for p_item, m_item in zip(candidates_for_gemini, ml_preds):
                                ml_map[str(p_item.get("id"))] = m_item
                        except Exception as ml_err:
                            print(f"⚠️ ML推論をスキップしました: {ml_err}", flush=True)
                            ml_map = {}

                    gemini_targets: List[Dict[str, Any]] = []
                    for post in candidates_for_gemini:
                        pid_key = str(post.get("id"))
                        ml_info = ml_map.get(pid_key, {})
                        ml_prob = ml_info.get("ml_is_kobe_prob")
                        if (
                            self.use_gemini_classifier
                            and self.ml_classifier is not None
                            and ml_prob is not None
                            and float(ml_prob) < self.gemini_ml_skip_threshold
                        ):
                            continue
                        gemini_targets.append(post)

                    gemini_map = (
                        self._classify_batch_with_gemini(
                            gemini_targets,
                            batch_label=f"batch {batch_idx + 1}/{total_batches}",
                        )
                        if gemini_targets and self.use_gemini_classifier
                        else {}
                    )

                    for post in candidates_for_gemini:
                        if is_ai_stop_requested():
                            stopped_early = True
                            break

                        post_id = int(str(post.get("id")))
                        post_id_key = str(post_id)
                        text = sanitize_post_text_only(post.get("post_text"))
                        cloud_sentiment_score, sentiment_magnitude = sentiment_by_post_id[post_id]

                        gemini_info = gemini_map.get(post_id_key, {})
                        ml_info = ml_map.get(post_id_key, {})

                        if gemini_info:
                            responsible_entity = str(gemini_info.get("responsible_entity") or "判定不能").strip()
                            if responsible_entity not in VALID_RESPONSIBLE_ENTITIES:
                                responsible_entity = "判定不能"

                            responsible_bureau, responsible_unit = _normalize_bureau_and_unit(
                                gemini_info.get("responsible_bureau"),
                                gemini_info.get("responsible_unit"),
                            )
                            if responsible_bureau is None and ml_info.get("ml_responsible_bureau"):
                                responsible_bureau, responsible_unit = _normalize_bureau_and_unit(
                                    ml_info.get("ml_responsible_bureau"),
                                    None,
                                )

                            is_kobe_issue = (
                                bool(gemini_info.get("is_kobe_issue", False))
                                and responsible_entity == "神戸市"
                                and responsible_bureau is not None
                            )
                            is_city_actionable = is_kobe_issue and bool(
                                gemini_info.get("is_city_actionable", True)
                            )
                            gemini_policy_complaint = bool(gemini_info.get("is_policy_complaint", False))
                            if ml_info.get("ml_is_complaint_pred") is True:
                                gemini_policy_complaint = True

                            raw_polarity = str(gemini_info.get("sentiment_polarity") or "").strip().lower()
                            raw_category = gemini_info.get("category")
                            category = (
                                str(raw_category).strip()
                                if isinstance(raw_category, str) and str(raw_category).strip()
                                else "その他"
                            )
                        else:
                            responsible_bureau, responsible_unit = _normalize_bureau_and_unit(
                                ml_info.get("ml_responsible_bureau"),
                                None,
                            )
                            is_kobe_issue = bool(ml_info.get("ml_is_kobe_pred", False)) and (
                                responsible_bureau is not None
                            )
                            responsible_entity = "神戸市" if is_kobe_issue else "判定不能"
                            is_city_actionable = is_kobe_issue
                            gemini_policy_complaint = bool(ml_info.get("ml_is_complaint_pred", False))
                            raw_polarity = ""
                            category = "その他"

                        if raw_polarity in {"positive", "neutral", "negative"}:
                            polarity = raw_polarity
                        elif cloud_sentiment_score > 0.15:
                            polarity = "positive"
                        elif cloud_sentiment_score < -0.15:
                            polarity = "negative"
                        else:
                            polarity = "neutral"

                        if not (is_kobe_issue and is_city_actionable and responsible_bureau):
                            exclude_type = (
                                f"non_kobe:{responsible_entity}"
                                if responsible_entity != "神戸市"
                                else "non_city_actionable"
                            )
                            insert_ai_analysis(
                                {
                                    "sns_post_id": post_id,
                                    "is_valid_issue": False,
                                    "post_type": exclude_type,
                                    "sentiment_score": cloud_sentiment_score,
                                    "priority_score": 0,
                                    "analyzed_at": datetime.now(timezone.utc).isoformat(),
                                }
                            )
                            excluded_count += 1
                            self._emit_progress(
                                on_progress,
                                "running",
                                processed_count,
                                total_count,
                                nl_passed_count,
                                saved_complaint_count,
                                excluded_count,
                                spam_skipped_count,
                            )
                            continue

                        raw_likes = (
                            post.get("likes_count")
                            if post.get("likes_count") is not None
                            else post.get("likes", 0)
                        )
                        likes = (
                            int(float(raw_likes))
                            if isinstance(raw_likes, (int, float, str)) and not isinstance(raw_likes, bool)
                            else 0
                        )

                        raw_replies = post.get("replies_count", 0)
                        replies = (
                            int(float(raw_replies))
                            if isinstance(raw_replies, (int, float, str)) and not isinstance(raw_replies, bool)
                            else 0
                        )

                        abs_sentiment = abs(cloud_sentiment_score)
                        magnitude_factor = min(10.0, sentiment_magnitude)
                        base_priority = int((abs_sentiment * 65) + (magnitude_factor * 3)) + 20
                        base_priority = max(10, min(100, base_priority))

                        final_priority = self._calculate_priority_with_ml(
                            ai_base_priority=base_priority,
                            likes=likes,
                            replies=replies,
                            impressions=0,
                            is_policy_complaint=gemini_policy_complaint,
                        )

                        now_iso = datetime.now(timezone.utc).isoformat()
                        if gemini_policy_complaint:
                            issue_post_type = "policy_complaint"
                        elif polarity == "negative":
                            issue_post_type = "kobe_negative_signal"
                        elif polarity == "positive":
                            issue_post_type = "kobe_positive_signal"
                        else:
                            issue_post_type = "kobe_neutral_signal"

                        insert_ai_analysis(
                            {
                                "sns_post_id": post_id,
                                "is_valid_issue": True,
                                "post_type": issue_post_type,
                                "sentiment_score": cloud_sentiment_score,
                                "priority_score": final_priority,
                                "analyzed_at": now_iso,
                            }
                        )

                        catalog_data = {
                            "platform": post.get("platform") or "X",
                            "original_post_id": post.get("original_post_id"),
                            "post_text": text,
                            "post_type": issue_post_type,
                            "ward": post.get("ward"),
                            "matched_area": post.get("matched_area"),
                            "main_category": category,
                            "sub_category": None,
                            "detail_category": None,
                            "ai_summary": None,
                            "sentiment_score": cloud_sentiment_score,
                            "total_priority_score": final_priority,
                            "likes_count": likes,
                        }

                        catalog_res = upsert_issue_catalog(catalog_data)
                        if (
                            catalog_res
                            and hasattr(catalog_res, "data")
                            and isinstance(catalog_res.data, list)
                            and len(catalog_res.data) > 0
                        ):
                            first_row = catalog_res.data[0]
                            if isinstance(first_row, dict) and first_row.get("id") is not None:
                                link_issue_and_post(
                                    issue_id=int(str(first_row["id"])),
                                    sns_post_id=post_id,
                                )

                        saved_complaint_count += 1
                        self._emit_progress(
                            on_progress,
                            "running",
                            processed_count,
                            total_count,
                            nl_passed_count,
                            saved_complaint_count,
                            excluded_count,
                            spam_skipped_count,
                        )

                if stopped_early:
                    break

            total_elapsed_s = time.perf_counter() - run_start
            avg_ms_per_post = (total_elapsed_s * 1000 / processed_count) if processed_count > 0 else 0.0
            final_status = "stopped" if stopped_early else "completed"
            print(
                f"完了: {processed_count}/{total_count}件処理, 保存{saved_complaint_count}件, "
                f"除外{excluded_count}件, 所要{total_elapsed_s:.2f}s (平均{avg_ms_per_post:.1f}ms)",
                flush=True,
            )
            self._emit_progress(
                on_progress,
                final_status,
                processed_count,
                total_count,
                nl_passed_count,
                saved_complaint_count,
                excluded_count,
                spam_skipped_count,
            )
            return {
                "status": final_status,
                "force_reanalyze": False,
                "processed_count": processed_count,
                "total_count": total_count,
                "nl_passed_count": nl_passed_count,
                "saved_complaint_count": saved_complaint_count,
                "excluded_count": excluded_count,
                "spam_skipped_count": spam_skipped_count,
            }

        except Exception as e:
            print(f"統合処理中にエラーが発生しました: {e}", flush=True)
            self._emit_progress(
                on_progress,
                "error",
                processed_count,
                total_count,
                nl_passed_count,
                saved_complaint_count,
                excluded_count,
                spam_skipped_count,
            )
            return {
                "status": "error",
                "force_reanalyze": False,
                "processed_count": processed_count,
                "total_count": total_count,
                "nl_passed_count": nl_passed_count,
                "saved_complaint_count": saved_complaint_count,
                "excluded_count": excluded_count,
                "spam_skipped_count": spam_skipped_count,
                "error": str(e),
            }

    def extract_policy_complaints(
        self,
        limit: Optional[int] = None,
        bureau: Optional[str] = None,
        unit: Optional[str] = None,
        literal_complaint_only: bool = False,
    ) -> List[Dict[str, Any]]:
        complaints: List[Dict[str, Any]] = []
        offset = 0
        target_bureau = bureau.strip() if isinstance(bureau, str) and bureau.strip() else None
        target_unit = unit.strip() if isinstance(unit, str) and unit.strip() else None

        while True:
            page_end = offset + FETCH_PAGE_SIZE - 1
            res = (
                self.supabase.table("issue_catalog")
                .select("*")
                .in_(
                    "post_type",
                    [
                        "policy_complaint",
                        "kobe_policy_issue",
                        "kobe_negative_signal",
                        "kobe_positive_signal",
                        "kobe_neutral_signal",
                    ],
                )
                .order("total_priority_score", desc=True)
                .range(offset, page_end)
                .execute()
            )
            rows = res.data if res.data and isinstance(res.data, list) else []
            if not rows:
                break

            for row in rows:
                if not isinstance(row, dict):
                    continue

                post_body = sanitize_post_text_only(row.get("post_text"))
                if not post_body:
                    continue

                has_literal_complaint = has_literal_keyword_in_post_text(post_body, "不満")
                if literal_complaint_only and not has_literal_complaint:
                    continue

                raw_score = row.get("sentiment_score")
                if isinstance(raw_score, bool) or raw_score is None:
                    score_val = 0.0
                elif isinstance(raw_score, (int, float, str)):
                    try:
                        score_val = float(raw_score)
                    except (ValueError, TypeError):
                        continue
                else:
                    continue

                matched_bureau: Optional[str] = None
                matched_unit: Optional[str] = None
                for valid_b in VALID_KOBE_BUREAUS:
                    if valid_b in post_body:
                        matched_bureau = valid_b
                        break

                candidate_bureaus = [matched_bureau] if matched_bureau else list(VALID_KOBE_BUREAUS)
                for b_name in candidate_bureaus:
                    for u_name in KOBE_ORG_STRUCTURE.get(b_name, []):
                        if u_name in post_body:
                            matched_unit = u_name
                            if matched_bureau is None:
                                matched_bureau = b_name
                            break
                    if matched_unit:
                        break

                if target_bureau and matched_bureau != target_bureau:
                    continue

                if target_unit:
                    if not matched_unit or target_unit not in matched_unit:
                        continue

                if score_val > 0.15:
                    polarity = "positive"
                elif score_val < -0.15:
                    polarity = "negative"
                else:
                    polarity = "neutral"

                enriched_row = {
                    "id": row.get("id"),
                    "post_text": post_body,
                    "post_type": row.get("post_type") or "kobe_neutral_signal",
                    "ward": row.get("ward"),
                    "matched_area": row.get("matched_area"),
                    "main_category": row.get("main_category") or "その他",
                    "sentiment_score": round(score_val, 2),
                    "total_priority_score": row.get("total_priority_score", 0),
                    "likes_count": row.get("likes_count", 0),
                    "responsible_bureau": matched_bureau,
                    "responsible_unit": matched_unit,
                    "is_city_actionable": True,
                    "sentiment_polarity": polarity,
                    "has_literal_complaint_in_text": has_literal_complaint,
                }
                complaints.append(enriched_row)

                if limit is not None and len(complaints) >= limit:
                    return complaints

            if len(rows) < FETCH_PAGE_SIZE:
                break
            offset += FETCH_PAGE_SIZE

        return complaints

    def cluster_bureau_signals(
        self,
        bureau: Optional[str] = None,
        unit: Optional[str] = None,
        n_clusters: Optional[int] = None,
        max_clusters: int = 6,
    ) -> Dict[str, Any]:
        items = self.extract_policy_complaints(limit=None, bureau=bureau, unit=unit)
        total = len(items)

        if total == 0:
            return {
                "method": "tfidf_kmeans" if SKLEARN_AVAILABLE else "overview_grouping",
                "bureau": bureau,
                "unit": unit,
                "total_signals": 0,
                "cluster_count": 0,
                "clusters": [],
            }

        if n_clusters is not None and n_clusters >= 1:
            k = min(total, int(n_clusters))
        else:
            k = 1 if total < 4 else min(max_clusters, max(2, int(math.sqrt(total / 2)) + 1), total)

        docs = [sanitize_post_text_only(item.get("post_text")) for item in items]
        assignments: List[int] = [0] * total
        top_terms_by_cluster: Dict[int, List[str]] = defaultdict(list)

        if k > 1 and SKLEARN_AVAILABLE:
            try:
                vectorizer = TfidfVectorizer(
                    tokenizer=_tokenize_for_clustering,
                    lowercase=False,
                    max_features=300,
                )
                tfidf_matrix = vectorizer.fit_transform(docs)
                if tfidf_matrix.shape[1] >= k:
                    km = KMeans(n_clusters=k, n_init=10, random_state=42)
                    labels = km.fit_predict(tfidf_matrix)
                    assignments = [int(x) for x in labels]
                    feature_names = vectorizer.get_feature_names_out()
                    for c_idx in range(k):
                        center = km.cluster_centers_[c_idx]
                        top_indices = np.argsort(center)[::-1][:5]
                        top_terms_by_cluster[c_idx] = [
                            str(feature_names[i]) for i in top_indices if center[i] > 0
                        ]
                else:
                    k = 1
            except Exception as e:
                print(f"⚠️ TF-IDF/KMeans 実行エラー: {e}", flush=True)
                assignments = [0] * total
                k = 1

        grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for idx, c_id in enumerate(assignments):
            grouped[c_id].append(items[idx])

        clusters_out: List[Dict[str, Any]] = []
        for c_id, c_items in sorted(grouped.items(), key=lambda kv: len(kv[1]), reverse=True):
            term_counter: Counter = Counter()
            polarity_counter: Counter = Counter()
            scores: List[float] = []

            for it in c_items:
                body_str = sanitize_post_text_only(it.get("post_text"))
                term_counter.update(_tokenize_for_clustering(body_str))
                polarity_counter[str(it.get("sentiment_polarity") or "neutral")] += 1
                raw_s = it.get("sentiment_score")
                if isinstance(raw_s, (int, float, str)) and not isinstance(raw_s, bool):
                    try:
                        scores.append(float(raw_s))
                    except (ValueError, TypeError):
                        pass

            keywords = top_terms_by_cluster.get(c_id) or [
                w for w, _ in term_counter.most_common(5)
            ]
            avg_score = round(sum(scores) / len(scores), 2) if scores else 0.0
            sample_posts = [
                sanitize_post_text_only(it.get("post_text"))
                for it in c_items[:3]
                if sanitize_post_text_only(it.get("post_text"))
            ]

            clusters_out.append(
                {
                    "cluster_id": int(c_id),
                    "count": len(c_items),
                    "average_sentiment_score": avg_score,
                    "top_keywords": keywords,
                    "sentiment_breakdown": {
                        "positive": polarity_counter.get("positive", 0),
                        "neutral": polarity_counter.get("neutral", 0),
                        "negative": polarity_counter.get("negative", 0),
                    },
                    "sample_posts": sample_posts,
                }
            )

        return {
            "method": "tfidf_kmeans" if (SKLEARN_AVAILABLE and len(clusters_out) > 1) else "overview_grouping",
            "bureau": bureau,
            "unit": unit,
            "total_signals": total,
            "cluster_count": len(clusters_out),
            "clusters": clusters_out,
        }

    def analyze_policy_complaints(
        self,
        limit: Optional[int] = None,
        bureau: Optional[str] = None,
        unit: Optional[str] = None,
        use_llm_summary: bool = True,
        literal_complaint_only: bool = False,
    ) -> Dict[str, Any]:
        complaints = self.extract_policy_complaints(
            limit=limit,
            bureau=bureau,
            unit=unit,
            literal_complaint_only=literal_complaint_only,
        )
        total_count = len(complaints)

        if total_count == 0:
            return {
                "literal_complaint_only": literal_complaint_only,
                "total_count": 0,
                "city_actionable_count": 0,
                "sentiment_breakdown": {"positive": 0, "neutral": 0, "negative": 0},
                "score_range": {
                    "min": DEFAULT_SENTIMENT_SCORE_MIN,
                    "max": DEFAULT_SENTIMENT_SCORE_MAX,
                },
                "average_sentiment_score": None,
                "average_priority_score": None,
                "by_bureau": {},
                "by_unit": {},
                "by_category": {},
                "unsupervised_overview": {
                    "method": "tfidf_kmeans" if SKLEARN_AVAILABLE else "overview_grouping",
                    "bureau": bureau,
                    "unit": unit,
                    "total_signals": 0,
                    "cluster_count": 0,
                    "clusters": [],
                },
                "top_complaints": [],
                "analysis": {"key_themes": []},
            }

        by_bureau: Dict[str, int] = {}
        by_unit: Dict[str, int] = {}
        by_category: Dict[str, int] = {}
        sentiment_breakdown = {"positive": 0, "neutral": 0, "negative": 0}
        sentiment_sum = 0.0
        priority_sum = 0
        formatted_items: List[Dict[str, Any]] = []

        for item in complaints:
            bureau_name = str(item.get("responsible_bureau") or "未分類")
            by_bureau[bureau_name] = by_bureau.get(bureau_name, 0) + 1

            unit_name = str(item.get("responsible_unit") or "未指定")
            by_unit[unit_name] = by_unit.get(unit_name, 0) + 1

            category = str(item.get("main_category") or "その他")
            by_category[category] = by_category.get(category, 0) + 1

            polarity = str(item.get("sentiment_polarity") or "neutral")
            if polarity in sentiment_breakdown:
                sentiment_breakdown[polarity] += 1

            raw_s = item.get("sentiment_score")
            score_val = (
                float(raw_s)
                if isinstance(raw_s, (int, float, str)) and not isinstance(raw_s, bool)
                else 0.0
            )
            raw_p = item.get("total_priority_score")
            prio_val = (
                int(float(raw_p))
                if isinstance(raw_p, (int, float, str)) and not isinstance(raw_p, bool)
                else 0
            )
            sentiment_sum += score_val
            priority_sum += prio_val

            raw_l = item.get("likes_count")
            likes_val = (
                int(float(raw_l))
                if isinstance(raw_l, (int, float, str)) and not isinstance(raw_l, bool)
                else 0
            )

            clean_body = sanitize_post_text_only(item.get("post_text"))

            formatted_items.append(
                {
                    "id": item.get("id"),
                    "post_text": clean_body,
                    "post_type": item.get("post_type") or "kobe_neutral_signal",
                    "sentiment_polarity": polarity,
                    "is_city_actionable": True,
                    "has_literal_complaint_in_text": bool(
                        item.get("has_literal_complaint_in_text", False)
                    ),
                    "responsible_bureau": bureau_name,
                    "responsible_unit": unit_name,
                    "category": category,
                    "ward": item.get("ward"),
                    "matched_area": item.get("matched_area"),
                    "sentiment_score": round(score_val, 2),
                    "priority_score": prio_val,
                    "likes_count": likes_val,
                }
            )

        unsupervised_overview = self.cluster_bureau_signals(bureau=bureau, unit=unit)
        analysis_payload: Dict[str, Any] = {"key_themes": []}

        if use_llm_summary and self.use_gemini_classifier:
            sample_for_llm = [
                {
                    "id": x["id"],
                    "post_text": x["post_text"],
                    "responsible_bureau": x["responsible_bureau"],
                    "responsible_unit": x["responsible_unit"],
                    "category": x["category"],
                    "sentiment_polarity": x["sentiment_polarity"],
                }
                for x in formatted_items[:40]
            ]
            try:
                summary_res = genai_client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=(
                        "以下の投稿文データ（JSON）をもとにテーマ別件数をJSONで返してください。\n\n"
                        + json.dumps(sample_for_llm, ensure_ascii=False)
                    ),
                    config=types.GenerateContentConfig(
                        system_instruction=POLICY_SUMMARY_PROMPT,
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                parsed = json.loads(summary_res.text or "{}")
                if isinstance(parsed, dict) and isinstance(parsed.get("key_themes"), list):
                    analysis_payload = {"key_themes": parsed["key_themes"]}
            except Exception as e:
                print(f"⚠️ テーマ集計生成エラー: {e}", flush=True)

        return {
            "literal_complaint_only": literal_complaint_only,
            "total_count": total_count,
            "city_actionable_count": total_count,
            "sentiment_breakdown": sentiment_breakdown,
            "score_range": {
                "min": DEFAULT_SENTIMENT_SCORE_MIN,
                "max": DEFAULT_SENTIMENT_SCORE_MAX,
            },
            "average_sentiment_score": round(sentiment_sum / total_count, 2),
            "average_priority_score": round(priority_sum / total_count, 1),
            "by_bureau": by_bureau,
            "by_unit": by_unit,
            "by_category": by_category,
            "unsupervised_overview": unsupervised_overview,
            "top_complaints": formatted_items[:10],
            "analysis": analysis_payload,
        }


if __name__ == "__main__":
    print("🧪 統合AI分析エンジン（未分析・未分類のみ分析モード）を起動します...\n", flush=True)
    engine = IntegratedAnalysisEngine()
    engine.analyze_and_classify_posts(limit=None, force_reanalyze=False)