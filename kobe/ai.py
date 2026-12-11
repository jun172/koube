import json
import math
import os
import pickle
import re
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

load_dotenv()

# 各種クライアントの初期化
nl_client = language_v1.LanguageServiceClient()
genai_client = genai.Client()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

# ポジティブ・中立・ネガティブを含めて精製対象とするため、デフォルトは全感情レンジ（-1.0 〜 +1.0）
POLICY_COMPLAINT_SCORE_MIN = -0.7
POLICY_COMPLAINT_SCORE_MAX = -0.15
DEFAULT_SENTIMENT_SCORE_MIN = -1.0
DEFAULT_SENTIMENT_SCORE_MAX = 1.0
DEFAULT_BATCH_SIZE = 50
FETCH_PAGE_SIZE = 1000
DEFAULT_LABEL_TXT_PATH = os.environ.get("KOBE_LABEL_TXT_PATH", "Label.txt")
DEFAULT_ML_MODEL_PATH = os.environ.get("KOBE_ML_MODEL_PATH", "kobe_signal_ml.pkl")

VALID_RESPONSIBLE_ENTITIES = {"神戸市", "兵庫県", "国", "民間・個人", "判定不能"}

# 2026年（令和8年）10月現在の神戸市全組織マスタ（局・室・区役所/支所・消防/公営企業・委員会/事務局 → 部・課・事業所）
KOBE_ORG_STRUCTURE: Dict[str, List[str]] = {
    # 1. 市長部局（本庁・局室）
    "危機管理局": [
        "防災企画課",
        "危機対策課",
        "防犯対策課",
    ],
    "会計室": [
        "会計課",
        "区会計管理者（東灘・灘・中央・兵庫・北・長田・須磨・垂水・西）",
    ],
    "企画調整局": [
        "企画課",
        "政策課",
        "調整課",
        "都市デザイン課",
        "大学・教育連携推進課",
        "東京事務所",
        "秘書室",
        "秘書課",
        "広報戦略部",
        "デジタル戦略部",
        "行政事務センター",
        "医療産業都市部",
    ],
    "地域協働局": [
        "地域協働課",
        "地域活性課",
        "SDGs推進課",
        "企業連携推進課",
        "区役所課",
        "住民課",
        "三宮証明サービスコーナー",
        "男女共同参画課",
        "男女共同参画センター",
        "市民情報サービス課",
        "消費生活センター",
    ],
    "行財政局": [
        "総務課",
        "チャレンジドオフィス",
        "歴史公文書館",
        "業務改革課",
        "庁舎課",
        "法務支援課",
        "人事課",
        "組織編成課",
        "給与課",
        "厚生課",
        "総務事務センター",
        "財務課",
        "契約監理課",
        "資産活用課",
        "職員研修所",
        "税務部",
        "市税事務所",
        "税務課",
        "税制企画課",
        "市民税企画課",
        "市民税第1課",
        "市民税第2課",
        "法人税務課",
        "固定資産税調整課",
        "固定資産税土地課",
        "固定資産税家屋課",
        "収税企画課",
        "収税第1課",
        "収税第2課",
        "収税第3課",
        "収税第4課",
        "特別滞納整理課",
        "収納管理課",
    ],
    "文化スポーツ局": [
        "総務課",
        "公民館7館",
        "スポーツ交流課",
        "文化交流課",
        "文化財課",
        "小磯記念美術館",
        "神戸ゆかりの美術館",
        "博物館",
        "事業課",
        "学芸課",
        "中央図書館",
        "利用サービス課",
        "地域図書館11館",
    ],
    "福祉局": [
        "政策課",
        "相談支援課",
        "人権推進課",
        "くらし支援課",
        "更生センター",
        "更生援護相談所",
        "高齢福祉課",
        "介護保険課",
        "国保年金医療課",
        "保険年金事務センター",
        "障害福祉課",
        "障害者支援課",
        "障害者更生相談所",
        "監査指導課",
    ],
    "健康局": [
        "政策課",
        "地域医療課",
        "食品衛生課",
        "環境衛生課",
        "動物管理センター",
        "斎園管理課",
        "墓園管理センター",
        "斎場管理センター",
        "精神保健福祉センター",
        "保健センター",
        "保健所",
        "保健課",
        "口腔保健支援センター",
        "医務薬務課",
        "家庭支援課",
        "衛生監視事務所",
        "食品衛生検査所",
        "食肉衛生検査所",
        "健康科学研究所",
        "第1衛生研究部",
        "第2衛生研究部",
    ],
    "こども家庭局": [
        "こども企画課",
        "こども未来課",
        "こども青少年課",
        "家庭支援課",
        "子育て支援課",
        "若葉学園",
        "総合療育センター",
        "東部療育センター",
        "西部療育センター",
        "幼保振興課",
        "保育所（市立57園）",
        "幼保事業課",
        "こども家庭センター（児童相談所）",
    ],
    "環境局": [
        "環境企画課",
        "脱炭素推進課",
        "業務課",
        "淡河環境センター",
        "資源リサイクルセンター",
        "資源循環課",
        "施設課",
        "妙賀山クリーンセンター",
        "苅藻島クリーンセンター",
        "落合クリーンセンター",
        "事業所（9区各事業所）",
        "自動車管理事務所",
        "クリーンセンター",
        "布施畑環境センター",
        "環境保全課",
        "事業系廃棄物対策課",
        "自然環境課",
    ],
    "経済観光局": [
        "経済政策課",
        "企業立地課",
        "国際課",
        "新産業・科学技術課",
        "シアトルビジネスオフィス",
        "ものづくり産業課",
        "商業流通課",
        "観光企画課",
        "農政計画課",
        "農水産課",
        "西農業振興センター",
        "北農業振興センター",
        "中央卸売市場運営本部",
        "経営課",
        "本場",
        "東部市場",
        "西部市場",
    ],
    "建設局": [
        "総務課",
        "事業用地課",
        "技術管理課",
        "職員技術研修所",
        "道路管理課",
        "道路計画課",
        "道路工務課",
        "駅前魅力創造課",
        "自転車課",
        "建設事務所",
        "森林・防災部",
        "防災課",
        "河川課",
        "森林課",
        "湾岸・広域幹線道路本部",
        "推進課",
        "下水道部",
        "経営管理課",
        "計画課",
        "管路課",
        "施設課",
        "水環境センター",
        "公園部",
        "管理課",
        "企画課",
        "魅力創造課",
        "整備課",
        "森林整備事務所",
        "王子公園再整備本部",
        "王子公園再整備課",
        "王子動物園",
    ],
    "都市局": [
        "総務課",
        "都市計画課",
        "都市づくり課",
        "未来都市推進課",
        "交通政策課",
        "景観政策課",
        "まち再生推進課",
        "駅まち推進課",
        "都心再整備本部",
        "都心再整備部",
        "都心三宮再整備課",
        "地域整備推進課",
        "用地活用推進課",
        "工務課",
        "内陸・臨海振興課",
        "産業団地整備課",
    ],
    "建築住宅局": [
        "政策課",
        "住宅整備課",
        "住宅建設課",
        "住宅管理課",
        "技術管理課",
        "建築課",
        "設備課",
        "保全課",
        "建築指導部",
        "建築調整課",
        "建築安全課",
        "安全対策課",
    ],
    "港湾局": [
        "経営企画課",
        "振興課",
        "経営課",
        "海務課",
        "神戸港管理事務所",
        "港湾計画課",
        "物流戦略課",
        "工務課",
        "海岸防災課",
        "ウォーターフロント再開発部",
        "ウォーターフロント再開発推進課",
        "空港戦略部",
        "空港調整課",
        "空港整備課",
        "誘致戦略課",
    ],
    # 2. 区役所・支所
    "9区役所": [
        "総務部",
        "地域協働課",
        "市民課",
        "保険年金医療課",
        "保健福祉部（福祉事務所）",
        "保健福祉課",
        "生活支援課",
    ],
    "北神区役所・支所": [
        "北神区役所",
        "市民課",
        "地域協働課",
        "保健福祉課",
        "須磨区役所 北須磨支所",
        "保険年金医療課",
        "生活支援課",
        "西区役所 玉津支所",
    ],
    # 3. 消防局・公営企業局
    "消防局": [
        "総務部",
        "総務課",
        "職員課",
        "施設課",
        "予防部",
        "予防課",
        "査察課",
        "危険物保安課",
        "警防部",
        "警防課",
        "消防団支援課",
        "司令課",
        "航空機動隊",
        "救急部",
        "救急課",
        "市民防災総合センター",
        "消防署",
        "総務査察課",
        "消防防災課",
    ],
    "水道局": [
        "経営企画課",
        "営業課",
        "技術企画課",
        "配水課",
        "給水課",
        "水質試験所",
        "水道管理事務所",
        "浄水統括事務所",
        "施設課",
        "設備課",
        "上ヶ原浄水事務所",
        "千刈浄水事務所",
    ],
    "交通局": [
        "経営企画課",
        "人事総務課",
        "営業課",
        "自動車部",
        "市バス経営課",
        "市バス車両課",
        "営業所（石屋川・中央）",
        "高速鉄道部",
        "地下鉄経営課",
        "運輸課",
        "地下鉄職員研修所",
        "施設課（保線区）",
        "電気システム課",
        "地下鉄車両課",
    ],
    # 4. 行政委員会事務局・市会事務局
    "教育委員会事務局": [
        "教育総務課",
        "教職員人事課",
        "教職員給与課",
        "学校経営支援課",
        "学校環境整備課",
        "健康教育課",
        "学びの推進課",
        "児童生徒課",
        "特別支援教育課",
        "教職員研修所",
    ],
    "選挙管理委員会事務局": [
        "市選挙管理委員会事務局",
        "区選挙管理委員会事務局（9区）",
    ],
    "人事委員会事務局": [
        "調査課",
        "任用課",
    ],
    "監査事務局": [
        "第1課",
        "第2課",
        "第3課",
    ],
    "農業委員会事務局": [
        "事務局直轄運営",
    ],
    "市会事務局": [
        "総務課",
        "議事課",
        "政策調査課",
    ],
    "固定資産評価審査委員会": [
        "固定資産評価審査委員会",
    ],
}

VALID_KOBE_BUREAUS: Set[str] = set(KOBE_ORG_STRUCTURE.keys())
VALID_KOBE_UNITS: Set[str] = {
    unit for units in KOBE_ORG_STRUCTURE.values() for unit in units
}

VALID_POLICY_LEVERS = {
    "インフラ・公共事業整備",
    "制度・条例・補助設計",
    "予算配分・重点投資",
    "行政サービス・窓口/DX改善",
    "施設・交通の運用改善",
}

_ORG_CATALOG_TEXT = "\n".join(
    f"- {bureau}: {', '.join(units)}"
    for bureau, units in KOBE_ORG_STRUCTURE.items()
)

SYSTEM_PROMPT = f"""あなたは神戸市の政策企画・広聴分析担当です。
本システムは「ノイズだらけのSNS投稿を、2026年（令和8年）10月現在の神戸市組織と施策手段に照らし、行政が扱える神戸市関連シグナル（ポジティブ評価・中立的な指摘/情報・不満/改善要望）へ精製するフィルター」です。
神戸市とは関係のない投稿は必ず除外し、神戸市の所管組織・施策・行政サービスに関わる投稿のみをポジティブ・中立・ネガティブ問わず精製対象として判定してください。

出力トークン節約のため、入力テキスト本文（text）は出力に含めないでください。

# 1. 2026年（令和8年）10月現在の神戸市組織一覧（局・室・区役所/支所・消防/公営企業・委員会/事務局 → 部・課・事業所）
以下の組織・神戸市政/市営サービス/市立施設/市事業のいずれにも該当しない投稿（他自治体、県・国・民間・個人間の無関係な投稿など）は、必ず `is_kobe_issue: false`、`responsible_bureau: null`、`responsible_unit: null` として除外してください。
{_ORG_CATALOG_TEXT}

# 2. 所管の特定ルール（神戸市と関係のない投稿の厳格除外）
- まず最も主担当となる局・機関名を `responsible_bureau` に1つ指定してください（上記キー名と完全一致させること）。
- 該当する部・課・事業所・支所等が特定できる場合は、その名称を `responsible_unit` に指定してください（特定できない場合は `null`）。
- 兵庫県知事・県政・県議会・兵庫県警・県道・県立高校/病院は `responsible_entity: "兵庫県"` として除外してください。
- 国政・消費税・年金・医療保険制度・防衛・外交は `responsible_entity: "国"` として除外してください。
- 私鉄（JR・阪急・阪神・山陽・神鉄等）、商業施設・店舗、民間サービス、個人間トラブル、神戸市の施策・行政・施設・事業と無関係な単なる日常雑談や感想は `responsible_entity: "民間・個人"` として除外してください。
- 宣伝・PR、他自治体、神戸市との関連や対象業務が不明な投稿は `responsible_entity: "判定不能"` として除外してください。

# 3. 感情極性（sentiment_polarity）・施策対応可否（is_policy_actionable）・施策手段（policy_lever）
- `sentiment_polarity`：神戸市関連シグナルの極性を `"positive"`（ポジティブ評価・好意的反応）/ `"neutral"`（中立的指摘・状況共有・質問）/ `"negative"`（不満・批判・改善要望）から1つ指定してください。
- `is_kobe_issue: true` かつ上記 `responsible_bureau` が確定した場合のみ `is_policy_actionable: true` とし、`policy_lever` を以下から1つ選んでください：
  - インフラ・公共事業整備
  - 制度・条例・補助設計
  - 予算配分・重点投資
  - 行政サービス・窓口/DX改善
  - 施設・交通の運用改善

# 4. 施策不満（is_policy_complaint）・施策領域（policy_domain）・カテゴリ（category）
- `is_policy_complaint`：神戸市組織の施策・行政サービス・公共事業に対する不満・批判・改善要望である場合 true（ポジティブ・中立シグナルは false）
- `policy_domain`：制度 / 予算 / 行政サービス / 公共事業（神戸市対象外は null）
- `category`：インフラ・防災 / 経済・物価 / 福祉・医療 / 政治・行政手続 / その他（神戸市対象外は null）
- `kobe_issue_reason`：どの神戸市組織のどの業務・施策に該当するか（または神戸市対象外の理由）を35字以内の簡潔な日本語1文で記載

# 出力フォーマット
解説や前置き・挨拶は一切含めず、必ず以下のJSON配列（List）形式のみで出力してください。

[
  {{
    "id": "ポストのID",
    "is_kobe_issue": true,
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
ノイズだらけのSNS投稿から「2026年10月現在の神戸市組織に適合するシグナル（ポジティブ・中立・ネガティブを含む）」として精製された投稿リストをもとに、
所管局・担当課別の傾向と施策改善・評価活用の視点をまとめた構造化レポートをJSON形式で作成してください。

出力要件：
- SNS由来の抽出シグナルであり、サイレントマジョリティを含む全市民の世論比率を示すものではない前提を踏まえること
- 事実に基づかない推測や捏造はしないこと
- 解説や前置きは入れず、JSONオブジェクトのみを返すこと

出力フォーマット：
{
  "executive_summary": "精製された神戸市関連SNSシグナル（ポジティブ・中立・ネガティブ）の全体傾向と主要所管局の要約（120〜200字程度）",
  "key_themes": [
    {
      "theme": "テーマ名",
      "responsible_bureau": "所管局・機関名",
      "responsible_unit": "担当部・課・支所名（不明時はnull）",
      "policy_domain": "制度 / 予算 / 行政サービス / 公共事業",
      "policy_lever": "インフラ・公共事業整備 / 制度・条例・補助設計 / 予算配分・重点投資 / 行政サービス・窓口/DX改善 / 施設・交通の運用改善",
      "count": 1,
      "summary": "具体的な内容と所管組織としての視点"
    }
  ],
  "action_recommendations": [
    "所管組織ごとの具体的な施策・運用改善・好事例展開ポイント"
  ]
}
"""

_STOPWORDS_JA = {
    "神戸", "神戸市", "こと", "もの", "ため", "よう", "これ", "それ", "あれ",
    "ここ", "そこ", "あそこ", "の", "に", "は", "を", "が", "で", "と", "も",
    "な", "だ", "である", "です", "ます", "する", "した", "して", "いる",
    "ある", "なる", "ない", "から", "まで", "より", "など", "や", "か",
}


def _tokenize_for_clustering(text: str) -> List[str]:
    """機械学習・クラスタリング用にテキストから意味のある語・2文字以上の形態素片を抽出する"""
    cleaned = re.sub(r"https?://\S+|@\w+|#[\w\u3000-\u30ff\u4e00-\u9faf]+", " ", str(text or ""))
    tokens = re.findall(
        r"[A-Za-z0-9_]+|[\u4e00-\u9faf]{2,}|[\u30a0-\u30ff]{2,}|[\u3040-\u309f]{2,}",
        cleaned,
    )
    return [t for t in tokens if t not in _STOPWORDS_JA and len(t) >= 2]


def is_in_policy_complaint_score_range(score: float) -> bool:
    """施策不満・課題として扱う感情スコア帯（-0.7 〜 -0.15）かを判定する"""
    rounded = round(float(score), 2)
    return POLICY_COMPLAINT_SCORE_MIN <= rounded <= POLICY_COMPLAINT_SCORE_MAX


def is_in_target_sentiment_range(
    score: float,
    min_score: float = DEFAULT_SENTIMENT_SCORE_MIN,
    max_score: float = DEFAULT_SENTIMENT_SCORE_MAX,
) -> bool:
    """精製対象とする感情スコア帯内（デフォルトはポジティブ・中立・ネガティブ全帯域）かを判定する"""
    rounded = round(float(score), 2)
    return round(float(min_score), 2) <= rounded <= round(float(max_score), 2)


def _normalize_bureau_and_unit(
    raw_bureau: Optional[str],
    raw_unit: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    """2026年10月神戸市組織マスタと照合し、有効な（局・機関名、部・課・事業所名）を返す"""
    bureau = str(raw_bureau or "").strip() or None
    unit = str(raw_unit or "").strip() or None

    if bureau and bureau not in VALID_KOBE_BUREAUS:
        for b_name, units in KOBE_ORG_STRUCTURE.items():
            if bureau in units:
                unit = bureau
                bureau = b_name
                break
            if any(bureau in u or u in bureau for u in units):
                unit = bureau
                bureau = b_name
                break
        else:
            bureau = None

    if unit and bureau:
        allowed_units = KOBE_ORG_STRUCTURE.get(bureau, [])
        if unit not in allowed_units:
            matched = next((u for u in allowed_units if unit in u or u in unit), None)
            unit = matched
    elif unit and not bureau:
        for b_name, units in KOBE_ORG_STRUCTURE.items():
            if unit in units:
                bureau = b_name
                break

    return bureau, unit


def load_posts_from_txt(txt_path: str) -> List[Dict[str, Any]]:
    """空行区切りの投稿テキストファイルから投稿リストを読み込む"""
    path = Path(txt_path)
    if not path.exists():
        raise FileNotFoundError(f"投稿テキストファイルが見つかりません: {txt_path}")

    raw_text = path.read_text(encoding="utf-8")
    blocks = [blk.strip() for blk in re.split(r"\n\s*\n+", raw_text) if blk.strip()]
    return [
        {
            "id": idx + 1,
            "post_text": blk,
            "source_file": path.name,
        }
        for idx, blk in enumerate(blocks)
    ]


def export_label_template_txt(
    posts: List[Dict[str, Any]],
    output_path: str = DEFAULT_LABEL_TXT_PATH,
) -> Path:
    """
    正解ラベル付け用の .txt テンプレートを出力する。
    1行形式: id<TAB>is_kobe_issue(0/1)<TAB>polarity(positive/neutral/negative/none)<TAB>bureau(局名orNONE)<TAB>is_complaint(0/1)<TAB>text
    """
    out = Path(output_path)
    lines = [
        "# format: id<TAB>is_kobe_issue(0/1)<TAB>polarity(positive/neutral/negative/none)<TAB>bureau(局名orNONE)<TAB>is_complaint(0/1)<TAB>text"
    ]
    for post in posts:
        pid = post.get("id", "")
        text = (
            str(post.get("post_text") or "")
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
    """
    正解ラベル .txt（例: Label.txt）を読み込む。
    各行は `id<TAB>is_kobe_issue<TAB>polarity<TAB>bureau<TAB>is_complaint[<TAB>text]` を想定。
    `text` 列が空または省略されている場合は `posts_txt_path` の投稿から `id` 順またはテキスト照合で補完する。
    """
    path = Path(label_path)
    if not path.exists():
        raise FileNotFoundError(f"正解ラベルファイルが見つかりません: {label_path}")

    fallback_by_id: Dict[str, str] = {}
    fallback_by_index: List[str] = []
    if posts_txt_path:
        for post in load_posts_from_txt(posts_txt_path):
            pid_str = str(post.get("id") or "").strip()
            txt_str = str(post.get("post_text") or "").strip()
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
        text = "\t".join(parts[5:]).strip() if len(parts) >= 6 else ""

        if not text:
            if post_id in fallback_by_id:
                text = fallback_by_id[post_id]
            elif post_id.isdigit() and 1 <= int(post_id) <= len(fallback_by_index):
                text = fallback_by_index[int(post_id) - 1]

        is_kobe_issue = 1 if is_kobe_raw in {"1", "true", "yes", "kobe"} else 0
        is_policy_complaint = 1 if complaint_raw in {"1", "true", "yes", "complaint"} else 0

        if polarity not in {"positive", "neutral", "negative", "none"}:
            polarity = "none" if is_kobe_issue == 0 else "neutral"

        bureau: Optional[str]
        if not bureau_raw or bureau_raw.upper() in {"NONE", "NULL", "-"}:
            bureau = None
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
    """正解ラベル（Label.txt）から神戸市関連シグナル・施策不満・所管局を学習・推論する機械学習モデル"""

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

        valid_rows = [r for r in records if str(r.get("post_text") or "").strip()]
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

    def predict(self, texts: List[str]) -> List[Dict[str, Any]]:
        if self.vectorizer is None:
            raise RuntimeError("機械学習モデルが学習または読み込みされていません。")

        X = self.vectorizer.transform([str(t or "") for t in texts])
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
        for idx in range(len(texts)):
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
    def __init__(self, ml_model_path: Optional[str] = DEFAULT_ML_MODEL_PATH):
        self.supabase = get_supabase_admin_client()
        self.ml_model_path = ml_model_path
        self.ml_classifier: Optional[KobeSignalMLClassifier] = None
        if ml_model_path and Path(ml_model_path).exists():
            try:
                self.ml_classifier = KobeSignalMLClassifier.load(ml_model_path)
            except Exception as e:
                print(f"⚠️ 機械学習モデルの読み込みをスキップしました: {e}", flush=True)

    def train_ml_from_label_txt(
        self,
        label_path: str = DEFAULT_LABEL_TXT_PATH,
        posts_txt_path: Optional[str] = None,
        model_path: Optional[str] = None,
        test_size: float = 0.2,
    ) -> Dict[str, Any]:
        """正解ラベル .txt（Label.txt）を読み込み、機械学習モデルを学習して保存する"""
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

    def predict_with_ml(self, texts: List[str]) -> List[Dict[str, Any]]:
        """学習済み機械学習モデルでテキスト群を一括推論する"""
        if self.ml_classifier is None:
            model_target = self.ml_model_path or DEFAULT_ML_MODEL_PATH
            self.ml_classifier = KobeSignalMLClassifier.load(model_target)
        return self.ml_classifier.predict(texts)

    def evaluate_against_label_txt(
        self,
        label_path: str = DEFAULT_LABEL_TXT_PATH,
        posts_txt_path: Optional[str] = None,
        use_ml_model: bool = True,
    ) -> Dict[str, Any]:
        """正解ラベル .txt と学習済み機械学習モデル（または既存判定）の予測結果を比較評価する"""
        records = [
            r
            for r in load_labels_from_txt(label_path=label_path, posts_txt_path=posts_txt_path)
            if str(r.get("post_text") or "").strip()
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
                    "text": str(rec.get("post_text") or "")[:80],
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
        """エンゲージメント考慮の優先度スコア計算"""
        raw_features = np.array([[float(likes), float(replies), float(impressions)]])
        weights = np.array([0.4, 0.4, 0.2])

        engagement_score = np.dot(raw_features, weights)[0]
        engagement_boost = min(30.0, float(engagement_score) * 0.5)
        complaint_bonus = 20 if is_policy_complaint else 10

        total_score = int((ai_base_priority * 0.6) + engagement_boost + complaint_bonus)
        return max(0, min(100, total_score))

    def _get_analyzed_post_ids(self) -> Set[int]:
        """すでに ai_analysis_results に登録済みの sns_post_id 一覧を全件取得する"""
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
            print(f"⚠️ 既分析ID取得エラー（全件にフォールバックします）: {e}", flush=True)
        return analyzed_ids

    def _fetch_target_posts(
        self,
        limit: Optional[int] = None,
        force_reanalyze: bool = False,
    ) -> List[Dict[str, Any]]:
        """分析対象の sns_posts を取得する（force_reanalyze=True なら既分析分も含める）"""
        analyzed_ids: Set[int] = set() if force_reanalyze else self._get_analyzed_post_ids()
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

                if force_reanalyze or post_id_int not in analyzed_ids:
                    target_posts.append(post)
                    if limit is not None and len(target_posts) >= limit:
                        return target_posts

            if len(rows) < FETCH_PAGE_SIZE:
                break
            offset += FETCH_PAGE_SIZE

        return target_posts

    def _analyze_sentiment_with_nl(self, text: str) -> Tuple[float, float]:
        """Google Cloud Natural Language API で感情スコア（score, magnitude）を取得する"""
        document = language_v1.Document(
            content=text,
            type_=language_v1.Document.Type.PLAIN_TEXT,
        )
        sentiment_response = nl_client.analyze_sentiment(request={"document": document})
        sentiment = sentiment_response.document_sentiment
        return float(sentiment.score), float(sentiment.magnitude)

    def _classify_batch_with_gemini(self, batch_posts: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """投稿バッチを Gemini API で判定し、神戸市無関係ノイズを除外して2026年10月神戸市組織の所管局・担当課等を返す"""
        input_data = [
            {
                "id": str(post.get("id")),
                "text": str(post.get("post_text") or ""),
            }
            for post in batch_posts
        ]
        input_text_json = json.dumps(input_data, ensure_ascii=False, separators=(",", ":"))

        response_gemini = genai_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=(
                "以下のSNS投稿バッチ（JSON形式）を精製フィルターとして分析し、"
                "2026年（令和8年）10月現在の神戸市組織に適合する神戸市関連シグナル"
                "（ポジティブ・中立・ネガティブを含む）のみを指定のJSON配列形式で出力してください。"
                "神戸市と関係のない投稿は必ず is_kobe_issue: false として除外してください。\n\n"
                f"# 入力テキスト\n{input_text_json}"
            ),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )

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

    def judge_kobe_issue(self, text: str) -> Dict[str, Any]:
        """
        1件の投稿テキストを精製フィルターに通し、2026年10月神戸市組織のどの局・部/課/支所に該当するかを即座に判定する。
        """
        clean_text = str(text or "").strip()
        if not clean_text:
            return {
                "is_kobe_issue": False,
                "responsible_entity": "判定不能",
                "responsible_bureau": None,
                "responsible_unit": None,
                "sentiment_polarity": "neutral",
                "is_policy_actionable": False,
                "policy_lever": None,
                "is_policy_complaint": False,
                "policy_domain": None,
                "category": None,
                "sentiment_score": 0.0,
                "reason": "テキストが空です",
            }

        score, _ = self._analyze_sentiment_with_nl(clean_text)
        gemini_map = self._classify_batch_with_gemini([{"id": "single", "post_text": clean_text}])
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
        raw_lever = str(info.get("policy_lever") or "").strip()
        lever = raw_lever if raw_lever in VALID_POLICY_LEVERS else None
        is_actionable = is_kobe and bool(info.get("is_policy_actionable", lever is not None))
        is_complaint = is_actionable and bool(info.get("is_policy_complaint", False))

        raw_polarity = str(info.get("sentiment_polarity") or "").strip().lower()
        if raw_polarity in {"positive", "neutral", "negative"}:
            polarity = raw_polarity
        elif score > 0.15:
            polarity = "positive"
        elif score < -0.15:
            polarity = "negative"
        else:
            polarity = "neutral"

        ml_info: Dict[str, Any] = {}
        if self.ml_classifier is not None:
            try:
                ml_preds = self.ml_classifier.predict([clean_text])
                if ml_preds:
                    ml_info = ml_preds[0]
            except Exception:
                ml_info = {}

        return {
            "is_kobe_issue": is_kobe,
            "responsible_entity": entity,
            "responsible_bureau": bureau if is_kobe else None,
            "responsible_unit": unit if is_kobe else None,
            "sentiment_polarity": polarity if is_kobe else "neutral",
            "is_policy_actionable": is_actionable,
            "policy_lever": lever if is_kobe else None,
            "is_policy_complaint": is_complaint,
            "policy_domain": info.get("policy_domain") if is_kobe else None,
            "category": info.get("category") if is_kobe else None,
            "sentiment_score": round(score, 2),
            "reason": str(info.get("kobe_issue_reason") or ""),
            "ml_prediction": ml_info or None,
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
    ) -> None:
        """進捗状態をコールバックへリアルタイム通知する"""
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
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        except Exception as e:
            print(f"⚠️ 進捗コールバック通知エラー: {e}", flush=True)

    def analyze_and_classify_posts(
        self,
        limit: Optional[int] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        force_reanalyze: bool = False,
        skip_nl_filter: bool = False,
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        """
        ノイズの多い sns_posts を取得し、感情スコア計測と2026年10月神戸市組織・施策適合フィルタを通過した
        「神戸市関連シグナル（ポジティブ・中立・ネガティブ）」だけを issue_catalog へ精製保存する。
        神戸市と関係のない投稿は除外する。
        """
        processed_count = 0
        nl_passed_count = 0
        saved_complaint_count = 0
        excluded_count = 0
        total_count = 0

        try:
            reset_stop_ai()

            posts = self._fetch_target_posts(limit=limit, force_reanalyze=force_reanalyze)
            if not posts:
                print("対象の sns_posts データがありません。", flush=True)
                self._emit_progress(on_progress, "completed", 0, 0, 0, 0, 0)
                return

            safe_batch_size = max(1, int(batch_size))
            total_count = len(posts)
            total_batches = (total_count + safe_batch_size - 1) // safe_batch_size
            mode_label = "全件" if limit is None else f"最大{limit}件"
            reanalyze_label = "再分析あり" if force_reanalyze else "未分析のみ"
            filter_label = (
                "全感情レンジ（ポジティブ・中立・ネガティブ）→ 神戸市2026年10月組織精製"
                if skip_nl_filter
                else f"NLスコア帯 {DEFAULT_SENTIMENT_SCORE_MIN}〜{DEFAULT_SENTIMENT_SCORE_MAX}（ポジティブ・中立・ネガティブ）"
            )

            print(
                f"🧪 [SNS精製フィルター] 入力母集団: {total_count}件（{mode_label} / {reanalyze_label} / {total_batches}バッチ）。"
                f"[{filter_label}] → Gemini API（{GEMINI_MODEL}）で神戸市2026年10月組織シグナルを精製します...",
                flush=True,
            )
            self._emit_progress(
                on_progress,
                "running",
                processed_count,
                total_count,
                nl_passed_count,
                saved_complaint_count,
                excluded_count,
            )

            stopped_early = False

            for batch_idx in range(total_batches):
                if is_ai_stop_requested():
                    print("🛑 ユーザーからの停止リクエストを検知したため、処理を中断します。", flush=True)
                    stopped_early = True
                    break

                start_idx = batch_idx * safe_batch_size
                batch_posts = posts[start_idx : start_idx + safe_batch_size]
                print(
                    f"🔄 バッチ {batch_idx + 1}/{total_batches} を精製中 "
                    f"（{start_idx + 1}〜{start_idx + len(batch_posts)} / {total_count}件）...",
                    flush=True,
                )

                candidates_for_gemini: List[Dict[str, Any]] = []
                sentiment_by_post_id: Dict[int, Tuple[float, float]] = {}

                for post in batch_posts:
                    if is_ai_stop_requested():
                        print("🛑 ユーザーからの停止リクエストを検知したため、処理を中断します。", flush=True)
                        stopped_early = True
                        break

                    post_id = int(str(post.get("id")))
                    text = str(post.get("post_text") or "")

                    cloud_sentiment_score, sentiment_magnitude = self._analyze_sentiment_with_nl(text)
                    processed_count += 1

                    if not skip_nl_filter and not is_in_target_sentiment_range(cloud_sentiment_score):
                        insert_ai_analysis(
                            {
                                "sns_post_id": post_id,
                                "is_valid_issue": False,
                                "post_type": "out_of_score_range",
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
                        )
                        continue

                    nl_passed_count += 1
                    sentiment_by_post_id[post_id] = (cloud_sentiment_score, sentiment_magnitude)
                    candidates_for_gemini.append(post)
                    self._emit_progress(
                        on_progress,
                        "running",
                        processed_count,
                        total_count,
                        nl_passed_count,
                        saved_complaint_count,
                        excluded_count,
                    )

                if stopped_early:
                    break

                if candidates_for_gemini:
                    gemini_map = self._classify_batch_with_gemini(candidates_for_gemini)
                    ml_map: Dict[str, Dict[str, Any]] = {}
                    if self.ml_classifier is not None:
                        try:
                            ml_preds = self.ml_classifier.predict(
                                [str(p.get("post_text") or "") for p in candidates_for_gemini]
                            )
                            for p_item, m_item in zip(candidates_for_gemini, ml_preds):
                                ml_map[str(p_item.get("id"))] = m_item
                        except Exception:
                            ml_map = {}

                    for post in candidates_for_gemini:
                        if is_ai_stop_requested():
                            print("🛑 ユーザーからの停止リクエストを検知したため、処理を中断します。", flush=True)
                            stopped_early = True
                            break

                        post_id = int(str(post.get("id")))
                        post_id_key = str(post_id)
                        text = str(post.get("post_text") or "")
                        cloud_sentiment_score, sentiment_magnitude = sentiment_by_post_id[post_id]

                        gemini_info = gemini_map.get(post_id_key, {})
                        ml_info = ml_map.get(post_id_key, {})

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

                        raw_lever = str(gemini_info.get("policy_lever") or "").strip()
                        policy_lever = raw_lever if raw_lever in VALID_POLICY_LEVERS else "施策検討対象"

                        is_kobe_issue = (
                            bool(gemini_info.get("is_kobe_issue", False))
                            and responsible_entity == "神戸市"
                            and responsible_bureau is not None
                        )
                        is_valid = bool(gemini_info.get("is_valid", is_kobe_issue))
                        is_policy_usable = bool(gemini_info.get("is_policy_usable", is_kobe_issue))
                        gemini_policy_complaint = bool(gemini_info.get("is_policy_complaint", False))
                        if ml_info.get("ml_is_complaint_pred") is True:
                            gemini_policy_complaint = True
                        reason = str(gemini_info.get("kobe_issue_reason") or "").strip()

                        raw_polarity = str(gemini_info.get("sentiment_polarity") or "").strip().lower()
                        if raw_polarity in {"positive", "neutral", "negative"}:
                            polarity = raw_polarity
                        elif cloud_sentiment_score > 0.15:
                            polarity = "positive"
                        elif cloud_sentiment_score < -0.15:
                            polarity = "negative"
                        else:
                            polarity = "neutral"

                        policy_domain = gemini_info.get("policy_domain")
                        raw_category = gemini_info.get("category")
                        category = (
                            str(raw_category).strip()
                            if isinstance(raw_category, str) and str(raw_category).strip()
                            else "その他"
                        )

                        if not (is_kobe_issue and is_valid and is_policy_usable and responsible_bureau):
                            exclude_type = (
                                f"non_kobe:{responsible_entity}"
                                if responsible_entity != "神戸市"
                                else "no_matching_kobe_org"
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
                            print(
                                f"⏭️ [神戸市外・ノイズ除外] ID: {post_id} | 管轄: {responsible_entity} | "
                                f"所管局: {responsible_bureau or '該当なし'} | 理由: {reason or '神戸市組織・施策対象外'}",
                                flush=True,
                            )
                            self._emit_progress(
                                on_progress,
                                "running",
                                processed_count,
                                total_count,
                                nl_passed_count,
                                saved_complaint_count,
                                excluded_count,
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
                        domain_label = str(policy_domain).strip() if policy_domain else "政策一般"
                        if gemini_policy_complaint or polarity == "negative":
                            issue_post_type = "policy_complaint"
                            tag_prefix = "施策不満・課題"
                        elif polarity == "positive":
                            issue_post_type = "kobe_positive_signal"
                            tag_prefix = "ポジティブ評価"
                        else:
                            issue_post_type = "kobe_neutral_signal"
                            tag_prefix = "中立シグナル"

                        unit_label = responsible_unit or "所管課調整"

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

                        reason_suffix = f" / 根拠:{reason}" if reason else ""
                        post_summary = (
                            f"[{tag_prefix}:{responsible_bureau} / {unit_label}] {text[:24]}... "
                            f"(カテゴリ:{category}{reason_suffix})"
                        )

                        catalog_data = {
                            "platform": post.get("platform") or "X",
                            "original_post_id": post.get("original_post_id"),
                            "post_text": text,
                            "post_type": issue_post_type,
                            "ward": post.get("ward"),
                            "matched_area": post.get("matched_area"),
                            "main_category": category,
                            "sub_category": (
                                f"所管組織: {responsible_bureau} / 担当部署: {unit_label} / "
                                f"感情極性: {polarity} / 施策領域: {domain_label} / 施策手段: {policy_lever} / "
                                f"管轄: 神戸市 / 感情スコア: {cloud_sentiment_score:.2f}"
                            ),
                            "detail_category": (
                                f"担当: {responsible_bureau}（{unit_label}） / 極性: {polarity} / 優先度: {final_priority}"
                                + (f" / {reason}" if reason else "")
                            ),
                            "ai_summary": post_summary,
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
                        print(
                            f"✅ [神戸市シグナル精製保存:{tag_prefix}] ID: {post_id} | 所管: {responsible_bureau} | "
                            f"部署: {unit_label} | 極性: {polarity} | 施策手段: {policy_lever} | カテゴリ: {category} | "
                            f"スコア: {cloud_sentiment_score:.2f} | 優先度: {final_priority} | 根拠: {reason}",
                            flush=True,
                        )
                        self._emit_progress(
                            on_progress,
                            "running",
                            processed_count,
                            total_count,
                            nl_passed_count,
                            saved_complaint_count,
                            excluded_count,
                        )

                print(
                    f"📊 精製進捗 [{processed_count}/{total_count}] "
                    f"| NL通過: {nl_passed_count}件 | 神戸市シグナル保存: {saved_complaint_count}件 | 除外: {excluded_count}件",
                    flush=True,
                )

                if stopped_early:
                    break

            final_status = "stopped" if stopped_early else "completed"
            status_text = "中断しました" if stopped_early else "完了！"
            print(
                f"\n-------------------\n"
                f"精製処理{status_text} 処理済み {processed_count}/{total_count} 件"
                f"（NL通過 {nl_passed_count} 件 / 神戸市シグナル保存 {saved_complaint_count} 件 / 除外 {excluded_count} 件）。\n"
                f"-------------------",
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
            )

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
            )

    def extract_policy_complaints(
        self,
        limit: Optional[int] = None,
        bureau: Optional[str] = None,
        unit: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Webサイト表示用：issue_catalog から「2026年10月現在の神戸市組織に適合するシグナル
        （ポジティブ・中立・ネガティブを含む）」だけを厳密に抽出し、神戸市と関係のない投稿は除外する。
        """
        excluded_markers = (
            "non_kobe",
            "non_policy_actionable",
            "no_matching_kobe_bureau",
            "no_matching_kobe_org",
            "out_of_score_range",
            "管轄: 兵庫県",
            "管轄: 国",
            "管轄: 民間",
            "管轄: 個人",
            "管轄: 判定不能",
        )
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

                sub_cat = str(row.get("sub_category") or "")
                detail_cat = str(row.get("detail_category") or "")
                summary = str(row.get("ai_summary") or "")
                combined_meta = f"{sub_cat} {detail_cat} {summary}"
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

                if any(marker in combined_meta for marker in excluded_markers):
                    continue

                matched_bureau: Optional[str] = None
                matched_unit: Optional[str] = None

                if "所管組織:" in sub_cat:
                    candidate_b = sub_cat.split("所管組織:", 1)[1].split("/", 1)[0].strip()
                    if candidate_b in VALID_KOBE_BUREAUS:
                        matched_bureau = candidate_b

                if "担当部署:" in sub_cat:
                    candidate_u = sub_cat.split("担当部署:", 1)[1].split("/", 1)[0].strip()
                    if candidate_u and candidate_u != "所管課調整":
                        matched_unit = candidate_u

                matched_bureau, matched_unit = _normalize_bureau_and_unit(matched_bureau, matched_unit)

                if matched_bureau is None:
                    for valid_b in VALID_KOBE_BUREAUS:
                        if valid_b in combined_meta:
                            matched_bureau = valid_b
                            break

                if matched_bureau is None:
                    continue

                if target_bureau and matched_bureau != target_bureau:
                    continue

                if target_unit:
                    if not matched_unit or target_unit not in matched_unit:
                        continue

                if "感情極性: positive" in sub_cat:
                    polarity = "positive"
                elif "感情極性: neutral" in sub_cat:
                    polarity = "neutral"
                elif "感情極性: negative" in sub_cat:
                    polarity = "negative"
                elif score_val > 0.15:
                    polarity = "positive"
                elif score_val < -0.15:
                    polarity = "negative"
                else:
                    polarity = "neutral"

                enriched_row = dict(row)
                enriched_row["responsible_bureau"] = matched_bureau
                enriched_row["responsible_unit"] = matched_unit
                enriched_row["sentiment_polarity"] = polarity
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
        """
        教師なし学習：精製された神戸市シグナルを局・課単位でグルーピングし、
        細かい論点や似た声のまとまりをざっくり俯瞰できるようにする。
        """
        items = self.extract_policy_complaints(limit=None, bureau=bureau, unit=unit)
        total = len(items)

        if total == 0:
            return {
                "method": "tfidf_kmeans" if SKLEARN_AVAILABLE else "token_overlap_fallback",
                "bureau": bureau,
                "unit": unit,
                "total_signals": 0,
                "cluster_count": 0,
                "clusters": [],
            }

        if n_clusters is not None and n_clusters >= 1:
            k = min(total, int(n_clusters))
        else:
            if total < 4:
                k = 1
            else:
                k = min(max_clusters, max(2, int(math.sqrt(total / 2)) + 1))
                k = min(k, total)

        docs = [
            f"{item.get('responsible_unit') or ''} {item.get('main_category') or ''} "
            f"{item.get('ai_summary') or ''} {item.get('post_text') or ''}"
            for item in items
        ]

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
                print(f"⚠️ TF-IDF/KMeans 実行エラー（簡易クラスタリングへ切替）: {e}", flush=True)
                assignments = [0] * total
                k = 1

        if k > 1 and not SKLEARN_AVAILABLE:
            global_counts = Counter()
            tokenized_docs = [_tokenize_for_clustering(d) for d in docs]
            for toks in tokenized_docs:
                global_counts.update(set(toks))
            seeds = [term for term, _ in global_counts.most_common(k)]
            if len(seeds) >= 2:
                for idx, toks in enumerate(tokenized_docs):
                    tok_set = set(toks)
                    best_c = 0
                    best_score = -1
                    for c_idx, seed in enumerate(seeds):
                        score = 1 if seed in tok_set else 0
                        if score > best_score:
                            best_score = score
                            best_c = c_idx
                    assignments[idx] = best_c
            else:
                k = 1

        grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for idx, c_id in enumerate(assignments):
            grouped[c_id].append(items[idx])

        clusters_out: List[Dict[str, Any]] = []
        for c_id, c_items in sorted(grouped.items(), key=lambda kv: len(kv[1]), reverse=True):
            term_counter: Counter = Counter()
            unit_counter: Counter = Counter()
            polarity_counter: Counter = Counter()
            scores: List[float] = []

            for it in c_items:
                term_counter.update(_tokenize_for_clustering(str(it.get("post_text") or "")))
                unit_counter[str(it.get("responsible_unit") or "所管課調整")] += 1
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
            sample_texts = [
                str(it.get("post_text") or "")[:90]
                for it in c_items[:3]
                if str(it.get("post_text") or "").strip()
            ]

            clusters_out.append(
                {
                    "cluster_id": int(c_id),
                    "label": " / ".join(keywords[:3]) if keywords else "一般的な声・指摘",
                    "count": len(c_items),
                    "average_sentiment_score": avg_score,
                    "top_keywords": keywords,
                    "top_units": dict(unit_counter.most_common(3)),
                    "sentiment_breakdown": {
                        "positive": polarity_counter.get("positive", 0),
                        "neutral": polarity_counter.get("neutral", 0),
                        "negative": polarity_counter.get("negative", 0),
                    },
                    "sample_posts": sample_texts,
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
    ) -> Dict[str, Any]:
        """精製された2026年10月神戸市組織適合シグナル（ポジティブ・中立・ネガティブ）を集計・分析してレポートを返す"""
        complaints = self.extract_policy_complaints(limit=limit, bureau=bureau, unit=unit)
        total_count = len(complaints)

        if total_count == 0:
            return {
                "filter_role": "精製フィルター（SNSノイズから神戸市2026年10月組織の関連シグナル［ポジティブ・中立・ネガティブ］を抽出）",
                "sampling_note": "SNS投稿から抽出された初期シグナルであり、サイレントマジョリティを含む全市民の世論比率を示すものではありません。",
                "total_count": 0,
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
                "by_policy_domain": {},
                "by_policy_lever": {},
                "unsupervised_overview": {
                    "method": "tfidf_kmeans" if SKLEARN_AVAILABLE else "overview_grouping",
                    "bureau": bureau,
                    "unit": unit,
                    "total_signals": 0,
                    "cluster_count": 0,
                    "clusters": [],
                },
                "top_complaints": [],
                "analysis": {
                    "executive_summary": (
                        "2026年10月現在の神戸市組織に適合する関連シグナルは見つかりませんでした。"
                    ),
                    "key_themes": [],
                    "action_recommendations": [],
                },
            }

        by_bureau: Dict[str, int] = {}
        by_unit: Dict[str, int] = {}
        by_category: Dict[str, int] = {}
        by_policy_domain: Dict[str, int] = {}
        by_policy_lever: Dict[str, int] = {}
        sentiment_breakdown = {"positive": 0, "neutral": 0, "negative": 0}
        sentiment_sum = 0.0
        priority_sum = 0
        formatted_items: List[Dict[str, Any]] = []

        for item in complaints:
            bureau_name = str(item.get("responsible_bureau") or "未分類")
            by_bureau[bureau_name] = by_bureau.get(bureau_name, 0) + 1

            unit_name = str(item.get("responsible_unit") or "所管課調整")
            by_unit[unit_name] = by_unit.get(unit_name, 0) + 1

            category = str(item.get("main_category") or "その他")
            by_category[category] = by_category.get(category, 0) + 1

            polarity = str(item.get("sentiment_polarity") or "neutral")
            if polarity in sentiment_breakdown:
                sentiment_breakdown[polarity] += 1

            sub_cat = str(item.get("sub_category") or "")
            domain = "未分類"
            if "施策領域:" in sub_cat:
                part = sub_cat.split("施策領域:", 1)[1].split("/", 1)[0].strip()
                if part:
                    domain = part
            by_policy_domain[domain] = by_policy_domain.get(domain, 0) + 1

            lever = "未分類"
            if "施策手段:" in sub_cat:
                part = sub_cat.split("施策手段:", 1)[1].split("/", 1)[0].strip()
                if part:
                    lever = part
            by_policy_lever[lever] = by_policy_lever.get(lever, 0) + 1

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

            formatted_items.append(
                {
                    "id": item.get("id"),
                    "post_type": item.get("post_type") or "kobe_neutral_signal",
                    "sentiment_polarity": polarity,
                    "responsible_bureau": bureau_name,
                    "responsible_unit": unit_name,
                    "category": category,
                    "policy_domain": domain,
                    "policy_lever": lever,
                    "ward": item.get("ward"),
                    "matched_area": item.get("matched_area"),
                    "sentiment_score": round(score_val, 2),
                    "priority_score": prio_val,
                    "likes_count": likes_val,
                    "summary": item.get("ai_summary") or "",
                    "post_text": item.get("post_text") or "",
                }
            )

        unsupervised_overview = self.cluster_bureau_signals(bureau=bureau, unit=unit)

        analysis_payload: Dict[str, Any] = {
            "executive_summary": "",
            "key_themes": [],
            "action_recommendations": [],
        }

        if use_llm_summary:
            sample_for_llm = [
                {
                    "id": x["id"],
                    "post_type": x["post_type"],
                    "sentiment_polarity": x["sentiment_polarity"],
                    "responsible_bureau": x["responsible_bureau"],
                    "responsible_unit": x["responsible_unit"],
                    "category": x["category"],
                    "policy_domain": x["policy_domain"],
                    "policy_lever": x["policy_lever"],
                    "sentiment_score": x["sentiment_score"],
                    "priority_score": x["priority_score"],
                    "text": str(x["post_text"])[:300],
                }
                for x in formatted_items[:40]
            ]
            try:
                summary_res = genai_client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=(
                        "以下の精製済み神戸市関連SNSシグナルデータ（JSON）を分析し、"
                        "指定のJSON形式でレポートを作成してください。\n\n"
                        + json.dumps(sample_for_llm, ensure_ascii=False)
                    ),
                    config=types.GenerateContentConfig(
                        system_instruction=POLICY_SUMMARY_PROMPT,
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                parsed = json.loads(summary_res.text or "{}")
                if isinstance(parsed, dict):
                    analysis_payload = {
                        "executive_summary": str(parsed.get("executive_summary") or ""),
                        "key_themes": (
                            parsed.get("key_themes")
                            if isinstance(parsed.get("key_themes"), list)
                            else []
                        ),
                        "action_recommendations": (
                            parsed.get("action_recommendations")
                            if isinstance(parsed.get("action_recommendations"), list)
                            else []
                        ),
                    }
            except Exception as e:
                print(f"⚠️ 施策サマリー生成エラー: {e}", flush=True)

        return {
            "filter_role": "精製フィルター（SNSノイズから神戸市2026年10月組織の関連シグナル［ポジティブ・中立・ネガティブ］を抽出）",
            "sampling_note": "SNS投稿から抽出された初期シグナルであり、サイレントマジョリティを含む全市民の世論比率を示すものではありません。",
            "total_count": total_count,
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
            "by_policy_domain": by_policy_domain,
            "by_policy_lever": by_policy_lever,
            "unsupervised_overview": unsupervised_overview,
            "top_complaints": formatted_items[:10],
            "analysis": analysis_payload,
        }


if __name__ == "__main__":
    print("🧪 統合AI分析エンジン（SNS精製フィルター・2026年10月神戸市組織・全感情モード）を起動します...\n", flush=True)
    engine = IntegratedAnalysisEngine()
    engine.analyze_and_classify_posts(limit=None, force_reanalyze=True)