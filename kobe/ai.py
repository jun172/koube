import json
import os
from datetime import datetime, timezone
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

load_dotenv()

# 各種クライアントの初期化
nl_client = language_v1.LanguageServiceClient()
genai_client = genai.Client()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

POLICY_COMPLAINT_SCORE_MIN = -0.7
POLICY_COMPLAINT_SCORE_MAX = -0.15
DEFAULT_BATCH_SIZE = 50
FETCH_PAGE_SIZE = 1000

VALID_RESPONSIBLE_ENTITIES = {"神戸市", "兵庫県", "国", "民間・個人", "判定不能"}
VALID_POLICY_LEVERS = {
    "インフラ・公共事業整備",
    "制度・条例・補助設計",
    "予算配分・重点投資",
    "行政サービス・窓口/DX改善",
    "施設・交通の運用改善",
}

SYSTEM_PROMPT = """あなたは神戸市の政策企画・広聴分析担当です。
入力されたSNS投稿データ（XやThreadsの投稿・返信）を分析し、以下の4点を厳密に判定してください。
1. 「これが神戸市の問題か」（is_kobe_issue）
2. 「どの主体が対応すべき問題か」（responsible_entity：神戸市 / 兵庫県 / 国 / 民間・個人 / 判定不能）
3. 「神戸市が『施策（制度・予算・条例・インフラ整備・行政サービス/施設の運用改善）』として対応・解決できるか」（is_policy_actionable）
4. 「神戸市の施策（制度・予算・行政サービス・公共事業）に対する具体的な不満・批判・改善要求か」（is_policy_complaint）

出力トークン節約のため、入力テキスト本文（text）は出力に含めないでください。

# 1. 「神戸市の問題か（is_kobe_issue）」の判定基準
以下のすべてを満たす場合のみ `is_kobe_issue: true` かつ `responsible_entity: "神戸市"` としてください。
- 対象が神戸市の行政権限・公共事業・インフラ・制度・地域サービスである
  （例：市道・歩道・通学路・坂道・街灯・公園・港湾・市バス・地下鉄・ごみ分別/回収・市立学校/保育園・子育て支援・福祉窓口・市税の使い道・三宮など市内再開発・市内防災）
- 神戸市の地域課題・生活上の困りごと・要望が含まれている

以下に該当する場合は、必ず `is_kobe_issue: false` としてください。
- **兵庫県管轄（`responsible_entity: "兵庫県"`）**：兵庫県知事・県政・県議会・県警・県道・県立病院/高校などの話題
- **国管轄（`responsible_entity: "国"`）**：国政・内閣・国会議員・消費税・年金・医療保険制度・防衛・外交など国の制度そのもの
- **民間・個人（`responsible_entity: "民間・個人"`）**：民間企業や店舗・商業施設のサービス/価格、電車（JR・阪急・阪神・山陽など私鉄）のダイヤや車両の好み、個人間のトラブル、単なる観光・グルメ感想、「暑い・疲れた」など行政が解決できない個人の感情
- **判定不能（`responsible_entity: "判定不能"`）**：営業宣伝・PR・懸賞、他自治体（明石市・西宮市・芦屋市など）のニュース、政治家の日常挨拶や活動報告のみで具体的課題がない投稿

# 2. 「神戸市が施策で対応できるか（is_policy_actionable）」の判定基準
`is_kobe_issue: true` のうえで、神戸市が「予算配分・制度/補助/条例の設計・インフラ/公共施設の整備・行政手続/DXの改善・市バス/公共施設の運用改善」などの政策・施策手段によって実際に改善・解決へ進められる場合のみ `is_policy_actionable: true` としてください。
その場合、最も適する施策手段を `policy_lever` から1つ選んでください：
- インフラ・公共事業整備
- 制度・条例・補助設計
- 予算配分・重点投資
- 行政サービス・窓口/DX改善
- 施設・交通の運用改善

施策で対応できない／該当しない場合は `is_policy_actionable: false`、`policy_lever: null` としてください。

# 3. 施策不満（is_policy_complaint）の厳密基準
`is_kobe_issue: true` かつ `is_policy_actionable: true` であり、さらに神戸市の「制度・予算・行政サービス・公共事業」のあり方・運用・効果に対する具体的な不満・批判・改善要望が含まれている場合のみ `is_policy_complaint: true` としてください。

# 4. 施策領域（policy_domain）※ is_policy_actionable が true の場合のみ指定
- 制度
- 予算
- 行政サービス
- 公共事業

# 5. 分類カテゴリ（category）※ is_policy_actionable が true の場合のみ指定
- インフラ・防災
- 経済・物価
- 福祉・医療
- 政治・行政手続
- その他

# 6. 判定理由（kobe_issue_reason）
神戸市が施策で対応できる問題かどうか（およびその理由）を35字以内の簡潔な日本語1文で記載してください。

# 出力フォーマット
解説や前置き・挨拶は一切含めず、必ず以下のJSON配列（List）形式のみで出力してください。

[
  {
    "id": "ポストのID",
    "is_kobe_issue": true,
    "responsible_entity": "神戸市",
    "is_policy_actionable": true,
    "policy_lever": "施設・交通の運用改善",
    "is_valid": true,
    "is_policy_usable": true,
    "is_policy_complaint": true,
    "policy_domain": "行政サービス / 制度 / 予算 / 公共事業（該当なしはnull）",
    "category": "選択したカテゴリ名（falseの場合はnull）",
    "kobe_issue_reason": "市バス運行や乗り場案内など市の交通施策で改善できる課題のため"
  }
]
"""

POLICY_SUMMARY_PROMPT = """あなたは神戸市の政策分析官です。
提供された「神戸市が施策で対応できる問題（施策に対する不満・改善要望投稿）」のリストをもとに、
行政が施策立案・改善検討に使える簡潔で構造化された分析レポートをJSON形式で作成してください。

出力要件：
- 事実に基づかない推測や捏造はしないこと
- 解説や前置きは入れず、JSONオブジェクトのみを返すこと

出力フォーマット：
{
  "executive_summary": "全体傾向と施策対応の方向性の要約（120〜200字程度）",
  "key_themes": [
    {
      "theme": "不満・課題テーマ名",
      "policy_domain": "制度 / 予算 / 行政サービス / 公共事業",
      "policy_lever": "インフラ・公共事業整備 / 制度・条例・補助設計 / 予算配分・重点投資 / 行政サービス・窓口/DX改善 / 施設・交通の運用改善",
      "count": 1,
      "summary": "具体的な内容と神戸市としての施策改善の視点"
    }
  ],
  "action_recommendations": [
    "神戸市として検討すべき具体的な施策・運用改善ポイント"
  ]
}
"""


def is_in_policy_complaint_score_range(score: float) -> bool:
    """施策不満・課題として扱う感情スコア帯（-0.7 〜 -0.15）かを判定する"""
    rounded = round(float(score), 2)
    return POLICY_COMPLAINT_SCORE_MIN <= rounded <= POLICY_COMPLAINT_SCORE_MAX


class IntegratedAnalysisEngine:
    def __init__(self):
        self.supabase = get_supabase_admin_client()

    def _calculate_priority_with_ml(
        self,
        ai_base_priority: int,
        likes: int,
        replies: int,
        impressions: int,
        is_policy_complaint: bool,
    ) -> int:
        """機械学習（NumPy）によるエンゲージメント考慮の優先度スコア計算"""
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
        """投稿バッチを Gemini API で判定し、「神戸市の問題か」「施策で対応できるか」「施策不満か」を返す"""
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
                "以下の入力テキスト（JSON形式）を分析し、神戸市の問題かおよび神戸市が施策で対応できるかを"
                "含めて指定のJSON配列形式で出力してください。\n\n"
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
        1件の投稿テキストが「神戸市の問題か」「神戸市が施策で対応できるか」を即座に判定して返す。
        """
        clean_text = str(text or "").strip()
        if not clean_text:
            return {
                "is_kobe_issue": False,
                "responsible_entity": "判定不能",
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

        is_kobe = bool(info.get("is_kobe_issue", False)) and entity == "神戸市"
        raw_lever = str(info.get("policy_lever") or "").strip()
        lever = raw_lever if raw_lever in VALID_POLICY_LEVERS else None
        is_actionable = is_kobe and bool(info.get("is_policy_actionable", lever is not None))
        is_complaint = is_actionable and bool(info.get("is_policy_complaint", False))

        return {
            "is_kobe_issue": is_kobe,
            "responsible_entity": entity,
            "is_policy_actionable": is_actionable,
            "policy_lever": lever if is_actionable else None,
            "is_policy_complaint": is_complaint,
            "policy_domain": info.get("policy_domain") if is_actionable else None,
            "category": info.get("category") if is_actionable else None,
            "sentiment_score": round(score, 2),
            "reason": str(info.get("kobe_issue_reason") or ""),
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
        Supabaseから対象の sns_posts を取得し、Cloud Natural Language API で感情スコアを計測後、
        Gemini API で「神戸市の問題か」「神戸市が施策で対応できるか」「施策不満か」を
        判定して issue_catalog に保存する。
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
                "NLフィルタなし（全件Gemini判定）"
                if skip_nl_filter
                else f"NLスコア帯 {POLICY_COMPLAINT_SCORE_MIN}〜{POLICY_COMPLAINT_SCORE_MAX}"
            )

            print(
                f"📦 対象投稿件数: {total_count}件（{mode_label} / {reanalyze_label} / {total_batches}バッチ）。"
                f"[{filter_label}] → Gemini API（{GEMINI_MODEL}）で「神戸市が施策で対応できるか」を判定します...",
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
                    f"🔄 バッチ {batch_idx + 1}/{total_batches} を処理中 "
                    f"（{start_idx + 1}〜{start_idx + len(batch_posts)} / {total_count}件）...",
                    flush=True,
                )

                # 1. Cloud Natural Language API で感情分析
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

                    if not skip_nl_filter and not is_in_policy_complaint_score_range(cloud_sentiment_score):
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
                    # 2. Gemini API で「神戸市の問題か」「施策で対応できるか」「施策不満か」を判定
                    gemini_map = self._classify_batch_with_gemini(candidates_for_gemini)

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
                        responsible_entity = str(gemini_info.get("responsible_entity") or "判定不能").strip()
                        if responsible_entity not in VALID_RESPONSIBLE_ENTITIES:
                            responsible_entity = "判定不能"

                        raw_lever = str(gemini_info.get("policy_lever") or "").strip()
                        policy_lever = raw_lever if raw_lever in VALID_POLICY_LEVERS else "施策検討対象"

                        is_kobe_issue = (
                            bool(gemini_info.get("is_kobe_issue", False))
                            and responsible_entity == "神戸市"
                        )
                        is_policy_actionable = (
                            is_kobe_issue
                            and bool(gemini_info.get("is_policy_actionable", True))
                        )
                        is_valid = bool(gemini_info.get("is_valid", is_policy_actionable))
                        is_policy_usable = bool(gemini_info.get("is_policy_usable", is_policy_actionable))
                        gemini_policy_complaint = bool(gemini_info.get("is_policy_complaint", False))
                        reason = str(gemini_info.get("kobe_issue_reason") or "").strip()

                        policy_domain = gemini_info.get("policy_domain")
                        raw_category = gemini_info.get("category")
                        category = (
                            str(raw_category).strip()
                            if isinstance(raw_category, str) and str(raw_category).strip()
                            else "その他"
                        )

                        # 神戸市の施策で対応できる問題ではない場合は管轄・理由をログに出して除外
                        if not (is_policy_actionable and is_valid and is_policy_usable):
                            exclude_type = (
                                f"non_kobe:{responsible_entity}"
                                if not is_kobe_issue
                                else "non_policy_actionable"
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
                                f"⏭️ [施策対象外] ID: {post_id} | 管轄: {responsible_entity} | "
                                f"施策対応可: {is_policy_actionable} | 理由: {reason or '施策対象外'}",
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

                        negativity = max(0.0, -cloud_sentiment_score)
                        magnitude_factor = min(10.0, sentiment_magnitude)

                        base_priority = int((negativity * 70) + (magnitude_factor * 3)) + 20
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
                        issue_post_type = (
                            "policy_complaint" if gemini_policy_complaint else "kobe_policy_issue"
                        )
                        tag_prefix = "施策不満" if gemini_policy_complaint else "神戸市施策課題"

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
                            f"[{tag_prefix}:{domain_label} / {policy_lever}] {text[:24]}... "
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
                                f"施策領域: {domain_label} / 施策手段: {policy_lever} / "
                                f"管轄: 神戸市 / 感情スコア: {cloud_sentiment_score:.2f}"
                            ),
                            "detail_category": (
                                f"優先度: {final_priority} / {reason}"
                                if reason
                                else f"優先度: {final_priority}"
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
                            f"✅ [神戸市施策可保存:{tag_prefix}] ID: {post_id} | 領域: {domain_label} | "
                            f"施策手段: {policy_lever} | カテゴリ: {category} | "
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
                    f"📊 進捗 [{processed_count}/{total_count}] "
                    f"| NL通過: {nl_passed_count}件 | 神戸市施策可保存: {saved_complaint_count}件 | 除外: {excluded_count}件",
                    flush=True,
                )

                if stopped_early:
                    break

            final_status = "stopped" if stopped_early else "completed"
            status_text = "中断しました" if stopped_early else "完了！"
            print(
                f"\n-------------------\n"
                f"処理{status_text} 処理済み {processed_count}/{total_count} 件"
                f"（NL通過 {nl_passed_count} 件 / 神戸市施策可保存 {saved_complaint_count} 件 / 除外 {excluded_count} 件）。\n"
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

    def extract_policy_complaints(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Webサイト表示用：issue_catalog から「神戸市が解決できる問題（神戸市管轄・施策対応可能）」だけを抽出する。
        国・兵庫県・民間・個人の問題や過去の非対象レコード、除外マーカー付きレコードは厳密に除外する。
        """
        excluded_markers = (
            "non_kobe",
            "non_policy_actionable",
            "out_of_score_range",
            "管轄: 兵庫県",
            "管轄: 国",
            "管轄: 民間",
            "管轄: 個人",
            "管轄: 判定不能",
        )
        complaints: List[Dict[str, Any]] = []
        offset = 0

        while True:
            page_end = offset + FETCH_PAGE_SIZE - 1
            res = (
                self.supabase.table("issue_catalog")
                .select("*")
                .in_("post_type", ["policy_complaint", "kobe_policy_issue"])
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

                post_type = str(row.get("post_type") or "").strip()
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

                has_valid_lever = any(lever in combined_meta for lever in VALID_POLICY_LEVERS)
                has_kobe_tag = (
                    "管轄: 神戸市" in sub_cat
                    or "施策手段:" in sub_cat
                    or "[施策不満" in summary
                    or "[神戸市施策課題" in summary
                    or has_valid_lever
                )

                is_kobe_solvable = (
                    post_type in {"policy_complaint", "kobe_policy_issue"}
                    and has_kobe_tag
                )
                if not is_kobe_solvable:
                    continue

                if post_type == "policy_complaint" and not is_in_policy_complaint_score_range(score_val):
                    continue

                complaints.append(row)
                if limit is not None and len(complaints) >= limit:
                    return complaints

            if len(rows) < FETCH_PAGE_SIZE:
                break
            offset += FETCH_PAGE_SIZE

        return complaints

    def analyze_policy_complaints(
        self,
        limit: Optional[int] = None,
        use_llm_summary: bool = True,
    ) -> Dict[str, Any]:
        """抽出した神戸市が施策で対応できる問題・施策不満投稿を集計・分析してレポートを返す"""
        complaints = self.extract_policy_complaints(limit=limit)
        total_count = len(complaints)

        if total_count == 0:
            return {
                "total_count": 0,
                "score_range": {
                    "min": POLICY_COMPLAINT_SCORE_MIN,
                    "max": POLICY_COMPLAINT_SCORE_MAX,
                },
                "average_sentiment_score": None,
                "average_priority_score": None,
                "by_category": {},
                "by_policy_domain": {},
                "by_policy_lever": {},
                "top_complaints": [],
                "analysis": {
                    "executive_summary": (
                        "該当する神戸市施策対応可能な問題・施策不満投稿は見つかりませんでした。"
                    ),
                    "key_themes": [],
                    "action_recommendations": [],
                },
            }

        by_category: Dict[str, int] = {}
        by_policy_domain: Dict[str, int] = {}
        by_policy_lever: Dict[str, int] = {}
        sentiment_sum = 0.0
        priority_sum = 0
        formatted_items: List[Dict[str, Any]] = []

        for item in complaints:
            category = str(item.get("main_category") or "その他")
            by_category[category] = by_category.get(category, 0) + 1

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
                    "post_type": item.get("post_type") or "policy_complaint",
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
                        "以下の神戸市が施策で対応できる問題・施策不満投稿データ（JSON）を分析し、"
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
                print(f"⚠️ 施策不満サマリー生成エラー: {e}", flush=True)

        return {
            "total_count": total_count,
            "score_range": {
                "min": POLICY_COMPLAINT_SCORE_MIN,
                "max": POLICY_COMPLAINT_SCORE_MAX,
            },
            "average_sentiment_score": round(sentiment_sum / total_count, 2),
            "average_priority_score": round(priority_sum / total_count, 1),
            "by_category": by_category,
            "by_policy_domain": by_policy_domain,
            "by_policy_lever": by_policy_lever,
            "top_complaints": formatted_items[:10],
            "analysis": analysis_payload,
        }


if __name__ == "__main__":
    print("🤖 統合AI分析エンジン（神戸市施策対応可否判定・再分析モード）を起動します...\n", flush=True)
    engine = IntegratedAnalysisEngine()
    engine.analyze_and_classify_posts(limit=None, force_reanalyze=True)