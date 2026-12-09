import os
import json
from datetime import datetime, timezone
from typing import Dict, Any, Set
from dotenv import load_dotenv
from google.cloud import language_v1
from google import genai
from google.genai import types
import numpy as np

from database import (
    get_supabase_admin_client,
    insert_ai_analysis,
    upsert_issue_catalog,
    link_issue_and_post,
)
from stop_flag import *

load_dotenv()

# 各種クライアントの初期化
nl_client = language_v1.LanguageServiceClient()
genai_client = genai.Client()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

SYSTEM_PROMPT = """あなたは神戸市の政策企画・広聴分析担当です。
入力された投稿データを分析し、「神戸市の政策立案・予算配分・インフラ維持管理・交通規制・行政サービス改善の判断材料として活用できる投稿か」を厳密に判定してください。
出力トークン節約のため、入力テキスト本文（text）は出力に含めないでください。

# 1. 判定基準
以下のすべてを満たす場合のみ is_valid: true, is_policy_usable: true としてください。
- 対象が神戸市の行政権限・公共事業・インフラ・制度・地域サービスである（道路・市バス・地下鉄・港湾・公園・ごみ制度・子育て・福祉・財政・再開発など）
- 「インフラの劣化・危険箇所」「通学路や交差点の交通危険」「再開発の動線・財源への懸念」「地域間の整備格差」「人口減少対策」「制度運用の改善余地」など、政策検討・現場点検・広報改善の材料になる具体的な課題や意見がある

以下のいずれかに該当する場合は必ず is_valid: false, is_policy_usable: false としてください。
- 神戸市がお金をかけても解決ができないこと（個人の感情・価値観・過去の思い出・他者の言動そのものなど、行政施策や予算投入で解決・改善できないもの）
- 兵庫県知事・県政・神戸マラソン抗議騒動など、県政や政局の話題
- 国政・政党・政治家への批判・誹謗中傷、議員・候補者の日常活動報告（「#神戸大学」等が含まれるだけの無関係投稿も含む）
- 介護タクシー・店舗・イベント・求人・不動産などの営業宣伝・PR・懸賞
- 西宮市・明石市など他自治体の事件・ニュース（配信元が神戸新聞であるだけのものも含む）
- 鉄道車両の編成やダイヤの好みなど鉄道ファンの雑談、単なる観光・グルメ・コンサート感想、個人間のトラブルや単なる愚痴

# 2. 分類カテゴリ（category）※ true の場合のみ指定
- インフラ・防災
- 経済・物価
- 福祉・医療
- 政治・行政手続
- その他

# 出力フォーマット
解説や前置き・挨拶は一切含めず、必ず以下のJSON配列（List）形式のみで出力してください。

[
  {
    "id": "ポストのID",
    "is_valid": true,
    "is_policy_usable": true,
    "category": "選択したカテゴリ名（falseの場合はnull）"
  }
]
"""


class IntegratedAnalysisEngine:
    def __init__(self):
        self.supabase = get_supabase_admin_client()

    def _calculate_priority_with_ml(
        self,
        ai_base_priority: int,
        likes: int,
        replies: int,
        impressions: int,
        is_complaint: bool,
    ) -> int:
        """機械学習（NumPy）によるエンゲージメント考慮の優先度スコア計算"""
        raw_features = np.array([[float(likes), float(replies), float(impressions)]])
        weights = np.array([0.4, 0.4, 0.2])

        engagement_score = np.dot(raw_features, weights)[0]
        engagement_boost = min(30.0, float(engagement_score) * 0.5)
        complaint_bonus = 15 if is_complaint else 0

        total_score = int((ai_base_priority * 0.6) + engagement_boost + complaint_bonus)
        return max(0, min(100, total_score))

    def _get_analyzed_post_ids(self) -> Set[int]:
        """すでに ai_analysis_results に登録済みの sns_post_id 一覧を取得する"""
        analyzed_ids: Set[int] = set()
        try:
            res = self.supabase.table("ai_analysis_results").select("sns_post_id").execute()
            if res.data and isinstance(res.data, list):
                for row in res.data:
                    if isinstance(row, dict) and row.get("sns_post_id") is not None:
                        try:
                            analyzed_ids.add(int(str(row["sns_post_id"])))
                        except (ValueError, TypeError):
                            pass
        except Exception as e:
            print(f"⚠️ 既分析ID取得エラー（全件対象にフォールバックします）: {e}")
        return analyzed_ids

    def analyze_and_classify_posts(self, limit: int = 50):
        """Supabaseから未分析投稿を取得し、Gemini API + Google Cloud NL API + MLスコアリングを実行する"""
        try:
            reset_stop_ai()

            analyzed_ids = self._get_analyzed_post_ids()

            # 余裕を持って最新投稿を取得し、未分析のものだけを抽出
            fetch_limit = max(limit * 3, 100)
            response = (
                self.supabase.table("sns_posts")
                .select("*")
                .order("collected_at", desc=True)
                .limit(fetch_limit)
                .execute()
            )
            all_posts = response.data or []

            posts = []
            for post in all_posts:
                if not isinstance(post, dict):
                    continue
                raw_id = post.get("id")
                try:
                    post_id_int = int(str(raw_id))
                except (ValueError, TypeError):
                    continue
                if post_id_int not in analyzed_ids:
                    posts.append(post)
                if len(posts) >= limit:
                    break

            if not posts:
                print("未分析の sns_posts データがありません。")
                return

            print(f"📦 未分析の投稿件数: {len(posts)}件。Gemini API（{GEMINI_MODEL}）による一括分類・スパム判定を実行中...")

            input_data = [
                {
                    "id": str(post.get("id")),
                    "text": str(post.get("post_text") or ""),
                }
                for post in posts
            ]
            input_text_json = json.dumps(input_data, ensure_ascii=False, separators=(",", ":"))

            response_gemini = genai_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=f"以下の入力テキスト（JSON形式）を分析し、指定のJSON配列形式で出力してください。\n\n# 入力テキスト\n{input_text_json}",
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
                print("⚠️ JSONパースに失敗したため空リストとして扱います。")
                gemini_results = []

            if not isinstance(gemini_results, list):
                gemini_results = []

            # キーを str に統一して型不一致によるスパム判定漏れを防ぐ
            gemini_map: Dict[str, Dict[str, Any]] = {}
            for item in gemini_results:
                if isinstance(item, dict) and item.get("id") is not None:
                    gemini_map[str(item.get("id")).strip()] = item

            processed_count = 0
            skipped_spam_count = 0

            for post in posts:
                if is_ai_stop_requested():
                    print("🛑 ユーザーからの停止リクエストを検知したため、処理を中断します。")
                    break

                post_id = int(str(post.get("id")))
                post_id_key = str(post_id)
                text = str(post.get("post_text") or "")

                gemini_info = gemini_map.get(post_id_key, {})
                is_valid = bool(gemini_info.get("is_valid", True))
                category = gemini_info.get("category") or "その他"

                # スパムやノイズと判定された場合も分析済みとして記録して再取得を防ぐ
                if not is_valid:
                    insert_ai_analysis(
                        {
                            "sns_post_id": post_id,
                            "is_valid_issue": False,
                            "post_type": "spam",
                            "sentiment_score": 0.0,
                            "priority_score": 0,
                            "analyzed_at": datetime.now(timezone.utc).isoformat(),
                        }
                    )
                    skipped_spam_count += 1
                    continue

                raw_likes = post.get("likes_count") if post.get("likes_count") is not None else post.get("likes", 0)
                likes = int(float(raw_likes)) if raw_likes is not None else 0

                raw_replies = post.get("replies_count", 0)
                replies = int(float(raw_replies)) if raw_replies is not None else 0

                # --- Google Cloud Natural Language API による感情分析 ---
                document = language_v1.Document(
                    content=text,
                    type_=language_v1.Document.Type.PLAIN_TEXT,
                )
                sentiment_response = nl_client.analyze_sentiment(request={"document": document})
                sentiment = sentiment_response.document_sentiment
                cloud_sentiment_score = float(sentiment.score)
                sentiment_magnitude = float(sentiment.magnitude)

                # 建設的不満ゾーン (-0.3 ~ -0.6) の判定
                is_complaint = -0.6 <= cloud_sentiment_score <= -0.3
                post_type = "complaint" if is_complaint else "general"

                negativity = max(0.0, -cloud_sentiment_score)
                magnitude_factor = min(10.0, sentiment_magnitude)

                base_priority = int((negativity * 70) + (magnitude_factor * 3))
                if is_complaint:
                    base_priority += 15
                base_priority = max(10, min(100, base_priority))

                final_priority = self._calculate_priority_with_ml(
                    ai_base_priority=base_priority,
                    likes=likes,
                    replies=replies,
                    impressions=0,
                    is_complaint=is_complaint,
                )

                now_iso = datetime.now(timezone.utc).isoformat()

                # --- Supabase への結果保存 ---
                analysis_data = {
                    "sns_post_id": post_id,
                    "is_valid_issue": True,
                    "post_type": post_type,
                    "sentiment_score": cloud_sentiment_score,
                    "priority_score": final_priority,
                    "analyzed_at": now_iso,
                }
                insert_ai_analysis(analysis_data)

                prefix_label = "[行政課題・不満]" if is_complaint else "[一般話題]"
                post_summary = f"{prefix_label} {text[:20]}... (カテゴリ:{category})"

                catalog_data = {
                    "platform": post.get("platform") or "X",
                    "original_post_id": post.get("original_post_id"),
                    "post_text": text,
                    "post_type": post_type,
                    "ward": post.get("ward"),
                    "matched_area": post.get("matched_area"),
                    "main_category": category,
                    "sub_category": f"感情スコア: {cloud_sentiment_score:.2f}",
                    "detail_category": f"優先度: {final_priority}",
                    "ai_summary": post_summary,
                    "sentiment_score": cloud_sentiment_score,
                    "total_priority_score": final_priority,
                    "likes_count": likes,
                }

                catalog_res = upsert_issue_catalog(catalog_data)
                if catalog_res and hasattr(catalog_res, "data") and isinstance(catalog_res.data, list) and len(catalog_res.data) > 0:
                    first_row = catalog_res.data[0]
                    if isinstance(first_row, dict) and first_row.get("id") is not None:
                        link_issue_and_post(issue_id=int(str(first_row["id"])), sns_post_id=post_id)

                processed_count += 1
                print(f"✅ ID: {post_id} | カテゴリ: {category} | 種別: {post_type} | 優先度: {final_priority}")

            print(
                f"\n-------------------\n"
                f"処理完了！有効な投稿 {processed_count} 件を保存 / スパム除外 {skipped_spam_count} 件。\n"
                f"-------------------"
            )

        except Exception as e:
            print(f"統合処理中にエラーが発生しました: {e}")


if __name__ == "__main__":
    print("🤖 統合AI分析エンジンを起動します...\n")
    engine = IntegratedAnalysisEngine()
    engine.analyze_and_classify_posts(limit=50)