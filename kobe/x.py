import os
import time
from pathlib import Path
import requests
from datetime import datetime, timezone
from typing import List, Tuple, Optional
from dotenv import load_dotenv
import pandas as pd

from database import insert_sns_post
from stop_flag import is_x_stop_requested, reset_stop_x

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
X_API_BEARER_TOKEN = (os.environ.get("X_API_BEARER_TOKEN") or "").strip()
SEARCH_ENDPOINT = "https://api.x.com/2/tweets/search/all"
TWEET_FIELDS = "created_at,public_metrics,author_id,note_tweet"
MAX_COLLECT_LIMIT = 100


class KobeMultiCSVAnalyzer:
    def __init__(
        self,
        kobe_csv: str = "kobe.csv",
        stations_csv: str = "kobe_stations.csv",
        sentiment_csv: str = "kobe_sentiment_keywords.csv",
        master_csv: str = "kobe_keywords_master.csv",
        life_csv: str = "kobe_life_keywords.csv",
        youth_csv: str = "kobe_youth_sentiment_keywords.csv",
    ):
        if not X_API_BEARER_TOKEN:
            print("⚠️ 警告: X_API_BEARER_TOKEN が設定されていません。.env や環境変数を確認してください。")

        self.headers = {
            "Authorization": f"Bearer {X_API_BEARER_TOKEN}"
        }

        # --- 各種CSVからデータを完全ロード（カレントディレクトリ非依存） ---
        self.cities = self._load_csv_column(self._resolve_csv_path(kobe_csv), "city")
        self.towns = self._load_csv_column(self._resolve_csv_path(kobe_csv), "town")
        self.stations = self._load_stations_csv(self._resolve_csv_path(stations_csv))

        _, self.negative_keywords = self._load_sentiments(self._resolve_csv_path(sentiment_csv))

        self.master_keywords = self._load_general_csv(self._resolve_csv_path(master_csv))
        self.life_keywords = self._load_general_csv(self._resolve_csv_path(life_csv))
        self.youth_keywords = self._load_general_csv(self._resolve_csv_path(youth_csv))

        print("📌 CSVロード完了:")
        print(f"  - 行政区: {len(self.cities)}件 / 町名: {len(self.towns)}件 / 駅名: {len(self.stations)}件")
        print(f"  - ネガティブ: {len(self.negative_keywords)}件 / マスター: {len(self.master_keywords)}件")
        print(f"  - ライフ関連: {len(self.life_keywords)}件 / 若者向け: {len(self.youth_keywords)}件")

    def _clamp_target_total(self, target_total: int) -> int:
        try:
            val = int(target_total)
        except (ValueError, TypeError):
            val = MAX_COLLECT_LIMIT
        return max(1, min(val, MAX_COLLECT_LIMIT))

    def _resolve_csv_path(self, filename: str) -> Path:
        p = Path(filename)
        if p.is_absolute():
            return p
        return BASE_DIR / p

    def _load_csv_column(self, path: Path, col_name: str) -> List[str]:
        items: List[str] = []
        try:
            df = pd.read_csv(path)
            if col_name in df.columns:
                for _, row in df.iterrows():
                    val = str(row.get(col_name, "")).strip()
                    if val and val.lower() != "nan" and "以下に掲載がない場合" not in val:
                        if val not in ["神戸", "神戸市"] and val not in items:
                            items.append(val)
        except Exception:
            pass
        return items

    def _load_stations_csv(self, path: Path) -> List[str]:
        """ヘッダーのない駅名CSVを安全に読み込む"""
        items: List[str] = []
        try:
            df = pd.read_csv(path, header=None)
            target_col = df.columns[0]
            for _, row in df.iterrows():
                val = str(row.get(target_col, "")).strip()
                if val and val.lower() != "nan" and val != "station_name" and val not in items:
                    items.append(val)
        except Exception:
            pass
        return items

    def _load_sentiments(self, path: Path) -> Tuple[List[str], List[str]]:
        pos: List[str] = []
        neg: List[str] = []
        try:
            df = pd.read_csv(path)
            if "negative_keyword" in df.columns:
                neg = [
                    str(x).strip()
                    for x in df["negative_keyword"].dropna()
                    if str(x).strip() and str(x).strip().lower() != "nan"
                ]
        except Exception:
            pass
        return pos, neg

    def _load_general_csv(self, path: Path) -> List[str]:
        items: List[str] = []
        try:
            df = pd.read_csv(path)
            target_col = None
            for col in df.columns:
                if any(k in col.lower() for k in ["keyword", "name", "text", "word", "term"]):
                    target_col = col
                    break
            if not target_col and len(df.columns) > 0:
                target_col = df.columns[0]

            if target_col:
                for val in df[target_col].dropna():
                    s = str(val).strip()
                    if s and s.lower() != "nan" and s not in items:
                        items.append(s)
        except Exception:
            pass
        return items

    def _extract_tweet_text(self, tweet: dict) -> str:
        """長文投稿（note_tweet）があれば全文を優先取得し、なければ通常のtextを返す"""
        note_tweet = tweet.get("note_tweet")
        if isinstance(note_tweet, dict) and note_tweet.get("text"):
            return str(note_tweet["text"])
        return str(tweet.get("text") or "")

    def _sleep_with_stop_check(self, total_seconds: int) -> bool:
        """停止フラグを1秒ごとに監視しながら待機する。停止されたら True を返す"""
        for _ in range(total_seconds):
            if is_x_stop_requested():
                return True
            time.sleep(1)
        return is_x_stop_requested()

    def _save_tweets_to_supabase(self, tweets: List[dict]) -> int:
        """取得したツイートを database.py の共通関数で保存・更新する"""
        saved_count = 0
        now_iso = datetime.now(timezone.utc).isoformat()

        for tweet in tweets:
            if is_x_stop_requested():
                break

            tweet_id = str(tweet.get("id") or "").strip()
            if not tweet_id:
                continue

            metrics = tweet.get("public_metrics") or {}
            like_count = int(metrics.get("like_count", 0) or 0)
            reply_count = int(metrics.get("reply_count", 0) or 0)
            post_url = f"https://twitter.com/i/web/status/{tweet_id}"

            post_data = {
                "platform": "X",
                "original_post_id": tweet_id,
                "post_text": self._extract_tweet_text(tweet),
                "post_url": post_url,
                "likes": like_count,
                "likes_count": like_count,
                "replies_count": reply_count,
                "posted_at": tweet.get("created_at"),
                "collected_at": now_iso,
            }

            res = insert_sns_post(post_data)
            if res is not None:
                saved_count += 1

        return saved_count

    def _run_search_loop(
        self,
        query: str,
        target_total: int,
        label: str,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
    ):
        if not X_API_BEARER_TOKEN:
            print("❌ X_API_BEARER_TOKEN が空のため検索を中止しました。")
            return

        reset_stop_x()
        safe_total = self._clamp_target_total(target_total)
        total_fetched = 0
        next_token: Optional[str] = None

        while total_fetched < safe_total:
            if is_x_stop_requested():
                print(f"🛑 停止リクエストを検知したため、{label} の収集を中断しました。")
                break

            remaining = safe_total - total_fetched
            # X Search API は max_results を 10〜100 にする必要がある
            fetch_limit = max(10, min(MAX_COLLECT_LIMIT, remaining))

            params = {
                "query": query,
                "max_results": fetch_limit,
                "tweet.fields": TWEET_FIELDS,
            }
            if start_time:
                params["start_time"] = start_time
            if end_time:
                params["end_time"] = end_time
            if next_token:
                params["next_token"] = next_token

            try:
                response = requests.get(SEARCH_ENDPOINT, headers=self.headers, params=params, timeout=30)
                if response.status_code == 429:
                    print("⚠️ レート制限に達しました。停止フラグを確認しながら最大15分間待機します...")
                    stopped = self._sleep_with_stop_check(900)
                    if stopped:
                        print(f"🛑 待機中に停止リクエストを検知したため、{label} を中断しました。")
                        break
                    continue
                elif response.status_code != 200:
                    print(f"❌ X API Error: {response.status_code}\n{response.text}")
                    break

                data = response.json()
                tweets = data.get("data") or []

                if not tweets:
                    print("ℹ️ これ以上取得できる新しいツイートがありません。")
                    break

                saved = self._save_tweets_to_supabase(tweets)
                total_fetched += len(tweets)
                print(f"📥 {label}累計取得件数: {total_fetched}件 (今回保存処理: {saved}件)")

                if is_x_stop_requested():
                    print(f"🛑 停止リクエストを検知したため、{label} の収集を中断しました。")
                    break

                next_token = (data.get("meta") or {}).get("next_token")
                if not next_token:
                    print("ℹ️ ページネーションの終端に達しました。")
                    break

                if self._sleep_with_stop_check(1):
                    print(f"🛑 停止リクエストを検知したため、{label} の収集を中断しました。")
                    break

            except Exception as e:
                print(f"💥 通信エラー: {e}")
                break

        print(f"🎉 {label} の収集処理が終了しました。合計取得数: {total_fetched}件")

    def fetch_and_analyze_or_target(
        self,
        tags: Optional[List[str]] = None,
        target_total: int = MAX_COLLECT_LIMIT,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
    ):
        safe_total = self._clamp_target_total(target_total)
        print(f"\n=== 【OR分析】目標 {safe_total} 件のデータ収集を開始 ===")

        clean_tags = [t.strip() for t in (tags or []) if t and t.strip()]
        if clean_tags:
            tag_query = " OR ".join([f'"{t}"' for t in clean_tags[:15]])
            query = f"({tag_query}) -is:retweet lang:ja"
        else:
            area_pool = self.cities[:5] + self.stations[:5]
            area_query = " OR ".join([f'"{a}"' for a in area_pool]) if area_pool else '"神戸市"'

            sentiment_pool = list(dict.fromkeys(self.negative_keywords + self.life_keywords + self.youth_keywords))
            sentiment_query = " OR ".join([f'"{s}"' for s in sentiment_pool[:8]]) if sentiment_pool else '"不満"'

            query = f"(神戸市 OR {area_query}) ({sentiment_query}) -is:retweet lang:ja"

        print(f"🔍 ORクエリ: {query}")
        self._run_search_loop(
            query=query,
            target_total=safe_total,
            label="OR分析",
            start_time=start_time,
            end_time=end_time,
        )

    def fetch_and_analyze_and_target(
        self,
        tags: Optional[List[str]] = None,
        target_total: int = MAX_COLLECT_LIMIT,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
    ):
        safe_total = self._clamp_target_total(target_total)
        print(f"\n=== 【AND分析】目標 {safe_total} 件の厳選データ収集を開始 ===")

        clean_tags = [t.strip() for t in (tags or []) if t and t.strip()]
        if clean_tags:
            tag_query = " ".join([f'"{t}"' for t in clean_tags[:10]])
            query = f"{tag_query} -is:retweet lang:ja"
        else:
            city = self.cities[0] if self.cities else "神戸市"
            station = self.stations[0] if self.stations else "三宮"
            neg = self.negative_keywords[0] if self.negative_keywords else "不満"
            query = f'"{city}" "{station}" "{neg}" -is:retweet lang:ja'

        print(f"🔍 ANDクエリ: {query}")
        self._run_search_loop(
            query=query,
            target_total=safe_total,
            label="AND分析",
            start_time=start_time,
            end_time=end_time,
        )

    def run_scan_with_tags(
        self,
        tags: Optional[List[str]] = None,
        mode: str = "or",
        target_total: int = MAX_COLLECT_LIMIT,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
    ):
        """main.py からの呼び出しを受け付けるラッパーメソッド（最大100件上限）"""
        safe_total = self._clamp_target_total(target_total)
        print(f"=== 【x.py 連携】タグ収集開始 (モード: {mode.upper()}, 上限: {safe_total}件, タグ: {tags}) ===")
        if mode.lower() == "and":
            self.fetch_and_analyze_and_target(
                tags=tags, target_total=safe_total, start_time=start_time, end_time=end_time
            )
        else:
            self.fetch_and_analyze_or_target(
                tags=tags, target_total=safe_total, start_time=start_time, end_time=end_time
            )


if __name__ == "__main__":
    analyzer = KobeMultiCSVAnalyzer()
    analyzer.fetch_and_analyze_or_target(target_total=MAX_COLLECT_LIMIT)