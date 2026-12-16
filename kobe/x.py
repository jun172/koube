import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd
import requests
from dotenv import load_dotenv

from database import insert_sns_post
from stop_flag import is_x_stop_requested, reset_stop_x

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
X_API_BEARER_TOKEN = (os.environ.get("X_API_BEARER_TOKEN") or "").strip()
SEARCH_ENDPOINT = "https://api.x.com/2/tweets/search/all"
TWEET_FIELDS = "created_at,public_metrics,author_id,note_tweet"
MAX_COLLECT_LIMIT = 100

POST_TEXT_COLUMN_CANDIDATES = (
    "post_text",
    "text",
    "tweet_text",
    "content",
    "body",
    "本文",
    "ツイート本文",
    "投稿内容",
    "ツイート",
)


class KobeMultiCSVAnalyzer:
    def __init__(
        self,
        kobe_csv: str = "kobe.csv",
        stations_csv: str = "kobe_stations.csv",
        sentiment_csv: str = "kobe_sentiment_keywords.csv",
        master_csv: str = "kobe_keywords_master.csv",
        life_csv: str = "kobe_life_keywords.csv",
        youth_csv: str = "kobe_youth_sentiment_keywords.csv",
        exclude_csv: str = "exclude_keywords.csv",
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

        self.positive_keywords, self.negative_keywords = self._load_sentiments(
            self._resolve_csv_path(sentiment_csv)
        )

        self.master_keywords = self._load_general_csv(self._resolve_csv_path(master_csv))
        self.life_keywords = self._load_general_csv(self._resolve_csv_path(life_csv))
        self.youth_keywords = self._load_general_csv(self._resolve_csv_path(youth_csv))
        self.exclude_keywords = self._load_general_csv(self._resolve_csv_path(exclude_csv))

        print("📌 CSVロード完了:")
        print(f"  - 行政区: {len(self.cities)}件 / 町名: {len(self.towns)}件 / 駅名: {len(self.stations)}件")
        print(
            f"  - ポジティブ: {len(self.positive_keywords)}件 / ネガティブ: {len(self.negative_keywords)}件 / "
            f"マスター: {len(self.master_keywords)}件"
        )
        print(
            f"  - ライフ関連: {len(self.life_keywords)}件 / 若者向け: {len(self.youth_keywords)}件 / "
            f"除外キーワード: {len(self.exclude_keywords)}件"
        )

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

    def _read_dataframe_auto_encoding(self, path: Path, header: Optional[int] = 0) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(f"CSVファイルが見つかりません: {path}")

        raw_bytes = path.read_bytes()
        if not raw_bytes.strip():
            raise ValueError(f"CSVファイルが空です: {path}")

        last_err: Optional[Exception] = None
        for enc in ("utf-8-sig", "utf-8", "cp932", "shift_jis"):
            try:
                df = pd.read_csv(
                    path,
                    header=header,
                    encoding=enc,
                    dtype=str,
                    keep_default_na=False,
                )
                if len(df.columns) > 0:
                    return df
            except Exception as e:
                last_err = e

        raise ValueError(f"CSVの読み込みに失敗しました ({path}): {last_err}")

    def _load_csv_column(self, path: Path, col_name: str) -> List[str]:
        items: List[str] = []
        try:
            df = self._read_dataframe_auto_encoding(path, header=0)
            df.columns = pd.Index([str(c).strip() for c in df.columns])
            if col_name in df.columns:
                for val in df[col_name]:
                    s = str(val).strip()
                    if s and s.lower() != "nan" and "以下に掲載がない場合" not in s:
                        if s not in ["神戸", "神戸市"] and s not in items:
                            items.append(s)
        except Exception as e:
            print(f"⚠️ CSV列読み込みエラー ({path} / {col_name}): {e}")
        return items

    def _load_stations_csv(self, path: Path) -> List[str]:
        """ヘッダーあり・なし両対応で駅名CSVを安全に読み込む"""
        items: List[str] = []
        try:
            df = self._read_dataframe_auto_encoding(path, header=None)
            target_col = df.columns[0]
            for val in df[target_col]:
                s = str(val).strip()
                if s and s.lower() != "nan" and s.lower() != "station_name" and s not in items:
                    items.append(s)
        except Exception as e:
            print(f"⚠️ 駅名CSV読み込みエラー ({path}): {e}")
        return items

    def _load_sentiments(self, path: Path) -> Tuple[List[str], List[str]]:
        pos: List[str] = []
        neg: List[str] = []
        try:
            df = self._read_dataframe_auto_encoding(path, header=0)
            df.columns = pd.Index([str(c).strip() for c in df.columns])
            if "positive_keyword" in df.columns:
                pos = [
                    str(x).strip()
                    for x in df["positive_keyword"]
                    if str(x).strip() and str(x).strip().lower() != "nan"
                ]
            if "negative_keyword" in df.columns:
                neg = [
                    str(x).strip()
                    for x in df["negative_keyword"]
                    if str(x).strip() and str(x).strip().lower() != "nan"
                ]
        except Exception as e:
            print(f"⚠️ 感情CSV読み込みエラー ({path}): {e}")
        return pos, neg

    def _load_general_csv(self, path: Path) -> List[str]:
        items: List[str] = []
        try:
            df = self._read_dataframe_auto_encoding(path, header=0)
            df.columns = pd.Index([str(c).strip() for c in df.columns])
            target_col = None
            for col in list(df.columns):
                c_str = str(col)
                if any(k in c_str.lower() for k in ["keyword", "name", "text", "word", "term"]):
                    target_col = col
                    break
            if target_col is None and len(df.columns) > 0:
                target_col = df.columns[0]

            if target_col is not None:
                for val in df[target_col]:
                    s = str(val).strip()
                    if s and s.lower() != "nan" and s not in items:
                        items.append(s)
        except Exception as e:
            print(f"⚠️ 一般キーワードCSV読み込みエラー ({path}): {e}")
        return items

    # =========================================================================
    # 投稿CSVの読み込み & OR / AND 別々取得メソッド
    # =========================================================================

    def _resolve_post_text_column(
        self, columns: Sequence[Any], explicit_col: Optional[str] = None
    ) -> str:
        col_list = [str(c).strip() for c in columns]

        if explicit_col:
            if explicit_col in col_list:
                return explicit_col
            raise KeyError(
                f"指定された投稿本文列 '{explicit_col}' がCSVに存在しません。利用可能列: {col_list}"
            )

        col_map_lower = {c.lower(): c for c in col_list}
        for cand in POST_TEXT_COLUMN_CANDIDATES:
            if cand.lower() in col_map_lower:
                return col_map_lower[cand.lower()]

        for c_str in col_list:
            if any(token in c_str.lower() for token in ("text", "tweet", "body", "content", "本文", "投稿")):
                return c_str

        raise ValueError(f"投稿本文の列を特定できませんでした。CSVの列一覧: {col_list}")

    def load_posts_csv(
        self,
        csv_path: Union[str, Path],
        text_column: Optional[str] = None,
    ) -> pd.DataFrame:
        """X投稿CSVを確実に読み込み、本文列を正規化したDataFrameを返す"""
        resolved_path = self._resolve_csv_path(str(csv_path))
        df = self._read_dataframe_auto_encoding(resolved_path, header=0)
        df.columns = pd.Index([str(c).strip() for c in df.columns])

        target_col = self._resolve_post_text_column(list(df.columns), explicit_col=text_column)
        text_series = pd.Series(df[target_col], index=df.index, dtype="string").fillna("").str.strip()

        df = df.copy()
        df["_text"] = text_series
        df = df[df["_text"] != ""].copy()
        df["_text_lower"] = df["_text"].str.lower()
        df.reset_index(drop=True, inplace=True)
        return df

    @staticmethod
    def _normalize_search_keywords(keywords: Union[str, Sequence[str]]) -> List[str]:
        if isinstance(keywords, str):
            raw_tokens = re.split(r"[\s,、， ]+", keywords.strip())
        else:
            raw_tokens = []
            for item in keywords:
                if item is None:
                    continue
                raw_tokens.extend(re.split(r"[\s,、， ]+", str(item).strip()))

        cleaned: List[str] = []
        seen = set()
        for token in raw_tokens:
            t = token.strip()
            if t and t not in seen:
                seen.add(t)
                cleaned.append(t)
        return cleaned

    def _apply_exclude_filter(
        self,
        df: pd.DataFrame,
        case_sensitive: bool = False,
        extra_excludes: Optional[Sequence[str]] = None,
    ) -> pd.Series:
        excludes = list(self.exclude_keywords)
        if extra_excludes:
            excludes.extend(self._normalize_search_keywords(extra_excludes))

        if not excludes:
            return pd.Series(True, index=df.index)

        if case_sensitive:
            series = df["_text"]
            target_ex = excludes
        else:
            series = df["_text_lower"]
            target_ex = [ex.lower() for ex in excludes]

        keep_mask = pd.Series(True, index=df.index)
        for ex in target_ex:
            if ex:
                keep_mask = keep_mask & (~series.str.contains(ex, regex=False))
        return keep_mask

    @staticmethod
    def _dataframe_to_records(matched_df: pd.DataFrame) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        base_cols = [c for c in matched_df.columns if not str(c).startswith("_")]
        for _, row in matched_df.iterrows():
            item: Dict[str, Any] = {col: row[col] for col in base_cols}
            item["post_text"] = row["_text"]
            records.append(item)
        return records

    def fetch_posts_or_from_csv(
        self,
        csv_path: Union[str, Path],
        keywords: Union[str, Sequence[str]],
        text_column: Optional[str] = None,
        case_sensitive: bool = False,
        apply_exclude: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        【OR条件】指定キーワードの「いずれか1つ以上」を含む投稿をCSVから取得する。
        """
        kw_list = self._normalize_search_keywords(keywords)
        if not kw_list:
            return []

        df = self.load_posts_csv(csv_path, text_column=text_column)
        if df.empty:
            return []

        if case_sensitive:
            series = df["_text"]
            target_kws = kw_list
        else:
            series = df["_text_lower"]
            target_kws = [k.lower() for k in kw_list]

        or_mask = pd.Series(False, index=df.index)
        for kw in target_kws:
            or_mask = or_mask | series.str.contains(kw, regex=False)

        if apply_exclude:
            or_mask = or_mask & self._apply_exclude_filter(df, case_sensitive=case_sensitive)

        results = self._dataframe_to_records(df[or_mask])
        print(f"🔎 [CSV OR取得] キーワード={kw_list} -> {len(results)}件ヒット")
        return results

    def fetch_posts_and_from_csv(
        self,
        csv_path: Union[str, Path],
        keywords: Union[str, Sequence[str]],
        text_column: Optional[str] = None,
        case_sensitive: bool = False,
        apply_exclude: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        【AND条件】指定キーワードの「すべて」を含む投稿をCSVから取得する。
        """
        kw_list = self._normalize_search_keywords(keywords)
        if not kw_list:
            return []

        df = self.load_posts_csv(csv_path, text_column=text_column)
        if df.empty:
            return []

        if case_sensitive:
            series = df["_text"]
            target_kws = kw_list
        else:
            series = df["_text_lower"]
            target_kws = [k.lower() for k in kw_list]

        and_mask = pd.Series(True, index=df.index)
        for kw in target_kws:
            and_mask = and_mask & series.str.contains(kw, regex=False)

        if apply_exclude:
            and_mask = and_mask & self._apply_exclude_filter(df, case_sensitive=case_sensitive)

        results = self._dataframe_to_records(df[and_mask])
        print(f"🔎 [CSV AND取得] キーワード={kw_list} -> {len(results)}件ヒット")
        return results

    # =========================================================================
    # X Search API v2 収集・Supabase保存処理
    # =========================================================================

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