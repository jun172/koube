import os
from pathlib import Path
import traceback
import uuid
import resend
import uvicorn
from fastapi import FastAPI, BackgroundTasks, HTTPException, Query, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from supabase import Client
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from ai import IntegratedAnalysisEngine
from database import get_supabase_client, get_supabase_admin_client
from x import KobeMultiCSVAnalyzer
from stop_flag import request_stop_ai, request_stop_x

app = FastAPI(
    title="Unmute City Backend",
    description="SNSから市民の不満や課題を収集・AI分析し、ロジックツリーを生成するAPI",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

# CORS設定
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 各種クライアントの初期化
supabase: Client = get_supabase_client()
x_client = KobeMultiCSVAnalyzer()
RESEND_FROM = os.environ.get(
    "RESEND_FROM_EMAIL",
    "神戸市SNS分析ダッシュボード <info@kobe-city.bid>",
)
APP_BASE_URL = os.environ.get(
    "APP_BASE_URL",
    "https://koube-1050411145195.asia-northeast2.run.app",
).rstrip("/")


class IssueCatalogCreate(BaseModel):
    history_id: Optional[str] = None
    main_category: str
    sub_category: str
    detail_category: str
    ai_summary: str
    total_priority_score: int


class UserSchema(BaseModel):
    name: str
    email: str
    password: str


class SignupSchema(BaseModel):
    name: str
    email: str
    password: str


class PostCreate(BaseModel):
    post_text: str
    platform: str = "WebDashboard"


class PasswordResetSchema(BaseModel):
    new_password: str
    access_token: Optional[str] = None


class PasswordResetRequestSchema(BaseModel):
    email: str


class CollectionRequest(BaseModel):
    tags: List[str] = []
    mode: str = "or"  # "or" または "and"


# --- 静的ファイル・フロントエンド配信設定 ---
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def serve_static_html(filename: str):
    file_path = STATIC_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"{filename} not found in static folder.")
    return FileResponse(str(file_path))


@app.get("/", include_in_schema=False)
def serve_root():
    return serve_static_html("login.html")


# --- 認証系 API ---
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
        raise HTTPException(status_code=400, detail=str(e))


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
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/logout")
def logout():
    return {"message": "ログアウトしました"}


@app.put("/api/users/password-reset")
def reset_password(
    data: PasswordResetSchema,
    authorization: Optional[str] = Header(None),
):
    """
    リカバリーリンク等から取得した Supabase access_token（Bearer ヘッダーまたは body）を検証し、
    認証された本人のパスワードのみを更新する。
    """
    token = data.access_token
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()

    if not token:
        raise HTTPException(
            status_code=401,
            detail="パスワード再設定には認証トークン（access_token）が必要です。",
        )

    try:
        user_res = supabase.auth.get_user(token)
        authed_user = getattr(user_res, "user", None)
        user_id = getattr(authed_user, "id", None)
        if not user_id:
            raise HTTPException(status_code=401, detail="無効または期限切れの認証トークンです。")

        admin_supabase = get_supabase_admin_client()
        response = admin_supabase.auth.admin.update_user_by_id(
            str(user_id),
            {"password": data.new_password},
        )
        return {"message": "パスワードが正常に更新されました", "data": response}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/forgot-password")
def forgot_password(data: PasswordResetRequestSchema):
    try:
        resend.api_key = os.environ.get("RESEND_API_KEY", "")
        admin_supabase = get_supabase_admin_client()

        redirect_to = f"{APP_BASE_URL}/reset2.html"

        # Supabase Admin API でリカバリーリンクを生成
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

        # 万が一 action_link が取得できない場合のみフォールバック
        if not reset_link:
            reset_link = redirect_to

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
        email_response = resend.Emails.send(params)  # type: ignore
        return {"message": "パスワード再設定メールを送信しました", "resend_data": email_response}

    except HTTPException:
        raise
    except Exception as e:
        print(f"Password reset error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))

# 1. SNSデータ収集 & AI解析トリガーAPI (バックグラウンド実行)
@app.post("/api/collect")
async def trigger_collection(
    req: Optional[CollectionRequest] = None,
    background_tasks: BackgroundTasks = BackgroundTasks(),
):
    """
    Xデータ収集の完了後、続けてAI分析（IntegratedAnalysisEngine）を自動実行する。
    """
    tags = req.tags if req and req.tags else ["神戸", "三宮", "道路", "不満"]
    mode = req.mode if req and req.mode else "or"

    def run_pipeline():
        print(f"=== 【x.py 連携】タグ収集開始 (モード: {mode.upper()}, タグ: {tags}) ===")
        try:
            x_client.run_scan_with_tags(tags=tags, mode=mode)
        except Exception as e:
            print(f"💥 X収集パイプライン実行エラー: {e}")

        print("=== 【ai.py 連携】収集完了後のAI分析を自動開始 ===")
        try:
            ai_engine = IntegratedAnalysisEngine()
            ai_engine.analyze_and_classify_posts(limit=50)
        except Exception as e:
            print(f"💥 AI分析パイプライン実行エラー: {e}")

    background_tasks.add_task(run_pipeline)
    return {
        "message": f"タグ ({tags}) を用いた {mode.upper()} 条件でのXデータ収集とAI分析を開始しました。",
        "tags": tags,
        "mode": mode,
    }


# 2. 課題・ロジックツリーカタログ取得API
@app.get("/api/issues")
def get_issues(history_id: Optional[str] = Query(None)):
    try:
        query = supabase.table("issue_catalog").select("*")
        if history_id:
            query = query.eq("history_id", history_id)

        response = query.execute()
        return response.data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 3. 感情分析・優先度スコア結果取得API
@app.get("/api/analysis/{post_id}")
def get_analysis_result(post_id: int):
    try:
        response = supabase.table("ai_analysis_results").select("*").eq("sns_post_id", post_id).execute()
        if not response.data:
            raise HTTPException(status_code=404, detail="Analysis result not found for this post.")
        return response.data[0]
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 4. 履歴一覧取得API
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
        raise HTTPException(status_code=500, detail=str(e))


# 5. 履歴削除API
@app.delete("/api/history/{history_id}")
def delete_chat_history(history_id: str):
    try:
        response = supabase.table("chat_histories").delete().eq("id", history_id).execute()
        return {"message": "履歴を削除しました", "data": response.data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 不満・課題（complaint）に絞ったAI分析結果を取得するAPI
@app.get("/api/ai-analyses/complaints")
def get_complaint_analyses():
    try:
        response = (
            supabase.table("ai_analysis_results")
            .select(
                "id, is_valid_issue, post_type, sentiment_score, priority_score, analyzed_at, "
                "sns_posts(id, platform, post_text, likes_count, collected_at)"
            )
            .eq("post_type", "complaint")
            .order("priority_score", desc=True)
            .execute()
        )
        return {"complaints": response.data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 6. AI分析結果の一覧と紐づくSNS投稿・地域分類を取得するAPI（Web表示用）
@app.get("/api/ai-analyses")
def get_ai_analyses_with_posts():
    try:
        response = (
            supabase.table("ai_analysis_results")
            .select(
                "id, is_valid_issue, sentiment_score, priority_score, analyzed_at, "
                "sns_posts(id, platform, post_text, likes_count, collected_at)"
            )
            .order("analyzed_at", desc=True)
            .execute()
        )
        return {"analyses": response.data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- 個別HTMLファイル配信設定 ---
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


# --- キーワード検索 & Web表示用API ---
@app.get("/api/search")
def search_issues(q: str = Query(..., description="検索キーワード")):
    try:
        response = (
            supabase.table("issue_catalog")
            .select(
                "id, platform, post_text, ai_summary, ward, matched_area, "
                "main_category, likes_count, collected_at, sentiment_score, total_priority_score"
            )
            .ilike("post_text", f"%{q}%")
            .order("collected_at", desc=True)
            .execute()
        )

        seen_texts = set()
        posts = []

        if response.data and isinstance(response.data, list):
            for item in response.data:
                if not isinstance(item, dict):
                    continue

                raw_text = item.get("post_text")
                text = str(raw_text).strip() if raw_text is not None else ""
                if not text or text in seen_texts:
                    continue
                seen_texts.add(text)

                likes_val = item.get("likes_count")
                likes_int = int(float(likes_val)) if isinstance(likes_val, (int, float, str)) and str(likes_val).strip() else 0

                sentiment_val = item.get("sentiment_score")
                sentiment_float = float(sentiment_val) if isinstance(sentiment_val, (int, float, str)) and str(sentiment_val).strip() else 0.0

                priority_val = item.get("total_priority_score")
                priority_int = int(float(priority_val)) if isinstance(priority_val, (int, float, str)) and str(priority_val).strip() else 0

                summary_val = item.get("ai_summary")
                summary_str = str(summary_val).strip() if summary_val else "（要約なし）"

                area_val = item.get("matched_area")
                ward_val = item.get("ward")
                cat_val = item.get("main_category")
                plat_val = item.get("platform")

                posts.append({
                    "id": item.get("id"),
                    "summary": summary_str,
                    "post_text": text,
                    "matched_area": str(area_val) if area_val is not None else "",
                    "ward": str(ward_val) if ward_val is not None else "",
                    "likes": likes_int,
                    "topic_key": str(cat_val) if cat_val else (str(plat_val) if plat_val else "X"),
                    "collected_at": item.get("collected_at"),
                    "sentiment_score": sentiment_float,
                    "priority_score": priority_int,
                })

        history_id = str(uuid.uuid4())[:16]
        try:
            supabase.table("chat_histories").insert({
                "id": history_id,
                "query": q,
                "results": {"posts": posts},
            }).execute()
        except Exception as insert_err:
            print(f"History save error: {insert_err}")

        return {"query": q, "history_id": history_id, "posts": posts}

    except Exception as e:
        print("========== 検索APIエラー発生 ==========")
        traceback.print_exc()
        print("========================================")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/tree/post/{post_id}")
def get_post_tree(post_id: str):
    try:
        analysis_dict: Optional[Dict[str, Any]] = None
        if post_id.isdigit():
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
        if post_id.isdigit():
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

        children: List[Dict[str, Any]] = [sub_node]

        return {
            "name": str(main_cat),
            "children": children,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/posts")
def create_post(post: PostCreate):
    try:
        response = supabase.table("sns_posts").insert({
            "platform": post.platform,
            "post_text": post.post_text,
            "original_post_id": f"web_{uuid.uuid4()}",
        }).execute()
        return {"message": "投稿が保存されました", "data": response.data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/posts")
def get_posts():
    try:
        response = supabase.table("sns_posts").select("*").order("id", desc=True).execute()
        return {"posts": response.data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/run-ai-analysis")
def run_ai_analysis_for_all_posts(background_tasks: BackgroundTasks):
    def task():
        ai_engine = IntegratedAnalysisEngine()
        ai_engine.analyze_and_classify_posts(limit=50)

    background_tasks.add_task(task)
    return {"message": "AI一括解析処理をバックグラウンドで開始しました。"}


@app.get("/api/history/{history_id}")
def get_history_detail(history_id: str, sentiment: str = "all"):
    try:
        response = supabase.table("chat_histories").select("*").eq("id", history_id).execute()
        if not response.data:
            raise HTTPException(status_code=404, detail="指定された履歴が見つかりません")

        raw_data = response.data[0]
        history_data: dict = raw_data if isinstance(raw_data, dict) else {}

        results_obj = history_data.get("results")
        posts = results_obj.get("posts") if isinstance(results_obj, dict) else []
        if not isinstance(posts, list):
            posts = []

        if sentiment == "positive":
            filtered_posts = [p for p in posts if isinstance(p, dict) and float(p.get("sentiment_score", 0) or 0) > 0]
        elif sentiment == "negative":
            filtered_posts = [p for p in posts if isinstance(p, dict) and float(p.get("sentiment_score", 0) or 0) < 0]
        elif sentiment == "neutral":
            filtered_posts = [p for p in posts if isinstance(p, dict) and float(p.get("sentiment_score", 0) or 0) == 0]
        else:
            filtered_posts = posts

        return {
            "query": history_data.get("query", ""),
            "results": {"posts": filtered_posts},
            "summary": history_data.get("summary"),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/stop-x")
def stop_x_collection():
    request_stop_x()
    return {"message": "Xデータ収集の中断リクエストを送信しました。"}


@app.post("/api/stop-ai")
def stop_ai_analysis():
    request_stop_ai()
    return {"message": "AI一括解析の中断リクエストを送信しました。"}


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
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run("main:app", host="0.0.0.0", port=port)