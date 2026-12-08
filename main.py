import os
import json
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI(title="Museum AI Guide API")

# データ保存用の簡易JSONファイル（商用拡大時はSupabase等のDBに差し替え可能）
DATA_FILE = "exhibits_data.json"

# 初期サンプルデータ
DEFAULT_EXHIBITS = {
    "1": {
        "id": "1",
        "title": "メソポタミアの彩文土器（ハラフ期）",
        "era": "紀元前5500年頃・北メソポタミア",
        "image_url": "https://images.unsplash.com/photo-1610701596007-11502861dcfa?auto=format&fit=crop&w=800&q=80",
        "model_url": "",
        "catalog_text": (
            "本資料は紀元前5500年頃のハラフ文化期に製作された彩文土器である。"
            "精製された淡黄褐色の胎土に、酸化鉄を含む顔料で幾何学文様およびブクラニウム（牛頭文）が描かれている。"
            "ろくろは使用されておらず、輪積み成形によって極めて薄手に仕上げられている。"
            "祭祀儀礼や共同体の宴会における供献用容器として使用されたと考えられる。"
        )
    },
    "2": {
        "id": "2",
        "title": "ラピスラズリ製 円筒印章",
        "era": "紀元前2500年頃・ウル王墓出土様式",
        "image_url": "https://images.unsplash.com/photo-1599707367072-cd6ada2bc375?auto=format&fit=crop&w=800&q=80",
        "model_url": "",
        "catalog_text": (
            "アフガニスタン北東部バダフシャン地方産のラピスラズリを加工した円筒印章。"
            "軟らかい粘土板の上で転がすことで、陽刻の帯状文様（宴会図と動物闘争文）が連続して転写される。"
            "所有者の身分証明や交易品の封印（セキュリティ）として機能した。"
        )
    }
}

def load_data():
    if not os.path.exists(DATA_FILE):
        save_data(DEFAULT_EXHIBITS)
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_data(data):
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# リクエスト用のデータ型定義
class ChatRequest(BaseModel):
    exhibit_id: str
    question: str
    mode: str = "standard"  # standard, kids, expert, english
    custom_api_key: Optional[str] = None  # 館側設定のAPIキーを受け取る場合

class ExhibitUpdate(BaseModel):
    id: str
    title: str
    era: str
    image_url: str
    model_url: Optional[str] = ""
    catalog_text: str

# APIエンドポイント：展示一覧取得
@app.get("/api/exhibits")
def get_exhibits():
    return load_data()

# APIエンドポイント：展示データの保存・更新（管理画面用）
@app.post("/api/exhibits")
def upsert_exhibit(item: ExhibitUpdate):
    data = load_data()
    data[item.id] = item.dict()
    save_data(data)
    return {"status": "ok", "exhibit": data[item.id]}

# APIエンドポイント：AI学芸員への質問（本番Gemini API連携）
@app.post("/api/chat")
def chat_with_curator(req: ChatRequest):
    data = load_data()
    exhibit = data.get(req.exhibit_id)
    if not exhibit:
        raise HTTPException(status_code=404, detail="展示データが見つかりません")

    # 館側設定のAPIキー、またはサーバー環境変数のAPIキーを使用
    api_key = req.custom_api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=400, detail="APIキーが設定されていません。管理画面またはサーバー環境変数にGEMINI_API_KEYを設定してください。")

    # モード別の口調指示
    mode_instructions = {
        "standard": "一般の来館者向けに、丁寧でわかりやすく、知的好奇心をくすぐる標準的な解説文（150〜250文字程度）で答えてください。",
        "kids": "小学生の子ども向けに、難しい漢字や専門用語を避け、やさしい言葉遣いと親しみやすい表現（150文字程度）で答えてください。",
        "expert": "研究者・歴史愛好家向けに、学術的文脈や技術的特徴を踏まえた専門的かつ簡潔なトーン（200〜300文字程度）で答えてください。",
        "english": "Answer in natural, engaging English suitable for international museum visitors (around 60-100 words), strictly based on the provided catalog data."
    }

    system_instruction = f"""
あなたは美術館・博物館の公式AI展示ガイドです。
以下の【公式図録データ】に記載されている事実のみに基づいて、来館者の質問に回答してください。

【厳守ルール】
1. 【公式図録データ】に書かれていない事柄を質問された場合は、決して推測や一般知識で補わず、「提供されている公式資料にはその点についての記載がありません。展示室内の解説パネルまたは学芸員へお尋ねください。」と誠実に回答してください。
2. 回答スタイル：{mode_instructions.get(req.mode, mode_instructions["standard"])}

【展示タイトル】{exhibit["title"]}（{exhibit["era"]}）
【公式図録データ】
{exhibit["catalog_text"]}
"""

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=req.question,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2,  # 創造性を抑え、資料に忠実な回答にする
            )
        )
        return {"answer": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI応答エラー: {str(e)}")

# フロントエンド配信
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/hq")
def read_index():
    return FileResponse("static/index.html")
