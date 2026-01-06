"""
HY-MT Translation Server
Uses transformers for inference (supports both CPU and GPU)
"""

import os
import json
import time
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn

# Lazy load model
model = None
tokenizer = None
device = None

app = FastAPI(title="HY-MT Translation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.getenv("MODEL_PATH", "/models/HY-MT1.5-1.8B")
MODEL_NAME = os.getenv("MODEL_NAME", "hy-mt")
PORT = int(os.getenv("API_PORT", "8800"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "2048"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))
TOP_P = float(os.getenv("TOP_P", "0.6"))
TOP_K = int(os.getenv("TOP_K", "20"))


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = MODEL_NAME
    messages: List[Message]
    max_tokens: int = MAX_TOKENS
    temperature: float = TEMPERATURE
    top_p: float = TOP_P
    top_k: int = TOP_K
    repetition_penalty: float = 1.05
    stop_token_ids: Optional[List[int]] = None


class ChatChoice(BaseModel):
    index: int = 0
    message: Message
    finish_reason: str = "stop"


class ChatResponse(BaseModel):
    id: str = "chatcmpl-cpu"
    object: str = "chat.completion"
    created: int
    model: str = "hy-mt"
    choices: List[ChatChoice]


# 简化的翻译接口
class TranslateRequest(BaseModel):
    text: str
    target_lang: str = "zh"  # 目标语言，默认中文
    source_lang: Optional[str] = None  # 源语言，可选

class TranslateResponse(BaseModel):
    text: str
    translated: str
    target_lang: str
    source_lang: Optional[str] = None


# 支持的语言映射 (38种语言)
LANG_MAP = {
    "zh": "中文",
    "en": "英语",
    "fr": "法语",
    "pt": "葡萄牙语",
    "es": "西班牙语",
    "ja": "日语",
    "tr": "土耳其语",
    "ru": "俄语",
    "ar": "阿拉伯语",
    "ko": "韩语",
    "th": "泰语",
    "it": "意大利语",
    "de": "德语",
    "vi": "越南语",
    "ms": "马来语",
    "id": "印尼语",
    "tl": "菲律宾语",
    "hi": "印地语",
    "zh-Hant": "繁体中文",
    "pl": "波兰语",
    "cs": "捷克语",
    "nl": "荷兰语",
    "km": "高棉语",
    "my": "缅甸语",
    "fa": "波斯语",
    "gu": "古吉拉特语",
    "ur": "乌尔都语",
    "te": "泰卢固语",
    "mr": "马拉地语",
    "he": "希伯来语",
    "bn": "孟加拉语",
    "ta": "泰米尔语",
    "uk": "乌克兰语",
    "bo": "藏语",
    "kk": "哈萨克语",
    "mn": "蒙古语",
    "ug": "维吾尔语",
    "yue": "粤语"
}


def load_model():
    global model, tokenizer, device
    if model is None:
        print(f"[INFO] Loading model from {MODEL_PATH}...")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        # Auto-detect device
        if torch.cuda.is_available():
            device = "cuda"
            dtype = torch.float16
            print(f"[INFO] Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = "cpu"
            dtype = torch.float32
            print("[INFO] Using CPU")
        
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=dtype,
            device_map=device,
            trust_remote_code=True
        )
        print(f"[INFO] Model loaded successfully on {device}!")
    return model, tokenizer


@app.get("/")
async def root():
    return {"service": "HY-MT Translation API", "mode": "CPU", "status": "running"}


@app.get("/health")
async def health():
    mode = "gpu" if torch.cuda.is_available() else "cpu"
    return {"status": "healthy", "mode": mode}


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{"id": "hy-mt", "object": "model", "owned_by": "tencent"}]
    }


@app.get("/languages")
async def get_languages():
    """获取支持的语言列表"""
    return {"languages": LANG_MAP}


@app.post("/translate", response_model=TranslateResponse)
async def translate(request: TranslateRequest):
    """
    简化的翻译接口
    - text: 要翻译的文本
    - target_lang: 目标语言代码 (zh, en, ja, ko, etc.)
    - source_lang: 源语言代码 (可选)
    """
    global device
    try:
        model, tokenizer = load_model()
        
        # 获取目标语言名称
        target_name = LANG_MAP.get(request.target_lang, request.target_lang)
        source_lang = request.source_lang
        
        # 构建翻译提示
        is_chinese = request.target_lang in ["zh", "zh-Hant", "yue"]
        if is_chinese or (source_lang and source_lang in ["zh", "zh-Hant", "yue"]):
            prompt = f"将以下文本翻译为{target_name}，注意只需要输出翻译后的结果，不要额外解释：\n\n{request.text}"
        else:
            prompt = f"Translate the following segment into {target_name}, without additional explanation.\n\n{request.text}"
        
        # 应用聊天模板
        messages = [{"role": "user", "content": prompt}]
        tokenized = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(device)
        
        # 生成翻译
        with torch.no_grad():
            outputs = model.generate(
                tokenized,
                max_new_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                top_k=TOP_K,
                repetition_penalty=1.05,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        input_len = tokenized.shape[1]
        translated = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()
        
        return TranslateResponse(
            text=request.text,
            translated=translated,
            target_lang=request.target_lang,
            source_lang=source_lang
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch_translate")
async def batch_translate(texts: List[str], target_lang: str = "zh"):
    """批量翻译接口"""
    results = []
    for text in texts:
        req = TranslateRequest(text=text, target_lang=target_lang)
        result = await translate(req)
        results.append(result.translated)
    return {"translations": results, "target_lang": target_lang}


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    global device
    try:
        model, tokenizer = load_model()
        
        # Build messages for chat template
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        
        # Apply chat template
        tokenized = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt"
        )
        
        # Move input to the same device as model
        tokenized = tokenized.to(device)
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                tokenized,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                repetition_penalty=request.repetition_penalty,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode only the new tokens
        input_len = tokenized.shape[1]
        output_text = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
        
        return ChatResponse(
            created=int(time.time()),
            choices=[
                ChatChoice(
                    message=Message(role="assistant", content=output_text.strip())
                )
            ]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    mode = "GPU" if torch.cuda.is_available() else "CPU"
    print(f"[INFO] Starting server on port {PORT} ({mode} mode)...")
    # Pre-load model
    load_model()
    uvicorn.run(app, host="0.0.0.0", port=PORT)
