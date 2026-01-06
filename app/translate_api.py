"""
HY-MT Translation API Server
A simple FastAPI wrapper for translation requests
"""

import os
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List

app = FastAPI(
    title="HY-MT Translation API",
    description="Tencent Hunyuan Machine Translation API",
    version="1.5"
)

VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8000")

# Supported languages
SUPPORTED_LANGUAGES = {
    "zh": "中文", "en": "英语", "fr": "法语", "pt": "葡萄牙语",
    "es": "西班牙语", "ja": "日语", "tr": "土耳其语", "ru": "俄语",
    "ar": "阿拉伯语", "ko": "韩语", "th": "泰语", "it": "意大利语",
    "de": "德语", "vi": "越南语", "ms": "马来语", "id": "印尼语",
    "tl": "菲律宾语", "hi": "印地语", "zh-Hant": "繁体中文",
    "pl": "波兰语", "cs": "捷克语", "nl": "荷兰语", "km": "高棉语",
    "my": "缅甸语", "fa": "波斯语", "gu": "古吉拉特语", "ur": "乌尔都语",
    "te": "泰卢固语", "mr": "马拉地语", "he": "希伯来语", "bn": "孟加拉语",
    "ta": "泰米尔语", "uk": "乌克兰语", "bo": "藏语", "kk": "哈萨克语",
    "mn": "蒙古语", "ug": "维吾尔语", "yue": "粤语"
}


class TranslateRequest(BaseModel):
    text: str
    source_lang: Optional[str] = None
    target_lang: str
    terminology: Optional[dict] = None  # {source_term: target_term}
    context: Optional[str] = None


class TranslateResponse(BaseModel):
    translated_text: str
    source_lang: Optional[str]
    target_lang: str


class BatchTranslateRequest(BaseModel):
    texts: List[str]
    source_lang: Optional[str] = None
    target_lang: str


class BatchTranslateResponse(BaseModel):
    translations: List[str]
    target_lang: str


def build_prompt(text: str, target_lang: str, source_lang: str = None, 
                terminology: dict = None, context: str = None) -> str:
    """Build translation prompt based on HY-MT format"""
    
    target_name = SUPPORTED_LANGUAGES.get(target_lang, target_lang)
    is_chinese_target = target_lang in ["zh", "zh-Hant", "yue"]
    is_chinese_source = source_lang in ["zh", "zh-Hant", "yue"] if source_lang else False
    
    # Use Chinese prompt for Chinese-related translations
    use_chinese_prompt = is_chinese_target or is_chinese_source
    
    prompt_parts = []
    
    # Add terminology if provided
    if terminology:
        prompt_parts.append("参考下面的翻译：")
        for src_term, tgt_term in terminology.items():
            prompt_parts.append(f"{src_term} 翻译成 {tgt_term}")
        prompt_parts.append("")
    
    # Add context if provided
    if context:
        prompt_parts.append(context)
        if use_chinese_prompt:
            prompt_parts.append(f"参考上面的信息，把下面的文本翻译成{target_name}，注意不需要翻译上文，也不要额外解释：")
        else:
            prompt_parts.append(f"Based on the context above, translate the following into {target_name}, without additional explanation.")
    else:
        # Standard translation prompt
        if use_chinese_prompt:
            prompt_parts.append(f"将以下文本翻译为{target_name}，注意只需要输出翻译后的结果，不要额外解释：")
        else:
            prompt_parts.append(f"Translate the following segment into {target_name}, without additional explanation.")
    
    prompt_parts.append("")
    prompt_parts.append(text)
    
    return "\n".join(prompt_parts)


async def call_vllm(prompt: str) -> str:
    """Call vLLM API for translation"""
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"{VLLM_URL}/v1/chat/completions",
            json={
                "model": "hy-mt",
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": 2048,
                "temperature": 0.7,
                "top_p": 0.6,
                "top_k": 20,
                "repetition_penalty": 1.05,
                "stop_token_ids": [127960]
            }
        )
        
        if response.status_code != 200:
            raise HTTPException(status_code=response.status_code, 
                              detail=f"vLLM error: {response.text}")
        
        result = response.json()
        return result["choices"][0]["message"]["content"].strip()


@app.get("/")
async def root():
    return {
        "service": "HY-MT Translation API",
        "version": "1.5",
        "supported_languages": SUPPORTED_LANGUAGES
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.get("/languages")
async def get_languages():
    return {"languages": SUPPORTED_LANGUAGES}


@app.post("/translate", response_model=TranslateResponse)
async def translate(request: TranslateRequest):
    """Translate text to target language"""
    
    if request.target_lang not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported target language: {request.target_lang}"
        )
    
    prompt = build_prompt(
        text=request.text,
        target_lang=request.target_lang,
        source_lang=request.source_lang,
        terminology=request.terminology,
        context=request.context
    )
    
    translated = await call_vllm(prompt)
    
    return TranslateResponse(
        translated_text=translated,
        source_lang=request.source_lang,
        target_lang=request.target_lang
    )


@app.post("/translate/batch", response_model=BatchTranslateResponse)
async def batch_translate(request: BatchTranslateRequest):
    """Translate multiple texts to target language"""
    
    if request.target_lang not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported target language: {request.target_lang}"
        )
    
    translations = []
    for text in request.texts:
        prompt = build_prompt(
            text=text,
            target_lang=request.target_lang,
            source_lang=request.source_lang
        )
        translated = await call_vllm(prompt)
        translations.append(translated)
    
    return BatchTranslateResponse(
        translations=translations,
        target_lang=request.target_lang
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
