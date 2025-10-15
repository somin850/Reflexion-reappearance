import os
import sys
# 기존: import openai
from openai import OpenAI
from tenacity import (
    retry,
    stop_after_attempt,  # type: ignore
    wait_random_exponential,  # type: ignore
)

from typing import Optional, List
if sys.version_info >= (3, 8):
    from typing import Literal
else:
    from typing_extensions import Literal

Model = Literal["gpt-4", "gpt-3.5-turbo", "text-davinci-003", "gpt-4o", "gpt-4o-mini", "gpt-5-mini"]

# openai.api_key = os.getenv('OPENAI_API_KEY')  # v1 클라이언트는 환경변수 자동 사용
client = OpenAI()  # OPENAI_API_KEY를 내부에서 자동 사용

# ---- v1 Completions (Instruct 계열) ----
INSTRUCT_MODEL = os.getenv("INSTRUCT_MODEL", "gpt-3.5-turbo-instruct")

@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def get_completion(prompt: str, temperature: float = 0.0, max_tokens: int = 256, stop_strs: Optional[List[str]] = None) -> str:
    resp = client.completions.create(
        model=INSTRUCT_MODEL,        # text-davinci-003 대체 (v1에서는 제거됨)
        prompt=prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=1,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        stop=stop_strs,
    )
    # v1 반환 필드
    return resp.choices[0].text or ""

# ---- v1 Chat Completions ----
@retry(wait=wait_random_exponential(min=1, max=300), stop=stop_after_attempt(6))
def get_chat(prompt: str, model: Model, temperature: float = 0.0, max_tokens: int = 256, stop_strs: Optional[List[str]] = None, is_batched: bool = False) -> str:
    assert model != "text-davinci-003" 
    messages = [{"role": "user", "content": prompt}]
    resp = client.chat.completions.create(
        model=model,                 
        messages=messages,
        max_tokens=max_tokens,
        stop=stop_strs,
        temperature=temperature,
    )
    return resp.choices[0].message.content or ""
