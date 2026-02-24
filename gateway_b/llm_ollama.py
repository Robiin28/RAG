from __future__ import annotations

from typing import Optional

import httpx


class OllamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def chat(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        num_ctx: int = 4096,
        num_predict: int = 500,
    ) -> Optional[str]:
        payload = {
            "model": model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict},
        }
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=payload)
            if resp.status_code != 200:
                return None
            data = resp.json()
            return (data.get("message") or {}).get("content")
        except Exception:
            return None

