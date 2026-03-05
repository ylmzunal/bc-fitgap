import json
import logging
import httpx
from src.core.config import settings

logger = logging.getLogger(__name__)

class LLMClient:

    def __init__(self, use_openai: bool = False):
        if use_openai:
            self.base_url = f"https://api.openai.com/v1"
            self.model = settings.OPENAI_MODEL
            self.headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {settings.OPENAI_API_KEY}"
            }
            logger.info(f"LLM: OpenAI ({self.model})")
        else:
            self.base_url = settings.LLM_BASE_URL
            self.model = settings.LLM_MODEL_NAME
            self.headers = {
                "Content-Type": "application/json",
                "Authorization": "Bearer ollama"
            }
            logger.info(f"LLM: Local Ollama ({self.model})")

    def generate(self, prompt: str, system_prompt: str = "", json_mode: bool = False) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "stream": False
        }

        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=120.0
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except Exception as e:
            logger.error(f"LLM error: {e}")
            return "{}"