from __future__ import annotations

from openai import OpenAI

from src.config import Settings


class OpenAIChatClient:
    def __init__(self, settings: Settings):
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is missing. Please set it in .env.")
        self.model = settings.openai_model
        self.client = OpenAI(api_key=settings.openai_api_key)

    def complete_system_user(
        self,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 700,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return response.choices[0].message.content or ""
