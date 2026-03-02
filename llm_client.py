"""
OpenAI API client (GPT-4o-mini by default).

Set your key via the OPENAI_API_KEY environment variable or in the .env file.
"""

import time
import json
import numpy as np
from dataclasses import dataclass
from openai import OpenAI

import config


@dataclass
class LLMResponse:
    content: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class OpenAIClient:
    """
    Thin wrapper around the OpenAI Chat Completions API.

    Usage:
        client = OpenAIClient()
        response = client.chat([{"role": "user", "content": "Hello!"}])
        print(response.content)
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = config.OPENAI_MODEL,
    ):
        self.model = model
        self._client = OpenAI(api_key=api_key or config.OPENAI_API_KEY)

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 1024,
        temperature: float = 0.1,
    ) -> LLMResponse:
        start = time.time()
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        latency_ms = (time.time() - start) * 1000

        content = resp.choices[0].message.content or ""
        return LLMResponse(
            content=content,
            input_tokens=resp.usage.prompt_tokens,
            output_tokens=resp.usage.completion_tokens,
            latency_ms=latency_ms,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of strings using OpenAI's embedding model.
        Returns L2-normalised vectors (safe for cosine similarity via dot product).
        """
        resp = self._client.embeddings.create(
            model=config.OPENAI_EMBEDDING_MODEL,
            input=texts,
        )
        vectors = [item.embedding for item in resp.data]
        # L2-normalise so dot product == cosine similarity
        result = []
        for v in vectors:
            arr = np.array(v, dtype=np.float64)
            norm = np.linalg.norm(arr)
            result.append((arr / max(norm, 1e-8)).tolist())
        return result

    def chat_json(
        self,
        messages: list[dict],
        max_tokens: int = 1024,
    ) -> dict:
        """Like chat(), but parse the response as JSON (empty dict on failure)."""
        resp = self.chat(messages, max_tokens=max_tokens)
        content = resp.content.strip()
        # strip markdown code fences if present
        if content.startswith("```"):
            lines = content.split("\n")
            content = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {}
