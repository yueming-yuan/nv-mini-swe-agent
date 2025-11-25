"""Direct sglang model that calls /generate endpoint to preserve meta_info."""

import logging
import requests
from dataclasses import dataclass, field
from typing import Any

from minisweagent.models import GLOBAL_MODEL_STATS

logger = logging.getLogger("sglang_model")


@dataclass
class SglangModelConfig:
    model_name: str
    model_kwargs: dict[str, Any] = field(default_factory=dict)


class SglangModel:
    """Model that directly calls sglang /generate endpoint instead of litellm."""

    def __init__(self, **kwargs):
        self.config = SglangModelConfig(**kwargs)
        self.cost = 0.0
        self.n_calls = 0

        base_url = self.config.model_kwargs.get("base_url", "")
        if not base_url:
            raise ValueError("base_url is required for SglangModel")

        self.generate_url = base_url.replace("/v1", "") + "/generate"
        logger.info(f"SglangModel URL: {self.generate_url}")

    def _messages_to_text(self, messages: list[dict[str, str]]) -> str:
        """Convert OpenAI-style messages to text prompt."""
        parts = []
        for msg in messages:
            content = msg.get("content", "")
            if content:
                parts.append(content)
        return "\n\n".join(parts)

    def query(self, messages: list[dict[str, str]], responses: list[dict[str, str]], **kwargs) -> dict:
        """Query sglang /generate endpoint."""
        text_prompt = self._messages_to_text(messages)

        payload = {
            "text": text_prompt,
            "sampling_params": {
                "temperature": kwargs.get("temperature", 0.0),
                "top_p": kwargs.get("top_p", 1.0),
                "max_new_tokens": kwargs.get("max_new_tokens", 2048),
                "stop": kwargs.get("stop", []),
            },
            "return_logprob": True,
        }

        response = requests.post(self.generate_url, json=payload, timeout=7200)
        response.raise_for_status()
        output = response.json()

        self.n_calls += 1
        GLOBAL_MODEL_STATS.add(0)

        content = output.get("text", "")
        meta_info = output.get("meta_info", {})

        # Build OpenAI-compatible response_obj with meta_info preserved
        response_obj = {
            "choices": [
                {
                    "message": {"content": content, "role": "assistant"},
                    "finish_reason": self._map_finish_reason(meta_info),
                }
            ],
            "meta_info": meta_info,  # Preserve full meta_info
        }

        return {"content": content, "response_obj": response_obj}

    def _map_finish_reason(self, meta_info: dict) -> str:
        """Map sglang finish_reason to OpenAI format."""
        finish_type = meta_info.get("finish_reason", {}).get("type", "stop")
        return "length" if finish_type == "length" else "stop"

