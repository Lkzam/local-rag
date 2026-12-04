"""A thin wrapper around a local Ollama model for text generation.

Ollama runs language models entirely on your machine, so this project needs no
API key and no internet connection once a model has been pulled.
"""
from __future__ import annotations

from . import config


class OllamaLLM:
    """Minimal client for chatting with a locally running Ollama model."""

    def __init__(self, model: str = config.OLLAMA_MODEL, host: str = config.OLLAMA_HOST) -> None:
        import ollama

        self.model = model
        self.host = host
        self.client = ollama.Client(host=host)

    def is_available(self) -> bool:
        """Return True if Ollama is running and the configured model is pulled."""
        try:
            data = self.client.list()
            models = getattr(data, "models", None)
            if models is None and isinstance(data, dict):
                models = data.get("models", [])
            names: list[str] = []
            for m in models or []:
                name = getattr(m, "model", None)
                if name is None and isinstance(m, dict):
                    name = m.get("model") or m.get("name")
                if name:
                    names.append(name)
            # Accept an exact match or a tag-less match (e.g. "llama3.2" vs "llama3.2:latest").
            return any(self.model == n or n.startswith(self.model + ":") for n in names)
        except Exception:
            return False

    def generate(self, prompt: str, system: str | None = None) -> str:
        """Send a single prompt to the model and return its reply as text."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat(model=self.model, messages=messages)

        # The ollama client returns a pydantic object in recent versions and a
        # plain dict in older ones — support both.
        message = getattr(response, "message", None)
        if message is not None:
            return getattr(message, "content", "") or ""
        return response["message"]["content"]
