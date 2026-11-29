"""Groq chat completion adapter used for grounded answer generation and evaluation."""

from __future__ import annotations

import logging
from typing import Any

from backend.config import Settings, get_settings

logger = logging.getLogger(__name__)


def _provider_error_code(exc: Exception) -> str | None:
    body = getattr(exc, "body", None)
    if not isinstance(body, dict):
        return None
    direct_code = body.get("code")
    if isinstance(direct_code, str):
        return direct_code
    error = body.get("error")
    if isinstance(error, dict) and isinstance(error.get("code"), str):
        return error["code"]
    return None


class GroqGenerator:
    """Implement the project's text generator protocol with the Groq Chat API."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        client: Any | None = None,
        temperature: float | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.temperature = temperature
        if client is None:
            from groq import Groq

            client = Groq(api_key=self.settings.validate_api_key())
        self.client = client

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        response_mime_type: str | None = None,
        response_schema: Any | None = None,
    ) -> dict[str, Any]:
        if response_schema is not None:
            schema = response_schema.model_json_schema()
            prompt = (
                f"{prompt}\n\nReturn a JSON object matching this schema and include every "
                f"property. Use null for missing_information when evidence is sufficient, "
                f"and include cited_sources as an array (empty only when no citation applies):\n"
                f"{schema}"
            )
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        kwargs: dict[str, Any] = {
            "model": model or self.settings.groq_generation_model,
            "messages": messages,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if response_mime_type == "application/json":
            # JSON Object Mode keeps responses syntactically valid while local Pydantic
            # validation applies defaults to omitted optional fields.
            kwargs["response_format"] = {"type": "json_object"}
        try:
            result = self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            # Some smaller judge models occasionally fail Groq's JSON-mode
            # validation. Retry that judge request once with the configured
            # generation model so an otherwise complete evaluation is retained.
            error_code = _provider_error_code(exc)
            if (
                response_mime_type != "application/json"
                or error_code != "json_validate_failed"
                or not model
                or model == self.settings.groq_generation_model
            ):
                raise
            logger.warning(
                "Model %s returned invalid JSON; retrying this evaluation judgment with %s",
                model,
                self.settings.groq_generation_model,
            )
            kwargs["model"] = self.settings.groq_generation_model
            result = self.client.chat.completions.create(**kwargs)
        choice = result.choices[0]
        usage = result.usage
        return {
            "text": choice.message.content or "",
            "model": result.model,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "output_tokens": getattr(usage, "completion_tokens", None),
        }
