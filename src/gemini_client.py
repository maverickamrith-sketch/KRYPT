"""Shared Google Gemini client with JSON-schema output and safe fallback status."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
except ImportError:
    pass


class GeminiService:
    """Thin wrapper around the Google Gen AI SDK.

    Requests are stateless. API keys are read from GEMINI_API_KEY or GOOGLE_API_KEY
    (or the local ignored .env file) and are never written to project files.
    """

    DEFAULT_MODEL = "gemini-3.8-flash"

    def __init__(self, api_key: str | None = None, model: str | None = None, client: Any = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL", self.DEFAULT_MODEL)
        self.client = client
        self.requests_attempted = 0
        self.requests_succeeded = 0
        self.requests_failed = 0
        self.last_error: str | None = None
        self.stage_status: dict[str, str] = {}

        if self.client is None and self.api_key:
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
            except Exception as exc:  # SDK import/configuration errors should not crash screening.
                self.last_error = f"Gemini client could not be initialized: {exc}"

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def generate_json(
        self,
        stage: str,
        prompt: str,
        schema: dict[str, Any],
        max_output_tokens: int = 4096,
    ) -> dict[str, Any] | None:
        """Call Gemini for schema-constrained JSON. Return None on failure for safe fallback."""
        if not self.enabled:
            self.stage_status[stage] = "not_configured"
            return None

        self.requests_attempted += 1
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_json_schema": schema,
                    "temperature": 0.1,
                    "max_output_tokens": max_output_tokens,
                },
            )
            parsed = getattr(response, "parsed", None)
            if parsed is None:
                response_text = getattr(response, "text", None)
                if not response_text:
                    raise ValueError("Gemini returned an empty response.")
                parsed = json.loads(response_text)
            elif hasattr(parsed, "model_dump"):
                parsed = parsed.model_dump()

            if not isinstance(parsed, dict):
                raise ValueError("Gemini response did not contain a JSON object.")

            self.requests_succeeded += 1
            self.stage_status[stage] = "success"
            return parsed
        except Exception as exc:
            self.requests_failed += 1
            self.last_error = f"{stage}: {str(exc)[:400]}"
            self.stage_status[stage] = "fallback"
            return None

    def status(self) -> dict[str, Any]:
        return {
            "provider": "Google Gemini",
            "configured": bool(self.api_key),
            "enabled": self.enabled,
            "model": self.model,
            "requests_attempted": self.requests_attempted,
            "requests_succeeded": self.requests_succeeded,
            "requests_failed": self.requests_failed,
            "last_error": self.last_error,
            "stage_status": dict(self.stage_status),
        }
