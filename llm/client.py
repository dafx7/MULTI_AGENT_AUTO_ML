"""The only place that talks to an LLM. Versions B and C share it, so they use the same model.

It works with any API that follows the OpenAI chat format. Three environment variables choose it:
    LLM_API_KEY    required
    LLM_BASE_URL   optional, OpenCode Go by default
    LLM_MODEL      optional
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from http.client import HTTPException
from uuid import uuid4

from framework import StrategyError

BASE_URL = "https://opencode.ai/inference/go/openai/v1"
MODEL = "deepseek-v4.1-flash"
TIMEOUT = 180  # seconds; models that think before answering can be slow


class LLM:
    """One conversation with the model."""

    def __init__(self):
        self.model = os.environ.get("LLM_MODEL") or MODEL
        self._url = (os.environ.get("LLM_BASE_URL") or BASE_URL).rstrip("/") + "/chat/completions"
        self._key = os.environ.get("LLM_API_KEY", "").strip()
        self._session = str(uuid4())

    def ask(self, messages: list[dict]) -> str:
        """Send the conversation so far and return the model's answer as text."""
        if not self._key:
            raise StrategyError("LLM_API_KEY is not set. See the README")
        request = urllib.request.Request(
            self._url,
            data=json.dumps({"model": self.model, "messages": messages}).encode(),
            headers={
                "Authorization": f"Bearer {self._key}",
                "Content-Type": "application/json",
                "User-Agent": "multi-agent-automl/1.0",
                "x-opencode-session": self._session,  # OpenCode asks for this; other APIs ignore it
            })
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                answer = json.load(response)["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as error:
            details = error.read().decode(errors="replace").replace(self._key, "***")[:300]
            raise StrategyError(f"The LLM API answered with error {error.code}: {details}") from error
        except (OSError, HTTPException) as error:
            raise StrategyError(f"The LLM API could not be reached: {error}") from error
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise StrategyError("The LLM API sent a reply that is not in the OpenAI chat format") from error
        if not answer:
            raise StrategyError("The LLM sent an empty answer")
        return answer
