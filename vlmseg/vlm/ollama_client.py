"""Minimal Ollama client (HTTP API), deterministic and instrumented."""
from __future__ import annotations

import base64
import time

import requests


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, url: str = "http://localhost:11434", timeout_s: float = 600, retries: int = 2):
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self.retries = retries

    def show(self, model: str) -> dict:
        """Model metadata (digest, quantization, parameter size) for the paper's Table 1."""
        r = requests.post(f"{self.url}/api/show", json={"model": model}, timeout=60)
        r.raise_for_status()
        d = r.json()
        details = d.get("details", {})
        digest = d.get("digest") or d.get("model_info", {}).get("general.digest")
        if not digest:   # /api/show of recent versions has no digest: take it from the list of installed models
            try:
                tags = requests.get(f"{self.url}/api/tags", timeout=30).json().get("models", [])
                digest = next((m.get("digest") for m in tags if str(m.get("name", "")).lower() in (model.lower(), f"{model.lower()}:latest")), None)
            except Exception:  # noqa: BLE001
                digest = None
        return {"model": model, "digest": digest,
                "quantization": details.get("quantization_level"), "parameter_size": details.get("parameter_size"),
                "family": details.get("family"), "format": details.get("format"),
                "modified_at": d.get("modified_at")}

    def version(self) -> str:
        r = requests.get(f"{self.url}/api/version", timeout=30)
        r.raise_for_status()
        return r.json().get("version", "?")

    def chat_image(self, model: str, prompt: str, image_png: bytes, options: dict,
                   fmt: dict | str | None = None, think: bool | None = None) -> dict:
        """One user message with one image. Returns the answer text and the timings."""
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt,
                          "images": [base64.b64encode(image_png).decode("ascii")]}],
            "stream": False,
            "options": options,
            "keep_alive": "30m",
        }
        if fmt is not None:
            payload["format"] = fmt
        if think is not None:          # only for the models that have a reasoning mode (vlm.think_per_model)
            payload["think"] = think
        last_err = None
        for attempt in range(self.retries + 1):
            t0 = time.perf_counter()
            try:
                r = requests.post(f"{self.url}/api/chat", json=payload, timeout=self.timeout_s)
                wall = time.perf_counter() - t0
                if r.status_code != 200:
                    raise OllamaError(f"HTTP {r.status_code}: {r.text[:300]}")
                d = r.json()
                ns = 1e-9
                return {
                    "text": d.get("message", {}).get("content", ""),
                    "thinking_chars": len(d.get("message", {}).get("thinking") or ""),
                    "done_reason": d.get("done_reason"),
                    "wall_s": wall,
                    "total_s": (d.get("total_duration") or 0) * ns,
                    "load_s": (d.get("load_duration") or 0) * ns,
                    "prompt_tokens": d.get("prompt_eval_count"),
                    "prompt_s": (d.get("prompt_eval_duration") or 0) * ns,
                    "output_tokens": d.get("eval_count"),
                    "output_s": (d.get("eval_duration") or 0) * ns,
                }
            except (requests.ConnectionError, requests.Timeout, OllamaError) as e:  # transport errors only
                last_err = e
                time.sleep(2 * (attempt + 1))
        raise OllamaError(f"request failed after {self.retries + 1} attempts: {last_err}")
