"""Configuration management, secure .env loading, and secret redaction.

Strictly prohibits printing or persisting plaintext API keys in logs or reports.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[2]
SPECS_DIR = ROOT_DIR / "01_Specs"
CONFIG_DIR = ROOT_DIR / "02_Config"
OUTPUTS_DIR = ROOT_DIR / "03_Outputs"
ENV_FILE = ROOT_DIR / ".env"
PROFILES_FILE = CONFIG_DIR / "model_profiles.json"

PLATFORM_ENV_KEYS = {
    "deepseek": "DEEPSEEK_API_KEY",
    "qwen": "QWEN_API_KEY",
    "minimax": "MINIMAX_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "aihubmix": "AIHUBMIX_API_KEY",
}

DEFAULT_ENDPOINTS = {
    "deepseek": "https://api.deepseek.com/v1",
    "qwen": "https://maas.qianwenaiapi.com/compatible-mode/v1",
    "minimax": "https://api.minimaxi.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "aihubmix": "https://aihubmix.com/gemini/v1beta",
}


class SecretRedactor:
    """Scrubs known API secrets and generic sk-*/AIza* tokens from strings and nested dicts."""

    _SK_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b")
    _AIZA_PATTERN = re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b")

    def __init__(self, secrets: list[str] | None = None) -> None:
        self._secrets: list[str] = [s for s in (secrets or []) if s and len(s) >= 6]

    def register(self, secret: str) -> None:
        if secret and len(secret) >= 6 and secret not in self._secrets:
            self._secrets.append(secret)

    def redact_text(self, text: str) -> str:
        if not text:
            return text
        out = text
        for secret in self._secrets:
            out = out.replace(secret, "[REDACTED_API_KEY]")
        out = self._SK_PATTERN.sub("[REDACTED_API_KEY]", out)
        out = self._AIZA_PATTERN.sub("[REDACTED_API_KEY]", out)
        return out

    def redact_obj(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self.redact_text(obj)
        if isinstance(obj, list):
            return [self.redact_obj(x) for x in obj]
        if isinstance(obj, dict):
            cleaned: dict[str, Any] = {}
            for k, v in obj.items():
                key_lower = str(k).lower()
                if any(tok in key_lower for tok in ("api_key", "authorization", "secret", "token")) and isinstance(v, str):
                    if key_lower in ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens"):
                        cleaned[k] = v
                    else:
                        cleaned[k] = "[REDACTED]"
                else:
                    cleaned[k] = self.redact_obj(v)
            return cleaned
        return obj


GLOBAL_REDACTOR = SecretRedactor()


def ensure_env_from_config() -> Path:
    """Ensure local .env exists by converting 02_Config/api_keys.txt(.txt) if needed."""
    if ENV_FILE.exists():
        return ENV_FILE

    candidates = [
        CONFIG_DIR / "api_keys.txt",
        CONFIG_DIR / "api_keys.txt.txt",
    ]
    src = next((p for p in candidates if p.exists()), None)
    if src is None:
        raise FileNotFoundError(
            f"Neither {ENV_FILE} nor 02_Config/api_keys.txt(.txt) was found."
        )

    lines: list[str] = []
    for raw in src.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        lines.append(f"{key}={val}")

    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ENV_FILE


def load_env(override: bool = False) -> dict[str, str]:
    """Load key=value pairs from .env into os.environ and register secrets for redaction."""
    env_path = ensure_env_from_config()
    loaded: dict[str, str] = {}
    for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        loaded[key] = val
        if override or key not in os.environ:
            os.environ[key] = val
        if "KEY" in key.upper() or "SECRET" in key.upper() or "TOKEN" in key.upper():
            GLOBAL_REDACTOR.register(val)
    return loaded


def get_api_key(platform: str) -> str:
    """Return API key for platform ('deepseek', 'qwen', 'minimax') from .env/environment."""
    load_env(override=False)
    env_name = PLATFORM_ENV_KEYS[platform.lower()]
    key = os.environ.get(env_name, "").strip()
    if not key:
        raise RuntimeError(f"Missing API key environment variable: {env_name}")
    GLOBAL_REDACTOR.register(key)
    return key


class ModelProfile(BaseModel):
    """Verified API profile for a single (platform, fast/slow) experimental arm."""

    profile_id: str
    platform: Literal["deepseek", "qwen", "minimax", "gemini", "aihubmix"]
    api_protocol: Literal["openai_compat", "gemini_native"] = "openai_compat"
    display_name: str
    base_url: str
    model_id: str
    mode: Literal["fast", "slow"]
    thinking_label: str = Field(
        description="Human-readable label e.g. 'disabled', 'enabled', 'effort=low', 'effort=max'"
    )
    extra_params: dict[str, Any] = Field(default_factory=dict)
    stream: bool = False
    temperature: float = 0.0
    max_tokens: int = 2048
    is_deterministic: bool = False
    repeats_k: int = 3
    cot_delivery: Literal["none", "independent_field", "think_tag_in_content"] = "none"
    cot_field_name: str | None = None
    cot_passback_accepted: bool = False
    cot_passback_visible: bool = False
    tier2_split_eligible: bool = False
    is_approx_fast_control: bool = False
    notes: str = ""


class ExperimentProfilesConfig(BaseModel):
    """Container persisted to 02_Config/model_profiles.json after Phase 0."""

    phase0_completed_at: str
    profiles: list[ModelProfile]

    def by_id(self, profile_id: str) -> ModelProfile:
        for p in self.profiles:
            if p.profile_id == profile_id:
                return p
        raise KeyError(f"Unknown model profile_id: {profile_id}")

    def fast_profile_for_platform(self, platform: str) -> ModelProfile:
        for p in self.profiles:
            if p.platform == platform and p.mode == "fast":
                return p
        raise KeyError(f"No fast profile configured for platform: {platform}")


def save_model_profiles(config: ExperimentProfilesConfig, path: Path = PROFILES_FILE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(config.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_model_profiles(path: Path = PROFILES_FILE) -> ExperimentProfilesConfig:
    if not path.exists():
        raise FileNotFoundError(
            f"Model profiles file not found at {path}. Run Phase 0 probe first."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    return ExperimentProfilesConfig.model_validate(data)
