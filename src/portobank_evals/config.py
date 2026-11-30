import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

REQUIRED = ("AZURE_FOUNDRY_API_KEY", "AZURE_FOUNDRY_ENDPOINT", "AZURE_FOUNDRY_DEPLOYMENT")


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    deployment: str
    ai_project: str | None


def normalize_endpoint(endpoint: str) -> str:
    parts = urlsplit(endpoint)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or parts.path.rstrip("/") not in ("", "/openai/v1")
    ):
        raise ValueError(
            "Use the resource HTTPS URL, with or without /openai/v1/. "
            "Project (/api/projects/...) and deployment URLs are not accepted."
        )
    base_url = endpoint.rstrip("/")
    if not base_url.endswith("/openai/v1"):
        base_url = f"{base_url}/openai/v1"
    return f"{base_url}/"


def load_settings(env: Mapping[str, str] = os.environ) -> Settings:
    missing = [name for name in REQUIRED if not env.get(name)]
    if missing:
        raise ValueError(f"Missing environment variables: {', '.join(missing)}")
    return Settings(
        api_key=env["AZURE_FOUNDRY_API_KEY"],
        base_url=normalize_endpoint(env["AZURE_FOUNDRY_ENDPOINT"]),
        deployment=env["AZURE_FOUNDRY_DEPLOYMENT"],
        ai_project=env.get("AZURE_AI_PROJECT") or None,
    )


def model_config(settings: Settings) -> dict[str, str]:
    return {
        "type": "openai",
        "base_url": settings.base_url,
        "api_key": settings.api_key,
        "model": settings.deployment,
    }
