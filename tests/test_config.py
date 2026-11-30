import pytest

from portobank_evals.config import load_settings, model_config, normalize_endpoint

ENV = {
    "AZURE_FOUNDRY_API_KEY": "secret",
    "AZURE_FOUNDRY_ENDPOINT": "https://porto.openai.azure.com",
    "AZURE_FOUNDRY_DEPLOYMENT": "gpt-5-mini",
}


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://porto.openai.azure.com",
        "https://porto.openai.azure.com/",
        "https://porto.openai.azure.com/openai/v1",
        "https://porto.openai.azure.com/openai/v1/",
    ],
)
def test_resource_endpoint_becomes_v1_base_url(endpoint):
    assert normalize_endpoint(endpoint) == "https://porto.openai.azure.com/openai/v1/"


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://porto.openai.azure.com",
        "https://porto.services.ai.azure.com/api/projects/capstone",
        "https://porto.openai.azure.com/openai/deployments/gpt-5-mini",
        "https://porto.openai.azure.com/?api-version=2025-01-01",
        "https://user:pass@porto.openai.azure.com",
        "https://porto.openai.azure.com/#v1",
        "https:///openai/v1",
    ],
)
def test_project_deployment_or_unsafe_endpoints_are_rejected(endpoint):
    with pytest.raises(ValueError, match="HTTPS"):
        normalize_endpoint(endpoint)


def test_settings_load_from_environment():
    settings = load_settings({**ENV, "AZURE_AI_PROJECT": "https://porto.services.ai.azure.com/api/projects/capstone"})

    assert settings.api_key == "secret"
    assert settings.base_url == "https://porto.openai.azure.com/openai/v1/"
    assert settings.deployment == "gpt-5-mini"
    assert settings.ai_project == "https://porto.services.ai.azure.com/api/projects/capstone"


def test_ai_project_is_optional():
    assert load_settings(ENV).ai_project is None


def test_missing_variables_are_named():
    with pytest.raises(ValueError, match="AZURE_FOUNDRY_API_KEY, AZURE_FOUNDRY_DEPLOYMENT"):
        load_settings({"AZURE_FOUNDRY_ENDPOINT": ENV["AZURE_FOUNDRY_ENDPOINT"]})


def test_model_config_uses_openai_format_for_the_v1_endpoint():
    assert model_config(load_settings(ENV)) == {
        "type": "openai",
        "base_url": "https://porto.openai.azure.com/openai/v1/",
        "api_key": "secret",
        "model": "gpt-5-mini",
    }
