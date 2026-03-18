from pathlib import Path

from dotenv import dotenv_values


def test_env_example_includes_supported_llm_provider_placeholders():
    env_values = dotenv_values(".env.example")
    assert env_values["LLM_PROVIDER"] == "groq"
    assert "GROQ_API_KEY" in env_values
    assert env_values["GROQ_API_KEY"] == "your-groq-api-key-here"
    assert "NVIDIA_API_KEY" in env_values
    assert env_values["NVIDIA_API_KEY"] == "your-nvidia-api-key-here"
    assert "GOOGLE_API_KEY" not in env_values


def test_system_prompt_contains_expected_top_level_fields():
    prompt_text = Path("prompts/system_prompt.txt").read_text(encoding="utf-8")
    assert '"charts"' in prompt_text
    assert '"follow_up_suggestions"' in prompt_text
    assert '"error"' in prompt_text
