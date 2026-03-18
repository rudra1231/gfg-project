import os

import pytest

from modules import llm_engine


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_GROQ_TESTS") != "1",
    reason="Set RUN_LIVE_GROQ_TESTS=1 to enable live Groq smoke tests.",
)


def test_live_groq_roundtrip():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        pytest.skip("GROQ_API_KEY is not set.")

    llm_engine.initialize_llm(api_key)
    result = llm_engine.generate_visualization_instructions(
        "Show claim amount by policy type",
        {
            "policy_type": {"type": "string", "sample_values": ["Health", "Auto"]},
            "claim_amount": {"type": "numeric", "sample_values": [1000, 2000]},
        },
    )

    assert isinstance(result, dict)
    assert result
