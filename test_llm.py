from modules import llm_engine


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeCompletion:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def __init__(self, content):
        self._content = content

    def create(self, **kwargs):
        return _FakeCompletion(self._content)


class _FakeChat:
    def __init__(self, content):
        self.completions = _FakeCompletions(content)


class _FakeClient:
    def __init__(self, content):
        self.chat = _FakeChat(content)


class _FakeOpenAI:
    def __init__(self, api_key, base_url):
        self.api_key = api_key
        self.base_url = base_url
        self.chat = _FakeChat('{"charts":[],"follow_up_suggestions":[],"error":null}')


def test_generate_visualization_instructions_strips_markdown(monkeypatch):
    response = """```json
    {"chart_type":"bar","x_axis":"region","y_axis":"claim_amount","filters":[],"metrics":[{"column":"claim_amount","aggregation":"sum"}],"group_by":"region","sort":{"by":"claim_amount","order":"desc"},"limit":null}
    ```"""
    monkeypatch.setattr(llm_engine, "client", _FakeClient(response))

    result = llm_engine.generate_visualization_instructions(
        "Show me claim amount by region",
        {"region": {"type": "string"}, "claim_amount": {"type": "numeric"}},
    )

    assert result["chart_type"] == "bar"
    assert result["group_by"] == "region"


def test_generate_multi_chart_instructions_parses_wrapped_response(monkeypatch):
    response = """```json
    {"charts":[{"chart_type":"bar","x_axis":"region","y_axis":"claim_amount","title":"Claims by Region","filters":[],"metrics":[{"column":"claim_amount","aggregation":"sum"}],"group_by":"region","sort":{"by":"claim_amount","order":"desc"},"limit":null}],"follow_up_suggestions":["Filter to approved claims"],"error":null}
    ```"""
    monkeypatch.setattr(llm_engine, "client", _FakeClient(response))

    result = llm_engine.generate_multi_chart_instructions(
        "Show me claim amount by region",
        {"region": {"type": "string"}, "claim_amount": {"type": "numeric"}},
    )

    assert len(result["charts"]) == 1
    assert result["follow_up_suggestions"] == ["Filter to approved claims"]


def test_initialize_llm_accepts_nvidia_provider(monkeypatch):
    monkeypatch.setattr(llm_engine, "OpenAI", _FakeOpenAI)

    llm_engine.initialize_llm(
        "nvapi-test-key",
        provider="nvidia",
        model_name="meta/llama-3.1-70b-instruct",
        base_url="https://integrate.api.nvidia.com/v1",
    )

    assert llm_engine.ACTIVE_PROVIDER == "nvidia"
    assert llm_engine.MODEL_NAME == "meta/llama-3.1-70b-instruct"
    assert llm_engine.client.base_url == "https://integrate.api.nvidia.com/v1"
