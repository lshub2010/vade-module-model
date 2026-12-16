import json

import pytest

from model_module._managed_loopback import LoopbackSettingsError, parse_loopback_settings

_DEFAULT = {
    "format": 1,
    "base_url": "http://127.0.0.1:12345/v1",
    "model_name": "sample/fixture-model:small",
}


def encode(**overrides):
    return json.dumps(_DEFAULT | overrides, ensure_ascii=False).encode("utf-8")


@pytest.mark.parametrize("base_url", [
    "http://127.0.0.1:1/v1",
    "http://127.0.0.1:12345/v1",
    "http://[::1]:65535/v1",
])
def test_literal_loopback_requires_explicit_model(base_url):
    settings = parse_loopback_settings(encode(base_url=base_url))
    assert settings.base_url == base_url
    assert settings.model_name == _DEFAULT["model_name"]
    assert base_url not in repr(settings)
    assert settings.model_name not in repr(settings)


@pytest.mark.parametrize("raw", [
    None, "", b"", bytearray(b"{}"), b"{", b"{}", b"[]", b"null", b"\xff",
    b'{"format":1,"format":1}',
    b'{"format":1,"\\u0066ormat":1}',
    b'{"format":1,"base_url":"http://127.0.0.1:12345/v1","base_url":"http://[::1]:12345/v1","model_name":"m"}',
    b'{"format":1,"base_url":"http://127.0.0.1:12345/v1"}',
    b'{"format":1,"model_name":"fixture"}',
    b"\xef\xbb\xbf" + encode(),
    encode() + b"{}",
    encode() + b" " * 1024,
    encode(format=True),
    encode(format=1.0),
    encode(format=2),
    encode(authorization="inert-sentinel-not-a-credential"),
    encode(base_url=1234),
    encode(base_url=["http://127.0.0.1:12345/v1"]),
])
def test_closed_bounded_unique_document(raw):
    with pytest.raises(LoopbackSettingsError) as exc:
        parse_loopback_settings(raw)
    assert "inert-sentinel" not in str(exc.value)


@pytest.mark.parametrize("base_url", [
    "http://127.0.0.1/v1",
    "http://127.0.0.1:0/v1",
    "http://127.0.0.1:0060/v1",
    "http://127.0.0.1:65536/v1",
    "https://127.0.0.1:12345/v1",
    "http://localhost:12345/v1",
    "http://127.0.0.2:12345/v1",
    "http://2130706433:12345/v1",
    "http://127.0.0.1.example.invalid:12345/v1",
    "http://[::ffff:127.0.0.1]:12345/v1",
    "http://[::1%25lo]:12345/v1",
    "http://placeholder@127.0.0.1:12345/v1",
    "http://127.0.0.1:12345/v1/",
    "http://127.0.0.1:12345/%76%31",
    "http://127.0.0.1:12345/v1?flag=1",
    "http://127.0.0.1:12345/v1#flag",
    " http://127.0.0.1:12345/v1",
    "http://127.0.0.1:12345/v1\n",
    "http://example.invalid:12345/v1",
])
def test_endpoint_is_bounded_literal_without_normalization(base_url):
    with pytest.raises(LoopbackSettingsError, match="literal local HTTP"):
        parse_loopback_settings(encode(base_url=base_url))


@pytest.mark.parametrize("model_name", [
    "", " ", None, False, {}, " model", "model\n", "model\u202e", "测试", "*",
    "../fixture", "fixture/*", "a/b/c", "fixture?x", "a" * 129,
])
def test_model_requires_explicit_supported_identifier(model_name):
    with pytest.raises(LoopbackSettingsError, match="explicit valid model name"):
        parse_loopback_settings(encode(model_name=model_name))


def test_absence_cannot_fall_back_to_model_environment(monkeypatch):
    monkeypatch.setenv("MODEL_BASE_URL", _DEFAULT["base_url"])
    monkeypatch.setenv("MODEL_NAME", _DEFAULT["model_name"])
    with pytest.raises(LoopbackSettingsError, match="size or input type"):
        parse_loopback_settings(b"")


def test_parser_limits_include_max_document_and_model_boundaries():
    raw = encode(model_name="x" * 128)
    assert len(raw) < 1024
    assert parse_loopback_settings(raw + b" " * (1024 - len(raw))).model_name == "x" * 128
    with pytest.raises(LoopbackSettingsError, match="size or input type"):
        parse_loopback_settings(raw + b" " * (1025 - len(raw)))


@pytest.mark.parametrize("choice", ["", _DEFAULT["model_name"]])
def test_managed_client_uses_only_pinned_values_and_no_credential_lookup(monkeypatch, choice):
    from model_module import provider
    calls = []

    def fake(request):
        calls.append(request)
        return provider.HttpResponse(
            200, {}, b'{"choices":[{"message":{"role":"assistant","content":"ok"}}]}'
        )

    def deny_lookup(*args):
        raise AssertionError("no environment lookup on managed path")

    monkeypatch.setattr(provider, "urllib_transport", fake)
    monkeypatch.setattr(provider, "config_from_env", deny_lookup)
    with monkeypatch.context() as managed:
        from types import SimpleNamespace
        managed.setattr(provider, "os", SimpleNamespace(environ=SimpleNamespace(get=deny_lookup)))
        client = provider.managed_client(encode())
        body = {"model": choice, "messages": [{"role": "user", "content": "test"}]}
        reply, attempts = client.chat(body)
    assert body["model"] == choice and attempts == 1
    assert reply["message"]["content"] == "ok"
    request, = calls
    assert request.url == _DEFAULT["base_url"] + "/chat/completions"
    assert json.loads(request.body)["model"] == _DEFAULT["model_name"]
    assert set(request.headers) == {"Content-Type", "Accept", "User-Agent"}


@pytest.mark.parametrize("model", ["other", "sibling/name", "sample/fixture-model:large", "*"])
def test_managed_model_override_is_not_a_provider_selector(monkeypatch, model):
    from model_module import provider
    from model_module.tools import ToolFailure
    monkeypatch.setattr(provider, "urllib_transport", lambda req: pytest.fail("must not send"))
    with pytest.raises(ToolFailure) as failure:
        provider.managed_client(encode()).chat({"model": model})
    assert failure.value.code == "PERMISSION_DENIED"
    assert model not in failure.value.message


def test_invalid_profile_stops_before_building_app(monkeypatch):
    from model_module import __main__, server
    monkeypatch.setattr(server, "build_app", lambda **kw: pytest.fail("not configured"))
    with pytest.raises(LoopbackSettingsError):
        __main__.run_public_profile(b'{}')


def test_profile_is_not_an_ambient_setting(monkeypatch):
    from model_module import __main__
    from model_module import provider
    sdk = pytest.importorskip("vade_sdk")
    monkeypatch.setenv("MODEL_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("MODEL_API_KEY", "fixture-only")
    monkeypatch.setattr(provider, "urllib_transport", lambda req: pytest.fail("must not send"))
    observed = []

    def fake_run(self, argv):
        observed.append((list(argv), self.tool_names))
        return 0

    monkeypatch.setattr(sdk.ModuleApp, "run", fake_run)
    assert __main__.run_public_profile(encode()) == 0
    assert observed == [([], ("chat",))]
