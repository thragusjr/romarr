"""The chat agent against fake streaming providers and a real ROMarr HTTP server.

No test reaches a real model: every provider is a local fake that streams the
wire format the real one does (Ollama NDJSON, OpenAI SSE, Anthropic SSE).
"""
from __future__ import annotations

import json
import threading
from dataclasses import replace
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import pytest
import requests

from romarr import chat_agent, chat_providers, chat_releases
from romarr.app import ROMarr, make_handler
from romarr.indexers import Prowlarr, ProwlarrConfig, SEARCH_CATEGORIES
from romarr.selection import Release
from test_interactive_search import FakeClient
from test_parallel_search import european_packs, example_quest_rows

KEY = "chat-fixture-key"
SECRET = "sk-provider-secret-1234"


class FakeProvider(BaseHTTPRequestHandler):
    """Replays scripted replies per path and records every request."""

    script: ClassVar[dict[str, list]] = {}
    seen: ClassVar[list[dict]] = []

    def log_message(self, *args):
        pass

    def _reply(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}") if length else {}
        type(self).seen.append({"path": self.path, "headers": dict(self.headers), "body": body})
        queue = type(self).script.get(self.path) or []
        status, ctype, payload = queue.pop(0) if len(queue) > 1 else (queue[0] if queue else (404, "application/json", b"{}"))
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = _reply
    do_POST = _reply


def ndjson(*chunks):
    return (200, "application/x-ndjson", "".join(json.dumps(c) + "\n" for c in chunks).encode())


def sse(*events):
    return (200, "text/event-stream",
            "".join(f"event: {e.get('type', 'message')}\ndata: {json.dumps(e)}\n\n" for e in events).encode()
            + b"data: [DONE]\n\n")


def ollama_tool(name, arguments):
    return ndjson({"message": {"role": "assistant", "content": "",
                               "tool_calls": [{"function": {"name": name, "arguments": arguments}}]},
                   "done": True, "prompt_eval_count": 10, "eval_count": 5})


def ollama_text(*parts):
    chunks = [{"message": {"role": "assistant", "content": p}, "done": False} for p in parts]
    return ndjson(*chunks, {"message": {"content": ""}, "done": True, "prompt_eval_count": 10, "eval_count": 5})


@pytest.fixture
def provider(monkeypatch):
    FakeProvider.script, FakeProvider.seen = {}, []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeProvider)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_port}"
    for env_var in chat_providers.URL_ENV.values():
        monkeypatch.setenv(env_var, f"{url} {url}/v1")
    yield url
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def service(tmp_path, monkeypatch):
    """Run real scoring with a local source and no external actions."""
    monkeypatch.setattr("romarr.app.Scheduler.start", lambda self: None)
    monkeypatch.setattr(ROMarr, "_refresh_counts", lambda *a, **kw: None)
    svc = ROMarr({"ROMARR_DATA": str(tmp_path / "state.json"), "ROMARR_API_KEY": KEY})
    svc.calls = []
    svc.terms = []
    svc.rows = [Release("Chrono Trigger (USA)", 4194304, 12, (1000,), "https://example.invalid/?apikey=leak",
                        "torrent", "Fixture", info_url="https://indexer.example/t/1?apikey=leak", platform_hint="snes"),
                Release("Chrono Trigger (Beta)", 4194304, 1, (1000,), "secret", "torrent", "Fixture", platform_hint="snes")]

    def search(term):
        """Count the two real query legs, including requests with no results."""
        svc.terms.append(term)
        return svc.rows

    svc.prowlarr = SimpleNamespace(search=search)
    svc.indexers = []
    svc._hub_releases = lambda *a, **kw: []

    def add_wanted(game, platform, monitored=True, search=False, parts=None):
        svc.calls.append(("add_wanted", game, platform, monitored, search))
        return {"ok": True, "game": game, "platform": platform}
    svc.add_wanted = add_wanted
    svc.grab = lambda *args, **kw: svc.calls.append((args, kw)) or {"ok": True}
    svc.drop_request = lambda game, platform: svc.calls.append(("drop", game, platform)) or True
    svc.health = lambda: {"ok": True, "prowlarr": True, "romm": True, "library": True,
                          "library_path": "/srv/roms/secret", "libraries": [], "libraries_ok": 0,
                          "libraries_total": 0, "queued": 0, "dats": {"loaded": 1}}
    return svc


def configure(service, url, **extra):
    """Enable the agent against the fake provider; keyword overrides win."""
    return chat_agent.save_config(service, {"enabled": True, "provider": "ollama", "base_url": url,
                                            "model": "qwen2.5:7b", **extra})


def run(events):
    return [e for e in events]


# -- configuration and secrets -------------------------------------------------

def test_key_is_masked_kept_on_blank_and_stripped_from_backups(service, provider):
    configure(service, provider, provider="openai", api_key=SECRET)
    public = chat_agent.public_config(service)
    assert public["api_key"] == chat_agent.MASK and public["api_key_set"] and SECRET not in json.dumps(public)
    chat_agent.save_config(service, {"api_key": "", "model": "gpt-x"})
    chat_agent.save_config(service, {"api_key": chat_agent.MASK})
    assert chat_agent.config(service)["api_key"] == SECRET
    assert SECRET not in json.dumps(service.safe_settings())
    from romarr.ops import make_backup
    assert SECRET not in json.dumps(make_backup(service.store.settings))
    # A general settings save never carries the chat agent block: it is dropped,
    # so a masked echo can neither overwrite nor resurrect the key.
    echoed = service.restore_masked_items({"chat_agent": service.safe_settings()["chat_agent"]})
    assert "chat_agent" not in echoed
    assert chat_agent.config(service)["api_key"] == SECRET
    chat_agent.save_config(service, {"clear_api_key": True})
    assert chat_agent.config(service)["api_key"] == ""


@pytest.mark.parametrize("patch", [{"provider": "bard"}, {"base_url": "ftp://x"},
                                   {"base_url": "http://user:pw@host"}, {"max_steps": 99},
                                   {"tool_mode": "magic"}, {"enabled": "yes"}])
def test_bad_settings_are_refused(service, patch):
    with pytest.raises(ValueError):
        chat_agent.save_config(service, patch)


def test_models_and_test_read_ollama_tags(service, provider):
    configure(service, provider)
    FakeProvider.script["/api/tags"] = [(200, "application/json",
                                         json.dumps({"models": [{"name": "qwen2.5:7b"}, {"name": "llama3.2:3b"}]}).encode())]
    assert chat_agent.models(service, {})["models"] == ["llama3.2:3b", "qwen2.5:7b"]
    assert chat_agent.test(service, {})["model_found"] is True
    assert chat_agent.test(service, {"model": "absent"})["model_found"] is False


def test_bad_key_is_reported_plainly_without_echoing_it(service, provider):
    configure(service, provider, provider="openai", api_key=SECRET)
    FakeProvider.script["/models"] = [(401, "application/json",
                                       json.dumps({"error": {"message": f"bad key {SECRET}"}}).encode())]
    result = chat_agent.test(service, {})
    assert result["ok"] is False and "refused the API key" in result["error"]
    assert SECRET not in result["error"]
    assert FakeProvider.seen[-1]["headers"]["Authorization"] == f"Bearer {SECRET}"


def test_saved_key_never_follows_an_unsaved_address(service, provider, monkeypatch):
    configure(service, provider, provider="openai", api_key=SECRET)
    FakeProvider.script["/models"] = [(200, "application/json", b'{"data": [{"id": "m"}]}')]
    assert chat_agent.models(service, {})["ok"]
    assert FakeProvider.seen[-1]["headers"]["Authorization"] == f"Bearer {SECRET}"
    other = provider.replace("127.0.0.1", "localhost")
    monkeypatch.setenv("ROMARR_CHAT_OPENAI_URLS", f"{provider} {other}")
    assert chat_agent.models(service, {"base_url": other})["ok"]
    assert "Authorization" not in FakeProvider.seen[-1]["headers"]
    assert chat_agent.models(service, {"base_url": other, "api_key": "typed-key"})["ok"]
    assert FakeProvider.seen[-1]["headers"]["Authorization"] == "Bearer typed-key"
    assert chat_agent.config(service)["api_key"] == SECRET


def test_anthropic_turns_alternate_after_a_cancelled_action():
    system, messages = chat_providers._anthropic_messages([
        {"role": "system", "content": "sys"}, {"role": "user", "content": "grab it"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "name": "grab_release",
                                                             "arguments": {"search_id": "a", "label": "r01"}}]},
        {"role": "tool", "tool_call_id": "t1", "name": "grab_release", "content": "{}"},
        {"role": "user", "content": "never mind"}])
    assert system == "sys" and [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[-1]["content"][-1] == {"type": "text", "text": "never mind"}


def test_unreachable_provider_is_a_plain_error(service, monkeypatch):
    monkeypatch.setenv("ROMARR_CHAT_OLLAMA_URLS", "http://127.0.0.1:9")
    chat_agent.save_config(service, {"enabled": True, "base_url": "http://127.0.0.1:9", "model": "m"})
    result = chat_agent.models(service, {})
    assert result["ok"] is False and "Could not connect to Ollama" in result["error"]


# -- the tool loop -------------------------------------------------------------

def test_disabled_agent_does_nothing(service, provider):
    configure(service, provider, enabled=False)
    events = run(chat_agent.chat(service, "owner", "hi"))
    assert events[0]["type"] == "error" and "disabled" in events[0]["message"]
    assert not FakeProvider.seen


def test_native_tool_loop_streams_results_and_keeps_history(service, provider):
    configure(service, provider)
    FakeProvider.script["/api/chat"] = [ollama_tool("search_releases", {"game": "Chrono Trigger", "platform": "snes"}),
                                        ollama_text("Best is ", "the USA release.")]
    events = run(chat_agent.chat(service, "owner", "find chrono trigger"))
    kinds = [e["type"] for e in events]
    assert kinds == ["tool_call", "tool_result", "text", "text", "done"]
    result = json.loads(events[1]["result"])
    first_row = result["releases"][0]
    assert first_row["accepted"] and first_row["regions"] == ["usa"]
    assert first_row["label"] == "r01" and first_row["size_bytes"] == 4194304
    assert "leak" not in events[1]["result"] and "info_url" not in events[1]["result"]
    first, second = FakeProvider.seen[0]["body"], FakeProvider.seen[1]["body"]
    assert any(t["function"]["name"] == "grab_release" for t in first["tools"])
    assert second["messages"][-1]["role"] == "tool" and second["messages"][-1]["tool_name"] == "search_releases"
    history = chat_agent.load_history(service, chat_agent.user_key("owner"))
    assert [m["role"] for m in history] == ["user", "assistant", "tool", "assistant"]
    assert history[-1]["content"] == "Best is the USA release."
    explain = run(chat_agent.chat(service, "owner", "x"))  # provider replays the last reply
    assert explain[-1]["type"] == "done"


def test_write_tools_wait_for_an_explicit_confirm(service, provider):
    configure(service, provider)
    FakeProvider.script["/api/chat"] = [ollama_tool("add_to_wanted", {"game": "Chrono Trigger", "platform": "snes",
                                                                      "search": "true"}),
                                        ollama_text("Added.")]
    events = run(chat_agent.chat(service, "owner", "add it"))
    confirm = next(e for e in events if e["type"] == "confirm")
    assert confirm["summary"] == "Add Chrono Trigger (snes) to Wanted" and not confirm["destructive"]
    assert service.calls == [] and len(FakeProvider.seen) == 1
    assert chat_agent.view_history(service, "owner")["pending"][0]["id"] == confirm["id"]
    # Someone else cannot answer it, and a model cannot either: only this endpoint can.
    assert run(chat_agent.confirm(service, "oidc:eve", confirm["id"], True))[0]["type"] == "error"
    after = run(chat_agent.confirm(service, "owner", confirm["id"], True))
    assert service.calls == [("add_wanted", "Chrono Trigger", "snes", True, True)]
    assert [e["type"] for e in after] == ["tool_call", "tool_result", "text", "done"]
    assert run(chat_agent.confirm(service, "owner", confirm["id"], True))[0]["type"] == "error"
    assert len(service.calls) == 1


def test_declined_and_destructive_actions_do_not_run(service, provider):
    configure(service, provider)
    FakeProvider.script["/api/chat"] = [ollama_tool("remove_from_wanted", {"game": "Zelda", "platform": "nes"}),
                                        ollama_text("Okay, left it.")]
    confirm = next(e for e in run(chat_agent.chat(service, "owner", "drop zelda")) if e["type"] == "confirm")
    assert confirm["destructive"] is True
    after = run(chat_agent.confirm(service, "owner", confirm["id"], False))
    assert service.calls == [] and "declined" in after[1]["result"]


def test_new_message_cancels_a_pending_confirm(service, provider):
    configure(service, provider)
    search = chat_agent._search_releases(service, chat_agent.SearchInput("Chrono Trigger", "snes"),
                                         chat_agent.user_key("owner"))
    args = {"search_id": search["search_id"], "label": "r01"}
    FakeProvider.script["/api/chat"] = [ollama_tool("grab_release", args), ollama_text("ok")]
    confirm = next(e for e in run(chat_agent.chat(service, "owner", "grab")) if e["type"] == "confirm")
    run(chat_agent.chat(service, "owner", "never mind"))
    assert run(chat_agent.confirm(service, "owner", confirm["id"], True))[0]["type"] == "error"
    history = chat_agent.load_history(service, chat_agent.user_key("owner"))
    answered = {m["tool_call_id"] for m in history if m["role"] == "tool"}
    calls = {c["id"] for m in history for c in m.get("tool_calls") or []}
    assert calls <= answered and service.calls == []


def test_grab_only_accepts_ids_from_this_conversation(service):
    """Absent, foreign and replaced references all expire without another lookup."""
    data = chat_agent._search_releases(service, chat_agent.SearchInput("Chrono Trigger", "snes"), "u")
    sid = data["search_id"]
    explain = chat_agent.ExplainInput(sid, "r02")
    row = chat_agent._explain_release(service, explain, "u")["release"]
    assert not row["accepted"] and "beta" in " ".join(row["reasons"]).lower()
    grab = chat_agent.GrabInput(sid, "r02")
    expired = chat_agent._resolve_choice(service, chat_agent.GrabInput("made-up", "r02"), "u")
    assert expired["status"] == "expired"
    assert chat_agent._resolve_choice(service, grab, "other") == expired
    assert chat_agent._explain_release(service, explain, "other") == expired
    assert len(service.terms) == 2 and not service.calls
    other = chat_agent._search_releases(service, chat_agent.SearchInput("Another Game", "snes"), "u")
    assert other["found"] == 2 and other["accepted"] == 0
    assert chat_agent._resolve_choice(service, grab, "u") == expired


def test_step_limit_bounds_the_loop(service, provider):
    configure(service, provider, max_steps=2)
    FakeProvider.script["/api/chat"] = [ollama_tool("health_check", {})]
    events = run(chat_agent.chat(service, "owner", "loop"))
    assert len(FakeProvider.seen) == 2 and "Stopped after 2 steps" in events[-2]["message"]
    assert "/srv/roms" not in json.dumps(events)


def test_token_budget_bounds_the_loop(service, provider):
    configure(service, provider, token_budget=1000)
    huge = ndjson({"message": {"tool_calls": [{"function": {"name": "health_check", "arguments": {}}}]},
                   "done": True, "prompt_eval_count": 5000, "eval_count": 1})
    FakeProvider.script["/api/chat"] = [huge]
    events = run(chat_agent.chat(service, "owner", "loop"))
    assert len(FakeProvider.seen) == 1 and "token budget" in events[-2]["message"]


def test_json_mode_fallback_for_models_without_tools(service, provider):
    configure(service, provider)
    FakeProvider.script["/api/chat"] = [
        (400, "application/json", json.dumps({"error": "qwen:0.5b does not support tools"}).encode()),
        ollama_text('{"tool": "health_check", "arguments": {}}'),
        ollama_text('```json\n{"answer": "Everything is healthy."}\n```')]
    events = run(chat_agent.chat(service, "owner", "health?"))
    assert [e["type"] for e in events] == ["notice", "tool_call", "tool_result", "text", "done"]
    assert events[3]["delta"] == "Everything is healthy."
    retry = FakeProvider.seen[1]["body"]
    assert "tools" not in retry and retry["format"] == "json"
    assert '"tool": "<name>"' in retry["messages"][0]["content"]
    assert FakeProvider.seen[2]["body"]["messages"][-1]["content"].startswith("Result of health_check:")


def test_forced_json_mode_and_text_tool_calls(service, provider):
    configure(service, provider, tool_mode="json")
    FakeProvider.script["/api/chat"] = [ollama_text("I'll just say hi.")]
    events = run(chat_agent.chat(service, "owner", "hi"))
    assert events[0] == {"type": "text", "delta": "I'll just say hi."}
    assert "tools" not in FakeProvider.seen[0]["body"]


def test_openai_stream_assembles_fragmented_tool_calls(service, provider):
    configure(service, provider, provider="openai", api_key=SECRET, base_url=provider + "/v1")
    FakeProvider.script["/v1/chat/completions"] = [
        sse({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "search_", "arguments": '{"game": "Chr'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "releases", "arguments": 'ono Trigger"}'}}]}}]}),
        sse({"choices": [{"delta": {"content": "Found it."}}]}, {"choices": [], "usage": {"total_tokens": 42}})]
    events = run(chat_agent.chat(service, "owner", "find"))
    assert events[0] == {"type": "tool_call", "id": "c1", "name": "search_releases", "arguments": {"game": "Chrono Trigger"}}
    second = FakeProvider.seen[1]
    assert second["headers"]["Authorization"] == f"Bearer {SECRET}"
    tool_msg = second["body"]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "c1"
    assert second["body"]["messages"][-2]["tool_calls"][0]["function"]["arguments"] == '{"game": "Chrono Trigger"}'
    assert events[-2] == {"type": "text", "delta": "Found it."}


def test_anthropic_stream_and_message_shape(service, provider):
    configure(service, provider, provider="anthropic", api_key=SECRET, model="claude-sonnet-5-5")
    FakeProvider.script["/v1/messages"] = [
        sse({"type": "message_start", "message": {"usage": {"input_tokens": 20}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "tu1", "name": "wanted_list"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"view": "wish'}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": 'list"}'}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "usage": {"output_tokens": 7}}),
        sse({"type": "content_block_start", "index": 0, "content_block": {"type": "text"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Your wishlist is empty."}})]
    events = run(chat_agent.chat(service, "owner", "wishlist?"))
    assert events[0]["arguments"] == {"view": "wishlist"}
    second = FakeProvider.seen[1]
    assert second["headers"]["x-api-key"] == SECRET and second["headers"]["anthropic-version"]
    body = second["body"]
    assert "ROMarr assistant" in body["system"] and body["messages"][0]["role"] == "user"
    assert body["messages"][-1]["content"][0]["type"] == "tool_result"
    assert body["messages"][-1]["content"][0]["tool_use_id"] == "tu1"
    assert body["tools"][0]["input_schema"]["type"] == "object"
    assert events[-2]["delta"] == "Your wishlist is empty."


def test_provider_errors_surface_without_the_key(service, provider):
    configure(service, provider, provider="openai", api_key=SECRET)
    FakeProvider.script["/chat/completions"] = [(500, "application/json",
                                                 json.dumps({"error": {"message": f"boom {SECRET}"}}).encode())]
    events = run(chat_agent.chat(service, "owner", "hi"))
    assert events[0]["type"] == "error" and "HTTP 500" in events[0]["message"]
    assert SECRET not in json.dumps(events)


def test_history_is_per_user_and_clearable(service, provider):
    configure(service, provider)
    FakeProvider.script["/api/chat"] = [ollama_text("hello")]
    run(chat_agent.chat(service, "owner", "one"))
    run(chat_agent.chat(service, "oidc:alice", "two"))
    assert chat_agent.view_history(service, "owner")["messages"][0]["content"] == "one"
    assert chat_agent.view_history(service, "oidc:alice")["messages"][0]["content"] == "two"
    chat_agent.clear_history(service, chat_agent.user_key("owner"))
    assert chat_agent.view_history(service, "owner")["messages"] == []
    assert chat_agent.view_history(service, "oidc:alice")["messages"]


def test_bad_tool_arguments_go_back_to_the_model(service, provider):
    configure(service, provider)
    FakeProvider.script["/api/chat"] = [ollama_tool("search_releases", {"title": "x"}), ollama_text("sorry")]
    events = run(chat_agent.chat(service, "owner", "x"))
    assert events[1]["ok"] is False and "unknown argument" in events[1]["result"]


def test_results_sent_to_providers_omit_paths_and_urls():
    cleaned = chat_agent._clean({"title": "See https://x.example/a?k=1", "where": "/mnt/roms/snes",
                                 "library_path": "C:\\roms", "nested": [{"apikey": "zzz", "ok": 1}]})
    assert cleaned == {"title": "See [URL omitted]", "where": "[path omitted]", "nested": [{"ok": 1}]}


# -- over HTTP -----------------------------------------------------------------

@pytest.fixture
def http(service):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield "http://127.0.0.1:" + str(httpd.server_port)
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("method,path", [("GET", "/api/v1/chat/config"), ("GET", "/api/v1/chat/history"),
                                         ("POST", "/api/v1/chat"), ("POST", "/api/v1/chat/confirm"),
                                         ("POST", "/api/v1/chat/config"), ("POST", "/api/v1/chat/models"),
                                         ("POST", "/api/v1/chat/test"), ("DELETE", "/api/v1/chat/history")])
def test_every_chat_route_requires_authentication(http, method, path):
    answer = requests.request(method, http + path, json={"message": "hi", "id": "x", "approve": True}, timeout=5)
    assert answer.status_code == 401


def test_chat_streams_ndjson_over_http(http, service, provider):
    configure(service, provider, api_key=SECRET)
    FakeProvider.script["/api/chat"] = [ollama_tool("search_releases", {"game": "Chrono Trigger"}),
                                        ollama_text("Done.")]
    headers = {"X-Api-Key": KEY}
    config = requests.get(http + "/api/v1/chat/config", headers=headers, timeout=5).json()
    assert config["api_key"] == chat_agent.MASK and SECRET not in json.dumps(config)
    with requests.post(http + "/api/v1/chat", json={"message": "find"}, headers=headers,
                       stream=True, timeout=10) as answer:
        assert answer.status_code == 200
        assert answer.headers["Content-Type"].startswith("application/x-ndjson")
        events = [json.loads(line) for line in answer.iter_lines() if line]
    assert [e["type"] for e in events] == ["tool_call", "tool_result", "text", "done"]
    history = requests.get(http + "/api/v1/chat/history", headers=headers, timeout=5).json()
    assert history["messages"][0] == {"role": "user", "content": "find"}
    assert requests.delete(http + "/api/v1/chat/history", headers=headers, timeout=5).json() == {"ok": True}
    bad = requests.post(http + "/api/v1/chat/confirm", json={"id": "x", "approve": "yes"}, headers=headers, timeout=5)
    assert bad.status_code == 400
    refused = requests.post(http + "/api/v1/chat/config", json={"max_steps": 0}, headers=headers, timeout=5)
    assert refused.status_code == 400


def test_only_server_approved_urls_are_used(http, service, provider, monkeypatch):
    """Require the exact approved URL for probes and existing saved settings."""
    configure(service, provider, provider="openai", api_key=SECRET)
    monkeypatch.setenv("ROMARR_CHAT_OPENAI_URLS", f"{provider}/v1")
    headers = {"X-Api-Key": KEY}
    for route in ("config", "models", "test"):
        response = requests.post(f"{http}/api/v1/chat/{route}", headers=headers,
                                 json={"base_url": provider, "enabled": True}, timeout=5)
        assert response.status_code == (400 if route == "config" else 200)
        assert "ROMARR_CHAT_OPENAI_URLS" in response.json()["error"]
    events = run(chat_agent.chat(service, "owner", "hello"))
    assert events[0]["type"] == "error" and "ROMARR_CHAT_OPENAI_URLS" in events[0]["message"]
    assert not FakeProvider.seen

    approved = provider + "/v1"
    FakeProvider.script["/v1/models"] = [(200, "application/json", b'{"data": [{"id": "m"}]}')]
    assert chat_agent.models(service, {"base_url": approved + "/"})["models"] == ["m"]
    assert FakeProvider.seen[-1]["path"] == "/v1/models"
    assert "Authorization" not in FakeProvider.seen[-1]["headers"]


def test_normalise_url_defaults():
    assert chat_providers.normalise_url("ollama", "") == "http://127.0.0.1:11434"
    assert chat_providers.normalise_url("anthropic", "https://api.anthropic.com/") == "https://api.anthropic.com"
    for provider, url in chat_providers.DEFAULT_URLS.items():
        assert chat_providers.approved_base_url(provider, "") == url


def test_expanded_tools_audit_plugins_clients_history_devices_and_confirmations(service):
    by_name = {t["name"]: t for t in chat_agent.tools()}
    for name in (
        "setup_audit", "list_plugins", "manage_plugin", "run_plugin_search",
        "list_clients_and_indexers", "enable_builtin_downloads", "run_task",
        "recent_history", "list_devices", "system_updates",
    ):
        assert name in by_name, name
    # Write actions must require explicit user confirmation
    for write_tool in ("manage_plugin", "enable_builtin_downloads", "run_task"):
        assert by_name[write_tool]["confirm"] == "write"
    ok, raw = chat_agent.execute(service, by_name["setup_audit"], {}, "owner")
    assert ok and "gaps" in json.loads(raw)
    ok, raw = chat_agent.execute(service, by_name["list_clients_and_indexers"], {}, "owner")
    assert ok and "clients" in json.loads(raw)
    ok, raw = chat_agent.execute(service, by_name["recent_history"], {"limit": 5}, "owner")
    assert ok and "items" in json.loads(raw)
    ok, raw = chat_agent.execute(service, by_name["list_devices"], {}, "owner")
    assert ok and "devices" in json.loads(raw)
    ok, raw = chat_agent.execute(service, by_name["list_plugins"], {"filter": "all", "limit": 5}, "owner")
    assert ok and "plugins" in json.loads(raw)
    # Re-enable a disabled client and verify reload_clients runs
    service.store.update_settings({"download_clients": [{"id": "d1", "type": "direct", "name": "Direct HTTP", "enable": False}]})
    reloaded = []
    service.reload_clients = lambda: reloaded.append(True)
    ok, raw = chat_agent.execute(service, by_name["enable_builtin_downloads"], {}, "owner")
    assert ok and json.loads(raw)["ok"] is True and reloaded == [True]
    assert any(c["id"] == "d1" and c["enable"] is True for c in service.store.settings["download_clients"])
    # Verify run_task passes task name as string
    ran = []
    service.run_command = lambda name: ran.append(name) or {"ok": True}
    ok, raw = chat_agent.execute(service, by_name["run_task"], {"task": "ImportCompleted"}, "owner")
    assert ok and ran == ["ImportCompleted"]
    # Reject invalid plugin slug in manage_plugin
    ok, raw = chat_agent.execute(service, by_name["manage_plugin"],
                                 {"slug": "../bad", "action": "install"}, "owner")
    assert ok is False and "error" in json.loads(raw)



def test_discord_chat_runs_plugin_search_but_never_write_tools(service, provider, monkeypatch):
    """The model can use enabled plugins but cannot even stage an app action."""
    from romarr import hub

    configure(service, provider)
    queried = []

    def search(query, **kwargs):
        """Return a plugin row with a private source URL."""
        queried.append((query, kwargs))
        return [{"title": "Example", "platform": "snes", "url": "https://example.test/private"}], ""

    monkeypatch.setattr(hub, "search", search)
    FakeProvider.script["/api/chat"] = [
        ollama_tool("run_plugin_search", {"slug": "homebrew", "query": "Example", "platform": "snes"}),
        ollama_tool("add_to_wanted", {"game": "Example", "platform": "snes"}),
        ollama_text("I found Example."),
    ]
    identity = "discord:100:600"
    events = run(chat_agent.discord_chat(service, identity, "Search a ROM Hub plugin"))
    assert queried == [("Example", {"platform": "snes", "limit": 15, "only": "homebrew"})]
    offered = {tool["function"]["name"] for tool in FakeProvider.seen[0]["body"]["tools"]}
    assert "run_plugin_search" in offered and "add_to_wanted" not in offered
    results = [event for event in events if event["type"] == "tool_result"]
    assert "Example" in results[0]["result"] and "example.test" not in results[0]["result"]
    assert not results[1]["ok"] and "unknown tool" in results[1]["result"]
    assert all(event["type"] != "confirm" for event in events)
    assert not service.calls
    assert chat_agent.load_history(service, chat_agent.user_key(identity))
    assert not chat_agent.load_history(service, chat_agent.user_key("owner"))



def test_tracked_turn_ids_are_saved_not_forwarded_and_busy_retry_is_unaccepted(service, provider):
    configure(service, provider)
    FakeProvider.script["/api/chat"] = [ollama_text("hi")]
    user = chat_agent.user_key("owner")
    events = run(chat_agent.chat(service, "owner", "same prompt", track_turn=True))
    assert events[0]["type"] == "turn"
    turn_id = events[0]["id"]
    assert chat_agent.load_history(service, user)[0]["turn_id"] == turn_id
    assert turn_id not in json.dumps(FakeProvider.seen[0]["body"])
    assert "turn_id" not in json.dumps(chat_agent._wire(chat_agent.load_history(service, user), True))
    active = chat_agent.chat(service, "owner", "other", track_turn=True)
    assert next(active)["type"] == "turn"
    rejected = run(chat_agent.chat(service, "owner", "same prompt", track_turn=True))
    active.close()
    assert [event["type"] for event in rejected] == ["error"]
    assert [row["turn_id"] for row in chat_agent.load_history(service, user)
            if row["role"] == "user" and row["content"] == "same prompt"] == [turn_id]


def release_call(service, name, args, user="u"):
    """Dispatch a proposed call through the real registry and decode the returned evidence."""
    defs = {t["name"]: t for t in chat_agent.tools()}
    calls = [{"name": name, "id": "call", "arguments": args}]
    events = run(chat_agent._run_calls(service, user, calls, defs, []))
    assert [e["type"] for e in events] == ["tool_call", "tool_result"]
    text = events[1]["result"]
    assert len(text) <= chat_agent.MAX_RESULT_CHARS
    return json.loads(text)


QUEST = {"game": "Example Quest", "platform": "wiiu"}
BUNDLE = {"region": "usa", "parts": ["base", "update"]}


def test_retained_evidence_is_deterministic_before_generation(service, monkeypatch):
    """Compare facts and emitted records, resolving ephemeral handles back to targets."""
    monkeypatch.setattr(chat_releases, "now_iso", lambda: "2026-01-01T00:00:00Z")

    def observe(user, source):
        """Use the original two query legs, never replace or stub the scorer."""
        service.terms.clear()
        service.rows = source
        first = release_call(service, "search_releases", QUEST, user)
        active = chat_agent._conversation(service, user).active
        sid = first["search_id"]
        assert sid == active.search_id and first["view_id"] == active.view_id
        assert first["shown"] == 10 and first["retained"] == first["found"] == 40
        assert all(r["parts"] == ["base"] for r in first["releases"])
        assert first["omitted"] == 30 and first["accepted"] == 39
        assert sum(g["count"] for g in first["groups"]) == 40
        assert first["groups"][0]["example"] == first["automatic_pick"]
        assert active.pool["r27"][0].download_url.endswith("/26")
        assert tuple(r["label"] for r in first["releases"]) == active.displayed
        initial = active.summary(service)
        first["view_id"] = [active.pool[label][0].download_url for label in active.displayed]
        first["search_id"] = {r.label: r.scored.release.download_url for r in initial.rows}

        data = release_call(service, "refine_releases", dict(search_id=sid, **BUNDLE), user)
        refined = chat_agent._conversation(service, user).active
        assert data["search_id"] == refined.search_id == sid
        assert not data["pick_matches"] and data["pick_scope"] == "retained"
        assert data["automatic_pick"] == first["automatic_pick"]
        assert data["matched"] == data["eligible"] == data["shown"] + data["omitted"]
        if data["eligible"]:
            assert data["view_id"] == refined.view_id and refined.displayed == ("r27",)
            assert refined.pool["r27"][0] is active.pool["r27"][0]
            assert data["releases"][0]["versions"] == ["v16"]
            data["view_id"] = [refined.pool[label][0].download_url for label in refined.displayed]
        else:
            assert "view_id" not in data and not data["releases"]
        data["search_id"] = first["search_id"]
        filtered = refined.summary(service)
        assert [r.label for r in filtered.matches] == [r["label"] for r in data["releases"]]
        assert sorted(service.terms) == ["Example Quest", "Example Quest Nintendo Wii U"]
        return (initial, filtered), first, data

    a = observe("one", example_quest_rows())
    assert a[2]["eligible"] == 1
    assert observe("again", example_quest_rows()) == a
    assert observe("reverse", example_quest_rows()[::-1]) == a
    changed = observe("europe", example_quest_rows(bundle_region="Europe"))
    assert changed[2]["eligible"] == 0
    assert not service.calls and not service.store.wanted and not service.store.queue


def test_local_refinement_recovers_updates_and_respects_current_wanted(service):
    """No US bundle, even though a base-only release can start staged acquisition."""
    service.rows = european_packs()
    first = release_call(service, "search_releases", QUEST)
    sid = first["search_id"]
    zero = release_call(service, "refine_releases", dict(search_id=sid, **BUNDLE))
    assert zero["matched"] == zero["eligible"] == 0 and not zero["pick_matches"]
    assert zero["evidence"] == "partial" and zero["coverage"][0]["internal"] == "unknown"
    groups = {tuple(g["parts"]): g for g in zero["groups"]}
    usa, bundle, updates = groups[("base",)], groups[("base", "update")], groups[("update",)]
    assert usa["regions"] == ["usa"] and usa["parts_basis"] == {"inferred": 2}
    assert usa["size_bytes"] == [27 * 2**20, 16 * 2**30]
    assert bundle["regions"] == ["europe"] and bundle["versions"] == ["v16"]
    assert updates["count"] == 2 and updates["unknown_sizes"] == 1
    assert updates["versions"] == ["v2", "v1.0.0"] and updates["qualifiers"] == ["FIX"]
    assert updates["size_bytes"] == [2**30, 2**30] and updates["refusals"]
    staged = release_call(service, "refine_releases", dict(search_id=sid, mode="any_requested"))
    assert staged["eligible"] == 2 and all(r["missing"] == ["update"] for r in staged["releases"])
    update = release_call(service, "refine_releases", dict(search_id=sid, region="any", parts=["update"]))
    assert update["eligible"] == 3 and update["filters"]["mode"] == "any_requested"
    fix = next(r for r in update["releases"] if r["label"] == updates["example"])
    assert fix["qualifiers"] == ["FIX"] and fix["versions"] == ["v2"] and fix["size_bytes"] is None
    assert not service.store.wanted and not service.store.queue
    service.store.want("Example Quest", "wiiu", parts=["update"])
    service.block(service.rows[-1])
    default = release_call(service, "refine_releases", dict(search_id=sid, parts=[]))
    assert default["requested_parts"] == {"wiiu": ["update"]}
    assert default["matched"] == 5 and default["eligible"] == 2
    blocked = next(r for r in default["releases"] if r["label"] == fix["label"])
    assert not blocked["accepted"] and "block" in blocked["reasons"][0].lower()
    assert len(service.terms) == 2 and not service.calls


def test_evidence_groups_overlapping_and_unknown_regions(service):
    """All groups partition observations. Region totals can overlap."""
    service.rows = [replace(row, title=f"Example Quest {tag} WiiU + Update")
                    for row, tag in zip(european_packs(),
                                        ("(USA)", "(USA, Europe)", "NTSC", "(En,Fr,De)", "(Japan)"))]
    first = release_call(service, "search_releases", QUEST)
    data = release_call(service, "refine_releases", dict(search_id=first["search_id"], **BUNDLE))
    assert data["region_totals"] == {"usa": 2, "europe": 1, "japan": 1}
    assert data["matched"] == 2 and data["unresolved"] == 2
    assert sorted(g["region_basis"].popitem()[0] for g in data["groups"]) == [
        "ambiguous", "tag", "tag", "tag", "unknown"]


@pytest.mark.parametrize("ids, matched, evidence", [
    ("[0005000012345678][0005000E12345678]", 1, "complete"),
    ("[0005000C12345678][0005000C87654321]", 0, "partial"),
])
def test_bundle_words_must_agree_with_all_id_roles(service, ids, matched, evidence):
    """Compatible IDs corroborate an explicit bundle. Contradictions qualify the zero."""
    bundle = example_quest_rows()[26]
    service.rows = [replace(bundle, title=f"{bundle.title} {ids}")]
    service.indexers = [SimpleNamespace(name="Direct", search=service.prowlarr.search)]
    service.prowlarr = Prowlarr(ProwlarrConfig("", ""))
    first = release_call(service, "search_releases", QUEST)
    row = first["releases"][0]
    assert row["multiple_ids"] and row["word_parts"] == ["base", "update"]
    assert row["id_parts"] == (["base", "update"] if matched else ["dlc"])
    refined = release_call(service, "refine_releases", dict(search_id=first["search_id"], **BUNDLE))
    assert refined["matched"] == matched and refined["evidence"] == evidence
    assert refined["unresolved"] == 1 - matched


@pytest.mark.parametrize("platform", ["snes", ""])
def test_unsupported_filter_keeps_the_previous_search_and_list(service, platform):
    """Unsupported package filters cannot invalidate an ordinary cartridge search."""
    query = dict(game="Chrono Trigger", platform=platform)
    first = release_call(service, "search_releases", query)
    sid = first["search_id"]
    unsupported = release_call(service, "refine_releases", dict(search_id=sid, **BUNDLE))
    assert unsupported["status"] == "unsupported" and unsupported["unsupported_parts"] == 2
    repeat = release_call(service, "search_releases", query)
    assert repeat["view_id"] == first["view_id"] and repeat["filters"] == first["filters"]
    explanation = release_call(service, "explain_release", dict(search_id=sid, label="r01"))
    assert explanation["status"] == "ok"
    usa = release_call(service, "refine_releases", dict(search_id=sid, region="usa"))
    assert usa["status"] == "ok" and usa["matched"] == 1
    assert len(service.terms) == (2 if platform else 1)


def test_change_list_size_by_refining_a_repeat(service):
    """Only refinement changes the active display limit and ordinal order."""
    service.rows = example_quest_rows()
    first = release_call(service, "search_releases", QUEST)
    repeat = release_call(service, "search_releases", dict(QUEST, limit=25))
    assert repeat["view_id"] == first["view_id"] and len(repeat["displayed"]) == 10
    more = release_call(service, "refine_releases", dict(search_id=first["search_id"], limit=25))
    assert 10 < more["shown"] <= 25 and more["view_id"] != first["view_id"]
    assert more["releases"][:10] == first["releases"] and len(service.terms) == 2


def test_empty_primary_and_failed_other_reach_both_provider_formats(service):
    """Do not collapse an outage or opaque internal coverage into a confident zero."""
    service.prowlarr = Prowlarr(ProwlarrConfig("https://example.invalid", "unused"))
    service.prowlarr._privacy = {}

    def rows(term, codes, limit):
        """Serve zero on the primary query, then fail the optional category."""
        if codes == SEARCH_CATEGORIES:
            return []
        raise TimeoutError("secret timeout")

    service.prowlarr._search_rows = rows
    data = release_call(service, "search_releases", QUEST)
    assert data["found"] == 0 and data["status"] == "ok" and data["evidence"] == "partial"
    assert [(q["category"], q["status"], q["required"], q["count"]) for q in data["coverage"]] == [
        ("games", "success", True, 0), ("other", "failed", False, None)] * 2
    assert "secret" not in str(data)
    content = chat_releases.encode(data)
    history = [{"role": "tool", "name": "search_releases", "tool_call_id": "t", "content": content}]
    assert json.loads(chat_agent._wire(history, False)[0]["content"]) == data
    assert json.loads(chat_agent._wire(history, True)[0]["content"].split(": ", 1)[1]) == data
    service.prowlarr._search_rows = lambda *args: None
    ambiguous = release_call(service, "search_releases", {"game": "Another game"})
    assert ambiguous["status"] == "failed" and ambiguous["game"] == "Another game"
    assert ambiguous["coverage"][0]["status"] == "unknown" and "search_id" not in ambiguous
    assert chat_agent._conversation(service, "u").active.search_id == data["search_id"]


def test_many_direct_sources_preserve_each_query_and_a_selectable_result(service):
    """Coverage fits alongside a release without dropping per-source outcomes."""
    service.prowlarr = Prowlarr(ProwlarrConfig("", ""))
    game = "The Legend of Zelda Breath of the Wild"
    row = replace(example_quest_rows()[0], title=f"{game} (USA) WiiU")
    service.indexers = [SimpleNamespace(name=f"Source {i}", search=lambda term: [row]) for i in range(20)]
    data = release_call(service, "search_releases", dict(game=game, platform="wiiu"))
    assert data["shown"] == 1 and data["releases"][0]["grabbable"]
    assert [(q["source"], q["term"], q["status"], q["count"]) for q in data["coverage"]] == [
        (source.name, term, "success", 1)
        for term in (game, f"{game} Nintendo Wii U") for source in service.indexers]


def test_retention_clipping_and_unqualified_zero(service):
    """A scoped known empty is distinct from refusal, clipping and a capped source."""
    service.prowlarr = Prowlarr(ProwlarrConfig("", ""))
    service.indexers = [SimpleNamespace(name="Example", search=lambda term: service.rows)]
    service.rows = []
    empty = release_call(service, "search_releases", QUEST)
    assert empty["found"] == 0 and empty["evidence"] == "complete"
    assert empty["requested_parts"] == {"wiiu": ["base"]}
    original = example_quest_rows()[0]
    service.rows = [replace(original, download_url=str(i)) for i in range(205)]
    clipped = release_call(service, "search_releases", dict(QUEST, limit=25), "other")
    assert clipped["clipped"] and clipped["retained"] == 200 and clipped["found"] == 205
    assert clipped["coverage"][0]["capped"] and clipped["evidence"] == "partial"
    assert clipped["truncated"] and clipped["shown"] + clipped["omitted"] == clipped["matched"] == 200
    assert 0 < clipped["shown"] < 25
    assert [r["label"] for r in clipped["releases"]] == [f"r{i:02}" for i in range(1, clipped["shown"] + 1)]


@pytest.mark.parametrize("mode", ["native", "json"])
def test_same_typed_release_contract_across_turns(service, provider, monkeypatch, mode):
    """Send matching proposals through the provider loop and observe real typed dispatch."""
    configure(service, provider, tool_mode=mode)
    service.rows = example_quest_rows()
    seen = []
    original = chat_agent._refine_releases

    def refine(svc, args, user):
        """Observe the type that the registered handler receives."""
        seen.append(args)
        return original(svc, args, user)

    def turn(name, args):
        """Ask one question, then read the model's actual follow-up request."""
        proposal = (ollama_tool(name, args) if mode == "native"
                    else ollama_text(json.dumps({"tool": name, "arguments": args})))
        FakeProvider.script["/api/chat"] = [proposal, ollama_text('{"answer":"Done"}')]
        events = run(chat_agent.chat(service, "owner", "Follow up"))
        text = next(e["result"] for e in events if e["type"] == "tool_result")
        wire = FakeProvider.seen[-1]["body"]["messages"][-1]["content"]
        assert wire == (text if mode == "native" else f"Result of {name}: {text}")
        return json.loads(text)

    monkeypatch.setattr(chat_agent, "_refine_releases", refine)
    data = turn("search_releases", dict(QUEST, limit="25"))
    assert data["truncated"] and data["coverage"] and len(data["releases"]) == data["shown"]
    spec = next(t for t in chat_agent.tools() if t["name"] == "refine_releases")
    grab = next(t for t in chat_agent.tools() if t["name"] == "grab_release")
    request = FakeProvider.seen[0]["body"]
    if mode == "native":
        native = next(t["function"] for t in request["tools"] if t["function"]["name"] == spec["name"])
        assert native["parameters"] == spec["parameters"]
        selection = next(t["function"] for t in request["tools"] if t["function"]["name"] == grab["name"])
        assert selection["parameters"]["type"] == "object" and "oneOf" not in selection["parameters"]
        assert selection["description"] == grab["description"]
    else:
        assert json.dumps(spec["parameters"], separators=(",", ":")) in request["messages"][0]["content"]
        assert grab["description"] in request["messages"][0]["content"]
    sid = data["search_id"]
    refined = turn("refine_releases", dict(search_id=sid, **BUNDLE))
    assert seen == [chat_agent.RefineInput(sid, **BUNDLE)]
    for action, args in [("search_releases", {"game": "  EXAMPLE  quest  USA Update WiiU "}),
                         ("explain_search", {"game": "Example Quest USA Update WiiU", "platform": "Wii U"})]:
        repeat = turn(action, args)
        assert repeat["reused"] and repeat["search_id"] == sid and repeat["view_id"] == refined["view_id"]
        assert repeat["filters"] == refined["filters"] and repeat["displayed"] == ["r27"]
        assert repeat["automatic_pick"] and any(g.get("refusals") for g in repeat["groups"])
        if action == "explain_search":
            pick = repeat["pick_details"]
            assert pick["label"] == repeat["automatic_pick"] == "r26" and not repeat["pick_matches"]
            assert pick["title"] == service.rows[25].title and pick["missing"] == ["update"]
            assert pick["reasons"] and "example.invalid" not in str(pick)
    assert len(service.terms) == 2 and not service.calls


@pytest.mark.parametrize("name,args", [
    ("search_releases", {"game": "Example", "limit": value}) for value in (0, 26, True, 1.5, "bad")
] + [
    ("search_releases", {"game": "Example", "refresh": True}),
    ("search_releases", {"game": "Example", "user": SECRET}),
    ("refine_releases", []), ("refine_releases", None), ("refine_releases", {"search_id": 42}),
    ("refine_releases", {"search_id": "sid", "region": "USA"}),
    ("refine_releases", {"search_id": "sid", "mode": "all_in_one "}),
    ("refine_releases", {"search_id": "sid", "parts": "update"}),
    ("refine_releases", {"search_id": "sid", "parts": ["update", "update"]}),
    ("refine_releases", {"search_id": "sid", "parts": [SECRET]}),
    ("refine_releases", {"search_id": "sid", "parts": ["base", "update", "dlc", {}]}),
    ("explain_release", {"search_id": "sid", "label": 1}),
    ("grab_release", {"search_id": "sid", "label": "r01", "view_id": "v", "ordinal": 2}),
    ("grab_release", {"search_id": "sid", "ordinal": 2}),
    ("grab_release", {"search_id": "sid", "view_id": "v"}),
    ("grab_release", {"search_id": "sid", "label": "r01", "platform": "snes"}),
    ("grab_release", {"search_id": "sid", "label": "r01", "download_url": SECRET}),
])
def test_invalid_release_arguments_never_dispatch(service, name, args):
    """Preserve malformed values until validation and never echo them back."""
    raw = json.dumps({"tool": name, "arguments": args})
    kind, name, parsed = chat_agent._parse_json_reply(raw, {name})
    assert kind == "tool" and parsed == args
    result = release_call(service, name, parsed)
    assert result["status"] == "invalid" and len(result["error"]) < 300 and SECRET not in str(result)
    assert not service.calls and not service.terms and not chat_agent._conversation(service, "u").pending


def test_no_refinement_without_search_permission(service, provider):
    """Tool restrictions apply to refinement even when a model proposes it directly."""
    configure(service, provider)
    FakeProvider.script["/api/chat"] = [ollama_tool("refine_releases", {"search_id": "x"}), ollama_text("ok")]
    events = run(chat_agent.chat(service, "owner", "refine", allowed_tools={"refine_releases", "health_check"}))
    assert [t["function"]["name"] for t in FakeProvider.seen[0]["body"]["tools"]] == ["health_check"]
    assert json.loads(events[1]["result"])["status"] == "denied" and not service.terms


def test_scope_changes_and_unresolved_platform(service):
    """Explicit release qualifiers preserve the view and unresolved platforms leave it intact."""
    data = release_call(service, "search_releases", QUEST)
    for suffix in (" (U) base game Nintendo Wii U", " United States ADD-ON WiiU", " title update Wii.U",
                   " Update", " Update USA WiiU", " USA Update DLC WiiU", " DLC", " Base Game",
                   " (World)", " [U]", " Update (World)", " Update (USA) WiiU", " (USA) (Europe)", " (EU)"):
        same = release_call(service, "explain_search", {"game": "Example Quest" + suffix})
        assert same["reused"] and same["search_id"] == data["search_id"] and same["view_id"] == data["view_id"]
    invalid = release_call(service, "search_releases", dict(QUEST, platform="unresolved"))
    assert invalid["status"] == "invalid" and len(service.terms) == 2
    assert chat_agent._conversation(service, "u").active.search_id == data["search_id"]


@pytest.mark.parametrize("tool", ["search_releases", "explain_search"])
@pytest.mark.parametrize("game, proposed, platform", [
    ("Example Quest", "Example Quest II", "wiiu"),
    ("Example Quest", "Example Quest Origins", "wiiu"),
    ("Example Quest", "Example Quest Deluxe Edition", "wiiu"),
    ("Example Quest", "Example Quest U", "wiiu"),
    ("Monster Hunter", "Monster Hunter World", "ps4"),
    ("Monster Hunter", "Monster Hunter World Update", "ps4"),
    ("Captain", "Captain America", "snes"),
    ("Daytona", "Daytona USA", "saturn"),
    ("Ticket to Ride", "Ticket to Ride Europe", "win"),
    ("Ticket to Ride", "Ticket to Ride Europe Update", "win"),
    ("Mario Kart", "Mario Kart DS (USA)", "nds"),
    ("Super Smash Bros", "Super Smash Bros Wii U Update", "wiiu"),
    ("Super Mario", "Super Mario World", ""),
    ("Pumpkin", "Pumpkin Patch", "win"),
    ("Pumpkin", "Pumpkin Patch (USA)", "win"),
    ("Age of Empires II", "Age of Empires II (DE)", "win"),
    ("Example Quest", "Example Quest Update Switch (USA) 2", "switch-2"),
    ("Example Quest", "Example Quest Base (USA) Game", "wiiu"),
    ("Example Quest", "Example Quest Update 追加 WiiU", "wiiu"),
    ("Example Quest", "Example Quest United States ADD-ON", "wiiu"),
    ("Example Quest", "Quest USA Update DLC WiiU", "wiiu"),
])
def test_title_words_start_a_new_search_and_expire_old_choices(service, tool, game, proposed, platform):
    """A title extension can look like a release tag. Both tools must change scope."""
    first = release_call(service, "search_releases", dict(game=game, platform=platform))
    service.terms.clear()
    other = release_call(service, tool, dict(game=proposed, platform=platform))
    assert other["game"] == proposed and other["search_id"] != first["search_id"]
    assert proposed in service.terms and len(service.terms) == (2 if platform else 1)
    old = dict(search_id=first["search_id"], view_id=first["view_id"], ordinal=1)
    assert release_call(service, "grab_release", old)["status"] == "expired"
    assert not service.calls


def test_selection_uses_original_observations_even_after_reordering(service):
    """Labels and last-list positions survive policy changes and Interactive Search eviction."""
    original = example_quest_rows()[0]
    service.rows = [original, replace(original, size=original.size + 39, download_url="other"),
                    replace(original, download_url="third"), replace(original, download_url=""),
                    replace(original, download_url="manual", torrent_file_path="Manuals/private.pdf")]
    first = release_call(service, "search_releases", QUEST)
    sid = first["search_id"]
    active = chat_agent._conversation(service, "u").active
    known = [(label, r) for label, (r, _) in active.pool.items() if r in service.rows[:3]]
    for label, target in known:
        choice = chat_agent._resolve_choice(service, chat_agent.GrabInput(sid, label), "u")
        assert choice.release is target and f"{target.size:,} bytes" in choice.preview
    for label, (row, _) in active.pool.items():
        if not row.download_url or row.torrent_file_path:
            assert release_call(service, "grab_release", dict(search_id=sid, label=label))["status"] == "denied"
    service.block(original)
    view = release_call(service, "refine_releases", dict(search_id=sid, region="usa"))
    assert view["releases"][0]["label"] != first["releases"][0]["label"]
    for i in range(service.CANDIDATE_SEARCHES + 1):
        service.candidates(f"Another game {i}", "wiiu")
    release_call(service, "explain_release", dict(search_id=sid, label=known[0][0]))
    old = dict(search_id=sid, view_id=first["view_id"], ordinal=1)
    assert release_call(service, "grab_release", old)["status"] == "expired"
    for ordinal, row in enumerate(view["releases"], 1):
        position = chat_agent.GrabInput(sid, view_id=view["view_id"], ordinal=ordinal)
        choice = chat_agent._resolve_choice(service, position, "u")
        if row["grabbable"]:
            assert choice.release is active.pool[row["label"]][0]
        else:
            assert choice["status"] == "denied"
    assert not service.calls


def test_slashes_in_titles_and_tags_survive_projection_and_preview(service):
    """Redaction must leave the two prospective releases distinguishable on the card."""
    titles = ["Final.Fantasy.X/X-2.HD.Remaster.USA.PS4-DUPLEX",
              "Final.Fantasy.X/X-2.HD.Remaster.USA.REPACK.PS4-GROUP"]
    service.rows = [replace(row, title=title) for row, title in zip(example_quest_rows(), titles)]
    query = dict(game="Final Fantasy X/X-2 HD Remaster", platform="ps4")
    data = release_call(service, "search_releases", query)
    assert {r["title"] for r in data["releases"]} == set(titles)
    for row in data["releases"]:
        args = chat_agent.GrabInput(data["search_id"], row["label"])
        choice = chat_agent._resolve_choice(service, args, "u")
        assert row["title"] in choice.preview and row["title"] == choice.release.title
        if row["title"] == titles[1]:
            assert row["qualifiers"] == ["REPACK"]
    for text in ("Example Quest [En/Fr/De] (USA) WiiU + Update v16", "Example Quest USA/EUR/JPN",
                 "Atelier Ryza 1/2/3", "Kingdom.Hearts.358/2.Days.USA.NDS-VENOM", "Update v1/v1.2"):
        assert chat_releases.safe_text(text) == text
    assert chat_releases.safe_text("Pokemon Red/Blue.gb", game="Pokemon Red/Blue") == "Pokemon Red/Blue.gb"


def test_bounded_allowlist_and_no_new_ordinal_on_overflow(service):
    """Secrets, markup and paths cannot cross the release boundary or break JSON."""
    service.rows = [replace(example_quest_rows()[0], title="Example Quest <i> USA WiiU https://user:key@host/leak",
                            indexer="Source apikey=leak", mirrors=("https://mirror/leak",),
                            info_url="https://leak", torrent_file_path="hidden/leak", platform_hint="wiiu")]
    data = release_call(service, "search_releases", QUEST)
    text = chat_releases.encode(data)
    assert "leak" not in text and "<i>" not in text and "download_url" not in text
    for path in ("../private", "temp/private/game", "folder/private.rom", r"folder\private.rom",
                 "/home/private/secret folder", ".config/private.rom", "folder//private.rom"):
        assert chat_releases.safe_text("Example Quest " + path) == "Example Quest [path omitted]"
    assert data["releases"][0]["source_platform"] == "wiiu"
    active = chat_agent._conversation(service, "u").active
    summary = active.summary(service)
    empty = active.view(summary, len(chat_releases.encode(active.header(summary))) + 150)
    assert empty["shown"] == 0 and empty["truncated"] and empty["omitted"] == 1
    assert "view_id" not in empty and active.view_id == data["view_id"]
    assert active.view(summary, 200)["status"] == "failed"
    inconsistent = replace(summary, rows=[])
    assert active.view(inconsistent, 6000)["status"] == "failed"
    duplicate = replace(summary, matches=summary.matches * 2)
    assert active.view(duplicate, 6000)["status"] == "failed"


def stage_release(service, name="owner"):
    """Ask for a preview of the first retained release with a scripted provider."""
    user = chat_agent.user_key(name)
    first = release_call(service, "search_releases", QUEST, user)
    args = {"search_id": first["search_id"], "label": "r01"}
    FakeProvider.script["/api/chat"] = [ollama_tool("grab_release", args)]
    events = run(chat_agent.chat(service, name, "Preview this release"))
    return next(e for e in events if e["type"] == "confirm")


def test_busy_confirmation_preserves_one_claim_and_original_release(service, provider):
    """A busy response, foreign user and reload all leave the same preview available."""
    configure(service, provider)
    service.rows = example_quest_rows()
    client = FakeClient()
    client.protocol = "usenet"
    service.clients = [client]
    del service.grab  # Exercise ROMarr.grab, including the real handoff to our fake client.
    card = stage_release(service)
    for fact in ("r01", service.rows[0].title, "wiiu", "usa", "base", "12,884,901,888 bytes",
                 "usenet", "Example", "observed", "monitored Wanted"):
        assert fact in card["summary"]
    pid = card["id"]
    assert run(chat_agent.confirm(service, "other", pid, True))[0]["type"] == "error"
    holding = chat_agent.confirm(service, "owner", "absent", True)
    assert next(holding)["type"] == "error"
    assert run(chat_agent.confirm(service, "owner", pid, True))[0]["code"] == "busy"
    holding.close()
    assert chat_agent.view_history(service, "owner")["pending"] == [card]
    assert not client.added
    events = run(chat_agent.confirm(service, "owner", pid, True))
    assert json.loads(events[1]["result"])["status"] == "submitted"
    assert "queue" in events[2]["delta"] and len(FakeProvider.seen) == 1
    assert run(chat_agent.confirm(service, "owner", pid, True))[0]["type"] == "error"
    assert client.added == [service.rows[0].download_url]
    assert service.store.history()[0]["detail"] == "chosen by hand"


def test_unconfirmed_submission_and_expired_preview_never_retry(service, provider):
    """Check expiry both before claim and after an interrupted response."""
    configure(service, provider)
    service.rows = example_quest_rows()
    user = chat_agent.user_key("owner")
    state = chat_agent._conversation(service, user)
    card = stage_release(service)
    state.pending["created"] -= chat_agent.CONFIRM_SECONDS + 1
    assert not chat_agent.view_history(service, "owner")["pending"]
    assert run(chat_agent.confirm(service, "owner", card["id"], True))[0]["type"] == "error"
    card = stage_release(service)
    pending = state.pending
    approval = chat_agent.confirm(service, "owner", card["id"], True)
    assert next(approval)["type"] == "tool_call"
    pending["created"] -= chat_agent.CONFIRM_SECONDS + 1
    assert json.loads(next(approval)["result"])["status"] == "expired"
    approval.close()
    assert not service.calls
    card = stage_release(service)
    service.grab = lambda *a, **kw: service.calls.append((a, kw)) or {"ok": False, "error": SECRET}
    events = run(chat_agent.confirm(service, "owner", card["id"], True))
    assert service.calls == [((service.rows[0], "Example Quest", "wiiu"), {"manual": True})]
    assert json.loads(events[1]["result"])["status"] == "failed"
    assert "unconfirmed" in events[2]["delta"] and "queue" in events[2]["delta"]
    assert SECRET not in str(events) and len(FakeProvider.seen) == 3

    def interrupted(*args, **kw):
        """A lost acknowledgment cannot tell us whether the client accepted the request."""
        service.calls.append((args, kw))
        raise TimeoutError(SECRET)

    service.grab = interrupted
    card = stage_release(service)
    events = run(chat_agent.confirm(service, "owner", card["id"], True))
    assert json.loads(events[1]["result"])["status"] == "unconfirmed"
    assert "queue" in events[2]["delta"] and SECRET not in str(events)
    assert len(service.calls) == 2 and len(FakeProvider.seen) == 4


def test_only_web_can_refresh_and_failed_refresh_is_read_only(service, http, provider):
    """A refresh replaces all handles, preserves filters, and never asks the model."""
    configure(service, provider)
    user = chat_agent.user_key("owner")

    def send(text):
        """Exercise the real authenticated HTTP route and stream."""
        response = requests.post(http + "/api/v1/chat", json={"message": text},
                                 headers={"X-Api-Key": KEY}, timeout=5)
        return [json.loads(line) for line in response.iter_lines()]

    assert "no active search" in send("/refresh")[0]["delta"]
    service.rows = example_quest_rows()
    card = stage_release(service)
    old = card["arguments"]
    before = release_call(service, "refine_releases", {"search_id": old["search_id"], "region": "usa"}, user)
    for entry in (chat_agent.discord_chat, chat_agent.public_help_chat, chat_agent.chat):
        assert "only available in web" in run(entry(service, "another", "/refresh"))[0]["delta"]
    assert "without surrounding whitespace" in send(" /refresh ")[0]["delta"]
    assert len(service.terms) == 2
    service.rows = european_packs()
    events = send("/refresh")
    assert [e["type"] for e in events] == ["tool_call", "tool_result", "text", "done"]
    new = json.loads(events[1]["result"])
    assert new["search_id"] != before["search_id"] and new["view_id"] != before["view_id"]
    assert new["filters"] == before["filters"] and new["shown"] == 2 and len(service.terms) == 4
    assert release_call(service, "grab_release", old, user)["status"] == "expired"
    position = chat_agent.GrabInput(new["search_id"], view_id=new["view_id"], ordinal=2)
    assert chat_agent._resolve_choice(service, position, user).release is service.rows[0]
    assert run(chat_agent.confirm(service, "owner", card["id"], True))[0]["type"] == "error"
    history = chat_agent.view_history(service, "owner")
    assert history["messages"][-4]["content"] == "/refresh" and history["messages"][-1]["content"] == events[2]["delta"]

    def partial(term):
        """A failed required leg cannot be rescued by the other leg's matches."""
        if term == "Example Quest":
            raise TimeoutError(SECRET)
        return service.rows

    service.prowlarr.search = partial
    failed = json.loads(send("/refresh")[1]["result"])
    assert failed["status"] == "failed" and failed["evidence"] == "stale" and SECRET not in str(failed)
    assert failed["coverage"] == new["coverage"] and failed["failed_refresh"][0]["status"] == "failed"
    assert chat_agent._resolve_choice(service, position, user)["status"] == "denied"
    read = release_call(service, "explain_release", dict(search_id=new["search_id"], label="r01"), user)
    assert read["evidence"] == "stale" and read["warning"] and not read["release"]["grabbable"]
    service.prowlarr.search = lambda term: [replace(service.rows[0], title="Other game (USA) WiiU")]
    refused = json.loads(send("/refresh")[1]["result"])
    assert refused["accepted"] == 0 and refused["found"] == 1 and refused["search_id"] != new["search_id"]
    assert len(FakeProvider.seen) == 1 and not service.calls


def test_clear_invalidates_suspended_retrieval_and_final_save(service, provider):
    """Clear while the provider, a query, or a confirmation still owns the turn."""
    configure(service, provider)
    service.rows = example_quest_rows()
    user = chat_agent.user_key("owner")
    card = stage_release(service)
    turn = chat_agent.confirm(service, "owner", card["id"], True)
    assert next(turn)["type"] == "tool_call"
    chat_agent.clear_history(service, user)
    run(turn)
    assert not service.calls and not chat_agent.view_history(service, "owner")["messages"]
    entered, resume = threading.Event(), threading.Event()

    def search(term):
        """Keep a real source in flight until the clear has completed."""
        entered.set()
        assert resume.wait(5)
        return service.rows

    service.prowlarr.search = search
    FakeProvider.script["/api/chat"] = [ollama_tool("search_releases", QUEST), ollama_text("later")]
    events = []
    worker = threading.Thread(target=events.extend, args=(chat_agent.chat(service, "owner", "search"),))
    worker.start()
    try:
        assert entered.wait(5)
        busy = run(chat_agent.chat(service, "owner", "/refresh", web_refresh=True))
        assert busy[0]["code"] == "busy"
        chat_agent.clear_history(service, user)
    finally:
        resume.set()
        worker.join(5)
    assert not worker.is_alive() and not any(e["type"] == "tool_result" for e in events)
    assert not chat_agent._conversation(service, user).active
    assert not chat_agent.view_history(service, "owner")["messages"]


def test_restart_reads_history_without_reviving_handles(service, provider):
    """The same history file in another service grants no live authority."""
    configure(service, provider)
    service.rows = example_quest_rows()
    FakeProvider.script["/api/chat"] = [ollama_tool("search_releases", QUEST), ollama_text("ok")]
    run(chat_agent.chat(service, "owner", "search"))
    card = stage_release(service)
    restarted = ROMarr({"ROMARR_DATA": str(service.store.path), "ROMARR_API_KEY": KEY})
    history = chat_agent.view_history(restarted, "owner")
    assert history["messages"] == chat_agent.view_history(service, "owner")["messages"]
    assert history["pending"] == [] and "example.invalid" not in str(history)
    assert run(chat_agent.confirm(restarted, "owner", card["id"], True))[0]["type"] == "error"
    assert release_call(restarted, "grab_release", card["arguments"], chat_agent.user_key("owner"))["status"] == "expired"
    assert chat_agent.view_history(service, "owner")["pending"] == [card]


def test_cancel_pairs_only_unanswered_calls_in_their_own_batch(service):
    """Ollama and JSON mode can reuse an earlier call ID after a preview."""
    calls = [{"id": "call_1", "name": "grab_release"}]
    messages = [{"role": "assistant", "tool_calls": [{"id": "call_1", "name": "search_releases"}]},
                {"role": "tool", "name": "search_releases", "tool_call_id": "call_1", "content": "{}"},
                {"role": "user", "content": "Preview"}, {"role": "assistant", "tool_calls": calls}]
    chat_agent._cancel_pending(chat_agent._conversation(service, "u"), messages)
    assert len(messages) == 5 and messages[-1]["name"] == "grab_release"
    assert "cancelled" in json.loads(messages[-1]["content"])


def test_platformless_results_keep_source_and_title_hints_distinct(service):
    """A user can inspect mixed results without treating the requested console as proof."""
    base = example_quest_rows()[0]
    service.rows = [replace(base, platform_hint="switch"), replace(base, title="Example Quest", download_url="b")]
    data = release_call(service, "search_releases", {"game": "Example Quest"})
    assert service.terms == ["Example Quest"] and data["automatic_pick"] is None
    row = next(r for r in data["releases"] if r.get("source_platform"))
    assert row["platform"] == row["source_platform"] == "switch" and row["title_platform"] == "wiiu"
    unresolved = next(r for r in data["releases"] if r["platform"] is None)
    grab = dict(search_id=data["search_id"], label=unresolved["label"])
    assert not unresolved["grabbable"] and release_call(service, "grab_release", grab)["status"] == "denied"


def test_large_group_summary_leaves_room_for_the_qualifying_release(service):
    """An alternative from every region must not crowd out the only requested bundle."""
    from romarr.selection import REGIONS
    service.rows = [Release(f"Example Quest ({region}) WiiU {suffix}", 2**30 + i, 0, (1000,),
                            f"https://example.invalid/{i}/{j}", "usenet", "Example")
                    for i, region in enumerate(REGIONS)
                    for j, suffix in enumerate(("", "+ Update v3", "Update v3"))]
    first = release_call(service, "search_releases", QUEST)
    data = release_call(service, "refine_releases", dict(search_id=first["search_id"], **BUNDLE))
    assert data["shown"] == data["eligible"] == data["matched"] == 1
    assert data["releases"][0]["regions"] == ["usa"] and data["truncated"]
    assert sum(g["count"] for g in data["groups"]) + data["omitted_group_rows"] == data["retained"]
    assert chat_agent._conversation(service, "u").active.displayed == (data["releases"][0]["label"],)
