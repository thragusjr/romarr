"""Browser proof for both entry points to the shared assistant conversation."""
import json

import pytest

from romarr import chat_agent, ui
from test_chat_agent import (BUNDLE, KEY, QUEST, FakeProvider, configure, http, ollama_text,  # noqa: F401
                             ollama_tool, provider, service)
from test_parallel_search import european_packs, example_quest_rows


def test_assistant_dock_click_drag_and_shared_history(managed_chromium):
    """Run with Playwright and either Chromium or ROMARR_TEST_CHROMIUM."""
    pw, browser = managed_chromium
    cfg = {
        "enabled": True, "provider": "test", "providers": [{"id": "test", "label": "Mock"}],
        "model": "mock", "base_url": "", "tool_mode": "none", "max_steps": 1,
        "max_tokens": 100, "token_budget": 1000,
        "limits": {k: [1, 1000] for k in ("max_steps", "max_tokens", "token_budget")},
    }
    seen = []
    held = []
    repeated = []
    old_history = []
    defer_history = False

    def fixture(route):
        method = route.request.method
        path = route.request.url.split("http://romarr.test", 1)[-1]
        if path == "/":
            return route.fulfill(content_type="text/html", body=ui.page())
        if path == "/api/platforms":
            return route.fulfill(json=[])
        if path.startswith("/api/v1/game?"):
            return route.fulfill(json={"items": [], "total": 0, "platforms": []})
        if path == "/api/v1/chat/config":
            return route.fulfill(json=cfg)
        if path == "/api/v1/chat/history":
            if method == "DELETE":
                seen.clear()
            elif len(old_history) < defer_history:
                old_history.append(route)
                return
            return route.fulfill(json={"enabled": True, "messages": seen, "pending": []})
        if path == "/api/v1/chat" and method == "POST":
            payload = route.request.post_data_json
            text = payload["message"]
            events = []
            prompt = {"role": "user", "content": text}
            if payload.get("track_turn"):
                prompt["turn_id"] = f"turn-{len(seen)}"
                events.append({"type": "turn", "id": prompt["turn_id"]})
            if text == "Provider fails":
                repeated.append(text)
                if len(repeated) == 1:
                    seen.append(prompt)
                    events.append({"type": "error", "message": "Test provider unavailable"})
                elif len(repeated) == 2:
                    events = [{"type": "error", "message": "A reply is already running"}]
                else:
                    seen.extend([prompt, {"role": "assistant", "content": "Test reply"}])
                    events.append({"type": "text", "delta": "Test reply"})
            elif text == "Across navigation":
                held.append(route)
                return
            else:
                seen.extend([prompt, {"role": "assistant", "content": "Test reply"}])
                events.append({"type": "text", "delta": "Test reply"})
            return route.fulfill(content_type="application/x-ndjson",
                                 body="".join(json.dumps(ev) + "\n" for ev in events))
        if path.startswith("/api/"):
            return route.fulfill(json={})
        return route.abort()

    page = browser.new_page()
    page.route("**/*", fixture)
    page.goto("http://romarr.test/#library")
    pw.expect(page.locator("#page")).to_contain_text("No games returned by the library.")
    fab = page.locator("#chat-dock-fab")
    dock = page.locator("#chat-dock")
    fab.click()
    pw.expect(dock).to_be_visible()
    guide = page.locator("#cd-feature-panel")
    guide.locator("summary").click()
    assert guide.get_by_role("link", name="Plugins", exact=True).get_attribute("href") == "#hub"
    before = list(seen)
    guide.get_by_role("button", name="Plugins and ROM Hub").click()
    assert "without changing anything" in page.locator("#cd-input").input_value()
    assert seen == before
    page.locator("#cd-input").fill("From dock")
    guide.get_by_role("button", name="Library and imports").click()
    assert page.locator("#cd-input").input_value() == "From dock"
    assert seen == before
    guide.locator("summary").click()
    page.locator("#cd-send").click()
    pw.expect(page.locator("#cd-body")).to_contain_text("Test reply")
    page.locator("#cd-full").click()
    pw.expect(page.locator("#chat-log")).to_contain_text("From dock")
    guide = page.locator("#chat-feature-panel")
    guide.locator("summary").click()
    assert guide.get_by_role("link", name="Plugins", exact=True).get_attribute("href") == "#hub"
    before = list(seen)
    guide.get_by_role("button", name="Plugins and ROM Hub").click()
    assert "without changing anything" in page.locator("#chat-input").input_value()
    assert seen == before
    page.locator("#chat-input").fill("From Hub")
    guide.get_by_role("button", name="Library and imports").click()
    assert page.locator("#chat-input").input_value() == "From Hub"
    assert seen == before
    guide.locator("summary").click()
    page.locator("#chat-send").click()
    pw.expect(page.locator("#chat-log")).to_contain_text("From Hub")
    pw.expect(page.locator("#chat-send")).to_be_enabled()
    page.evaluate("location.hash = 'library'")
    fab.click()
    pw.expect(page.locator("#cd-body")).to_contain_text("From Hub")
    page.locator("#cd-input").fill("Across navigation")
    with page.expect_request("**/api/v1/chat"):
        page.locator("#cd-send").click()
    page.locator("#cd-full").click()
    pw.expect(page.locator("#chat-send")).to_be_disabled()
    assert len(held) == 1
    pw.expect(page.locator("#chat-clear")).to_be_disabled()
    seen.extend([{"role": "user", "content": "Across navigation"},
                 {"role": "assistant", "content": "Delayed reply"}])
    defer_history = True
    with page.expect_request(
        lambda r: r.url.endswith("/api/v1/chat/history") and r.method == "GET"
    ):
        held.pop().fulfill(content_type="application/x-ndjson",
                           body='{"type":"text","delta":"Delayed reply"}\n')
    pw.expect(page.locator("#chat-send")).to_be_enabled()
    assert len(old_history) == 1
    page.locator("#chat-input").fill("While history is pending")
    page.locator("#chat-send").click()
    # The assistant's new turn must not strand the unseen dock reply.
    pw.expect(page.locator("#chat-log")).to_contain_text("Delayed reply")
    pw.expect(page.locator("#chat-log")).to_contain_text("While history is pending")
    with page.expect_event("requestfinished", lambda r: r.url.endswith("/api/v1/chat/history")):
        old_history.pop().fulfill(json={"enabled": True, "messages": seen[:-2], "pending": []})
    page.evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    pw.expect(page.locator("#chat-log")).to_contain_text("While history is pending")
    with page.expect_request(
        lambda r: r.url.endswith("/api/v1/chat/history") and r.method == "GET"
    ):
        page.locator("#chat-clear").click()
    pw.expect(page.locator("#chat-log")).not_to_contain_text("From Hub")
    page.locator("#chat-input").fill("After clear")
    page.locator("#chat-send").click()
    pw.expect(page.locator("#chat-log")).to_contain_text("Test reply")
    pw.expect(page.locator("#chat-send")).to_be_enabled()
    assert len(old_history) == 1
    with page.expect_event("requestfinished", lambda r: r.url.endswith("/api/v1/chat/history")):
        old_history.pop().fulfill(json={"enabled": True, "messages": [], "pending": []})
    defer_history = False
    page.evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    pw.expect(page.locator("#chat-log")).to_contain_text("After clear")
    page.evaluate("location.hash = 'library'")
    fab.click()
    pw.expect(page.locator("#cd-body")).to_contain_text("After clear")
    pw.expect(page.locator("#cd-body")).not_to_contain_text("From dock")
    page.locator("#cd-close").click()

    box = fab.bounding_box()
    x, y = box["x"] + box["width"]/2, box["y"] + box["height"]/2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - 100, y - 50, steps=6)
    page.mouse.up()
    pw.expect(dock).to_be_hidden()
    assert page.evaluate("localStorage.getItem('romarr.chatFabPos')")
    fab.focus()
    pw.expect(fab).to_be_focused()
    page.keyboard.press("Enter")
    pw.expect(dock).to_be_visible()
    page.locator("#cd-close").click()
    fab.focus()
    page.keyboard.press("Space")
    pw.expect(dock).to_be_visible()
    page.locator("#cd-full").click()
    defer_history = 2
    history_get = lambda r: r.url.endswith("/api/v1/chat/history") and r.method == "GET"
    with page.expect_request(history_get):
        page.locator("#chat-clear").click()
    page.locator("#chat-input").fill("Provider fails")
    with page.expect_request(history_get):
        page.locator("#chat-send").click()
    pw.expect(page.locator("#chat-log")).to_contain_text("Test provider unavailable")
    # An identical retry is rejected before the server accepts it.
    page.locator("#chat-input").fill("Provider fails")
    with page.expect_event("requestfinished", history_get):
        page.locator("#chat-send").click()
    turns = page.locator("#chat-log .chat-user")
    pw.expect(turns).to_have_count(1)
    pw.expect(turns.first).not_to_contain_text("A reply is already running")
    pw.expect(page.locator("#chat-log > .chat-local-error")).to_contain_text("A reply is already running")
    # An accepted retry can use identical text without inheriting errors.
    page.locator("#chat-input").fill("Provider fails")
    page.locator("#chat-send").click()
    pw.expect(page.locator("#chat-log")).to_contain_text("Test reply")
    pw.expect(turns).to_have_count(2)
    pw.expect(turns.first.locator(".chat-local-error")).to_contain_text("Test provider unavailable")
    pw.expect(turns.last.locator(".chat-local-error")).to_have_count(0)
    defer_history = False
    for stale in old_history:
        stale.fulfill(json={"enabled": True, "messages": [], "pending": []})
    page.locator("#chat-clear").click()
    pw.expect(page.locator("#chat-log")).not_to_contain_text("Test provider unavailable")


@pytest.mark.parametrize("surface", ["chat", "cd"], ids=["Hub", "dock"])
def test_retained_search_and_confirmation_in_running_app(managed_chromium, service, http, provider, surface):
    """Drive both surfaces against the running chat routes and a loopback provider."""
    pw, browser = managed_chromium
    configure(service, provider)
    service.rows = example_quest_rows()
    page = browser.new_page(service_workers="block")
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))

    def isolate(route):
        """Only the local page and real chat API leave the browser."""
        url = route.request.url
        if not url.startswith(http + "/"):
            return route.abort()
        path = url[len(http):]
        if path == "/" or path.startswith("/api/v1/chat"):
            return route.continue_(headers={**route.request.headers, "X-Api-Key": KEY})
        if path == "/api/platforms":
            return route.fulfill(json=[])
        if path.startswith("/api/v1/game?"):
            return route.fulfill(json={"items": [], "total": 0, "platforms": []})
        return route.fulfill(json={})

    page.route("**/*", isolate)
    log = page.locator("#chat-log" if surface == "chat" else "#cd-body")
    send = page.locator(f"#{surface}-send")
    lists = log.locator("ol.chat-releases")
    confirm = log.get_by_role("button", name="Confirm", exact=True).last
    cancel = log.get_by_role("button", name="Cancel", exact=True).last

    def open_chat():
        """Navigate back to the same shared transcript, including any pending preview."""
        page.goto(http + ("/#assistant" if surface == "chat" else "/#library"))
        if surface == "cd":
            page.locator("#chat-dock-fab").click()
        pw.expect(send).to_be_enabled()

    def turn(message, name=None, **args):
        """Script only the model's proposal, leaving all evidence to the server."""
        if name:
            FakeProvider.script["/api/chat"] = [ollama_tool(name, args), ollama_text("Done")]
        page.locator(f"#{surface}-input").fill(message)
        with page.expect_event("requestfinished", lambda r: r.url == http + "/api/v1/chat"):
            send.click()
        pw.expect(send).to_be_enabled()
        return chat_agent._conversation(service, chat_agent.user_key("owner")).active

    open_chat()
    first = turn("Find releases", "search_releases", **QUEST)
    pw.expect(lists.last.locator("li")).to_have_count(10)
    pw.expect(lists.last).not_to_contain_text("Update v16")
    detail = log.locator(".chat-tool").last
    detail.locator("summary").click()
    assert json.loads(detail.locator("pre").last.text_content())["found"] == 40
    detail.locator("summary").click()
    match = turn("Only the USA bundles", "refine_releases", search_id=first.search_id, **BUNDLE)
    pw.expect(lists.last.locator("li")).to_have_count(1)
    pw.expect(lists.last).to_contain_text("r27 Example Quest (USA) WiiU + Update v16")
    assert match.displayed == ("r27",) and len(service.terms) == 2
    turn("Show more", "refine_releases", search_id=first.search_id, parts=[], region="any", limit=25)
    full = json.loads(log.locator(".chat-tool").last.locator("pre").last.text_content())
    assert full["coverage"] and full["truncated"] and full["shown"] == lists.last.locator("li").count()
    assert len(service.terms) == 2
    service.rows = european_packs()
    before = len(FakeProvider.seen)
    untouched = turn(" /refresh ")
    assert untouched.search_id == first.search_id and len(service.terms) == 2
    pw.expect(log).to_contain_text("without surrounding whitespace")
    fresh = turn("/refresh")
    assert fresh.search_id != first.search_id and len(service.terms) == 4 and len(FakeProvider.seen) == before
    pw.expect(lists.last).to_have_attribute("data-view-id", fresh.view_id)
    pw.expect(lists.last.locator("li").nth(1)).to_contain_text("r02 Example Quest USA WiiU-GROUP")
    turn("The second one", "grab_release", search_id=fresh.search_id, view_id=fresh.view_id, ordinal=2)
    pw.expect(confirm).to_be_enabled()
    preview = chat_agent.view_history(service, "owner")["pending"][0]["summary"]
    assert "r02" in preview and "17,179,869,184 bytes" in preview
    pw.expect(log).to_contain_text(preview)
    page.reload()
    if surface == "cd":
        page.locator("#chat-dock-fab").click()
    pw.expect(log).to_contain_text(preview)
    pw.expect(lists).to_have_count(4)
    pw.expect(lists.last).to_have_attribute("data-view-id", fresh.view_id)
    holding = chat_agent.confirm(service, "owner", "expired", True)
    assert next(holding)["type"] == "error"
    try:
        confirm.click()
        pw.expect(log).to_contain_text("A reply is already running")
        pw.expect(confirm).to_be_enabled()
        pw.expect(cancel).to_be_enabled()
    finally:
        holding.close()
    cancel.click()
    pw.expect(log).to_contain_text("Cancelled. Nothing submitted.")
    assert not service.calls and not chat_agent.view_history(service, "owner")["pending"]
    turn("Only USA bundles", "refine_releases", search_id=fresh.search_id, **BUNDLE)
    pw.expect(log).to_contain_text("0 eligible · 0 matches · 5 retained · partial evidence")
    assert len(service.terms) == 4
    service.prowlarr.search = lambda term: None
    before = len(FakeProvider.seen)
    turn("/refresh")
    pw.expect(log).to_contain_text("Refresh failed. Earlier results are read-only.")
    assert len(FakeProvider.seen) == before and not service.calls and not errors
    if surface == "cd":
        page.locator("#cd-full").click()
    page.locator("#chat-clear").click()
    pw.expect(page.locator("#chat-log .chat-releases")).to_have_count(0)
    assert not chat_agent._conversation(service, chat_agent.user_key("owner")).active
    page.close()
