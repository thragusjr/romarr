from threading import Barrier, Event
from types import SimpleNamespace

import pytest
import requests

from romarr.app import ROMarr
from romarr.indexers import Prowlarr, ProwlarrConfig
from romarr.platforms import resolve
from romarr.selection import Release


def release(title, url):
    """Build a minimal Release test fixture."""
    return Release(title=title, download_url=url, size=1, seeders=1,
                   categories=(1000,), protocol="torrent", indexer="test")


def test_three_searches_overlap_and_preserve_duplicate_precedence(tmp_path):
    """Verify both query workers and hub search overlap and keep plain-query precedence."""
    service = ROMarr({"ROMARR_DATA": str(tmp_path / "state.json")})
    barrier = Barrier(3, timeout=5)
    first = release("Game", "same")
    duplicate = release("Game", "same")
    qualified = release("Qualified", "qualified")
    hub = release("Hub", "hub")

    qualified_done = Event()
    hub_done = Event()

    def search(term):
        """Synchronize query workers and return distinct release results."""
        barrier.wait()
        if term == "Game":
            assert qualified_done.wait(5) and hub_done.wait(5)
            return [first]
        qualified_done.set()
        return [duplicate, qualified]

    def hub_search(*args):
        """Synchronize hub search worker with indexer query workers."""
        barrier.wait()
        hub_done.set()
        return [hub]

    service.prowlarr = SimpleNamespace(search=search)
    service.indexers = []
    service._hub_releases = hub_search
    results = service._search_releases("Game", resolve("psx"))
    assert results == [first, qualified, hub]
    assert results[0] is first


def test_failed_query_and_hub_leave_successful_results(tmp_path):
    """Verify one failing query or hub search does not drop surviving results."""
    service = ROMarr({"ROMARR_DATA": str(tmp_path / "state.json")})
    found = release("Game", "game")

    def search(term):
        """Fail on the plain title query while returning results for the qualified one."""
        if term == "Game":
            raise TimeoutError("source timeout")
        return [found]

    def hub_search(*args):
        """Simulate a hub search failure."""
        raise RuntimeError("hub failure")

    service.prowlarr = SimpleNamespace(search=search)
    service.indexers = []
    service._hub_releases = hub_search
    assert service._search_releases("Game", resolve("psx")) == [found]


def test_prowlarr_workers_use_own_sessions_and_warm_shared_privacy(tmp_path, monkeypatch):
    """Verify query workers open isolated sessions while sharing one warmed privacy map."""
    from romarr import app

    service = ROMarr({"ROMARR_DATA": str(tmp_path / "state.json")})
    barrier = Barrier(2, timeout=5)
    sessions = []

    class Response:
        def __init__(self, body):
            """Store static JSON response body."""
            self.body = body

        def raise_for_status(self):
            """Pretend HTTP status succeeded."""

        def json(self):
            """Return configured JSON payload."""
            return self.body

    class Session:
        def __init__(self):
            """Record constructed worker session and tracked URLs."""
            self.urls = []
            self.closed = False
            sessions.append(self)

        def __enter__(self):
            """Enter context manager returning self."""
            return self

        def __exit__(self, *args):
            """Mark worker session closed on context exit."""
            self.closed = True

        def get(self, url, **kwargs):
            """Serve privacy or search payloads while forcing worker concurrency."""
            self.urls.append(url)
            if url.endswith("/api/v1/indexer"):
                return Response([{"id": 7, "privacy": "private"}])
            if "categories=8000" in url:
                # The best-effort Other-category query (indexers.Prowlarr.search).
                return Response([])
            barrier.wait()
            if "query=Game&" in url:
                raise TimeoutError("plain title timed out")
            return Response([{"title": "Game", "indexerId": 7, "seeders": 0,
                              "magnetUrl": "magnet:?xt=urn:btih:" + "a" * 40}])

    prowlarr = Prowlarr(ProwlarrConfig(base_url="http://prowlarr:9696", api_key="k"))
    shared_session = prowlarr._session
    privacy_calls = []

    def get_privacy(url, **kwargs):
        """Return a private indexer map from the client's shared session."""
        privacy_calls.append(url)
        return Response([{"id": 7, "privacy": "private"}])

    monkeypatch.setattr(shared_session, "get", get_privacy)
    service.prowlarr = prowlarr
    service.indexers = []
    service._hub_releases = lambda *args: []
    monkeypatch.setattr(app.requests, "Session", Session)

    assert [r.title for r in service._search_releases("Game", resolve("psx"))] == ["Game"]
    assert len(sessions) == 2 and sessions[0] is not sessions[1]
    assert all(session.closed for session in sessions)
    assert prowlarr._session is shared_session
    assert prowlarr._privacy == {7: True}
    assert len(privacy_calls) == 1

    sessions.clear()
    service._search_releases("Game", resolve("psx"))
    assert not any(url.endswith("/api/v1/indexer")
                   for session in sessions for url in session.urls)
    assert len(privacy_calls) == 1


def test_failed_direct_indexer_does_not_hide_other_sources(tmp_path):
    """Verify a failing direct indexer leaves results from healthy sources intact."""
    service = ROMarr({"ROMARR_DATA": str(tmp_path / "state.json")})
    found = release("Game", "game")
    direct = release("Direct", "direct")

    def broken(term):
        """Raise an error simulating a failing direct indexer."""
        raise RuntimeError("direct source failure")

    service.prowlarr = SimpleNamespace(search=lambda term: [found])
    service.indexers = [SimpleNamespace(name="broken", search=broken),
                        SimpleNamespace(name="working", search=lambda term: [direct])]
    service._hub_releases = lambda *args: []
    assert service._search_releases("Game", resolve("psx")) == [found, direct]


@pytest.mark.parametrize("owns_session", [False, True])
@pytest.mark.parametrize("lookup_error", [requests.ConnectionError, RuntimeError])
def test_search_terms_share_privacy_and_retry_on_the_next_search(tmp_path, monkeypatch,
                                                               owns_session, lookup_error):
    """Verify failed privacy lookups fall back cleanly without poisoning later searches."""
    from romarr import app

    barrier = Barrier(2, timeout=5)
    hub_started = Event()
    privacy_calls = []

    class Response:
        def __init__(self, body):
            """Store static JSON response body."""
            self.body = body

        def raise_for_status(self):
            """Pretend HTTP status succeeded."""

        def json(self):
            """Return configured JSON payload."""
            return self.body

    class Session:
        def __enter__(self):
            """Enter context manager returning self."""
            return self

        def __exit__(self, *args):
            """Close mock session context cleanly."""

        def get(self, url, **kwargs):
            """Fail first privacy lookup, then serve private indexer and search results."""
            if url.endswith("/api/v1/indexer"):
                assert hub_started.wait(5)
                privacy_calls.append(url)
                if len(privacy_calls) == 1:
                    raise lookup_error("temporarily unavailable")
                return Response([{"id": 7, "privacy": "private"}])
            barrier.wait()
            return Response([{"title": url, "indexerId": 7, "seeders": 0,
                              "downloadUrl": "http://prowlarr:9696/download"}])

    service = ROMarr({"ROMARR_DATA": str(tmp_path / "state.json")})
    monkeypatch.setattr(app.requests, "Session", Session)
    config = ProwlarrConfig(base_url="http://prowlarr:9696", api_key="k")
    service.prowlarr = Prowlarr(config, None if owns_session else Session())
    service.indexers = []

    def hub_search(*args):
        """Signal that the hub task started concurrently before privacy resolves."""
        hub_started.set()
        return []

    service._hub_releases = hub_search

    first = service._search_releases("Game", resolve("psx"))
    assert len(first) == 2
    assert [result.private for result in first] == [False, False]
    assert len(privacy_calls) == 1
    assert service.prowlarr._privacy is None

    for _ in range(2):
        results = service._search_releases("Game", resolve("psx"))
        assert len(results) == 2
        assert all(result.private for result in results)
        assert len(privacy_calls) == 2
        assert service.prowlarr._privacy == {7: True}


def test_mid_search_prowlarr_reload_uses_captured_client_privacy(tmp_path):
    """Verify privacy lookup uses the captured Prowlarr client even after a reload."""
    class Response:
        def __init__(self, body):
            """Store static JSON response body."""
            self.body = body

        def raise_for_status(self):
            """Pretend HTTP status succeeded."""

        def json(self):
            """Return configured JSON payload."""
            return self.body

    class OldSession:
        def get(self, url, **kwargs):
            """Serve private indexer privacy and zero-seeder results for the old client."""
            if url.endswith("/api/v1/indexer"):
                return Response([{"id": 7, "privacy": "private"}])
            return Response([{"title": url, "indexerId": 7, "seeders": 0,
                              "downloadUrl": "http://old:9696/download"}])

    class NewSession:
        def __init__(self):
            """Track unexpected calls made against the reloaded replacement client."""
            self.urls = []

        def get(self, url, **kwargs):
            """Record calls; return an empty map if mistakenly queried."""
            self.urls.append(url)
            return Response([])

    class ReloadingIndexers:
        def __init__(self, svc, replacement):
            """Swap service.prowlarr once iterated after sources captures the old client."""
            self._svc = svc
            self._replacement = replacement

        def __iter__(self):
            """Simulate reload_clients replacing service.prowlarr mid-search."""
            self._svc.prowlarr = self._replacement
            return iter(())

    service = ROMarr({"ROMARR_DATA": str(tmp_path / "state.json")})
    old_prowlarr = Prowlarr(ProwlarrConfig(base_url="http://old:9696", api_key="k"), OldSession())
    new_session = NewSession()
    new_prowlarr = Prowlarr(ProwlarrConfig(base_url="http://new:9696", api_key="k"), new_session)

    service.prowlarr = old_prowlarr
    service.indexers = ReloadingIndexers(service, new_prowlarr)
    service._hub_releases = lambda *args: []

    results = service._search_releases("Game", resolve("psx"))
    assert len(results) == 2
    assert all(result.private for result in results)
    assert new_session.urls == []
    assert old_prowlarr._privacy == {7: True}
    assert new_prowlarr._privacy is None


def example_quest_rows(*, bundle_region="USA"):
    """Return the same 40 distinct targets on both terms, with one off-page bundle."""
    suffixes = (["(USA) [!] WiiU"] * 26 + [f"({bundle_region}) WiiU + Update v16"]
                + ["(Europe) WiiU"] * 12 + ["EUR WiiU Update v1.0.0"])
    return [Release(f"Example Quest {suffix}", 12 * 2**30 + i, 0, (1000,),
                    f"https://example.invalid/{i}", "usenet", "Example")
            for i, suffix in enumerate(suffixes)]


def european_packs():
    """Leave US base candidates and European updates, including a v16 bundle."""
    return [Release(f"Example Quest {suffix}", size, 0, (1000,),
                    f"https://example.invalid/{i}", "usenet", "Example")
            for i, (suffix, size) in enumerate([
                ("USA WiiU-GROUP", 16 * 2**30), ("USA WiiU-GROUP", 27 * 2**20),
                ("(Europe) WiiU + Update v16", 13 * 2**30),
                ("EUR WiiU Update v1.0.0", 2**30), ("EUR WiiU Update v2 FIX", 0)])]


def test_merge_keeps_targetless_observations_and_individual_members(tmp_path):
    """Only observations of the same known release and member are duplicates."""
    from dataclasses import replace

    service = ROMarr({"ROMARR_DATA": str(tmp_path / "state.json")})
    no_target = release("Game", "")
    member = replace(release("Game", "magnet:?xt=same"), torrent_file_path="one.rom")
    rows = [no_target, replace(no_target, size=no_target.size + 39), member,
            replace(member, torrent_file_path="two.rom")]
    service.prowlarr = SimpleNamespace(search=lambda term: rows if term == "Game" else [replace(member)])
    service._hub_releases = lambda *a, **kw: []
    found, outcomes = service._search_releases("Game", resolve("psx"), with_outcomes=True)
    assert found == rows and found[2] is member
    assert [(q.term, q.count) for q in outcomes] == [("Game", 4), ("Game " + resolve("psx").name, 1)]


def test_prowlarr_category_merge_and_coverage(monkeypatch):
    """Use GUIDs or targets across categories. A missing target is not an identity."""
    from romarr.indexers import IndexerBackoff, SEARCH_CATEGORIES

    client = Prowlarr(ProwlarrConfig("http://example.invalid", "unused"))
    client._privacy = {}
    main = [{"title": "Game", "guid": "same"}, {"title": "Game", "downloadUrl": "https://one"},
            {"title": "Game", "size": 10}]
    other = [*main[:2], {"title": "Game", "size": 49}, {"title": "Game", "downloadUrl": "https://two"}]
    monkeypatch.setattr(client, "_search_rows",
                        lambda term, codes, limit: main if codes == SEARCH_CATEGORIES else other)
    outcomes = []
    found = client.search("Game", outcomes=outcomes, limit=3)
    assert [r.size for r in found] == [0, 0, 10, 49, 0]
    assert [q.category for q in outcomes] == ["games", "other"]
    assert [q.required for q in outcomes] == [True, False]
    assert all(q.capped and q.opaque for q in outcomes)

    def fail_other(term, codes, limit):
        """Simulate a successful primary followed by a rate limit."""
        if codes == SEARCH_CATEGORIES:
            return main
        raise IndexerBackoff(60)

    monkeypatch.setattr(client, "_search_rows", fail_other)
    outcomes.clear()
    assert client.search("Game", outcomes=outcomes) == found[:3]
    assert [q.status for q in outcomes] == ["success", "skipped"]


def test_platformless_coverage_is_local_to_the_worker(tmp_path):
    """Concurrent users get their own term and outcome, with disabled sources absent."""
    from concurrent.futures import ThreadPoolExecutor

    service = ROMarr({"ROMARR_DATA": str(tmp_path / "state.json")})
    barrier = Barrier(2, timeout=5)

    def search(term):
        """Hold both requests inside the same source before one fails."""
        barrier.wait()
        if term == "One":
            raise TimeoutError("private failure")
        return [release(term, "there")]

    service.prowlarr = Prowlarr(ProwlarrConfig("", ""))
    service.indexers = [SimpleNamespace(name="Direct", search=search)]
    service._hub_releases = lambda *a, **kw: []
    service._last_search_timings = ["unrelated"]
    with ThreadPoolExecutor(2) as pool:
        first, second = [pool.submit(service._search_releases, term, None, with_outcomes=True)
                         for term in ("One", "Two")]
    one, two = first.result(), second.result()
    assert one[0] == [] and two[0][0].title == "Two"
    assert [(q.source, q.term, q.status, q.count) for q in one[1] + two[1]] == [
        ("Direct", "One", "failed", None), ("Direct", "Two", "success", 1)]
    assert service._last_search_timings == ["unrelated"]


def test_direct_coverage_distinguishes_empty_and_unusable_replies(tmp_path):
    """A valid zero must not make refresh stale just because a qualified term had no hits."""
    from romarr.indexers import (TorrentPotato, TorrentPotatoConfig, TorrentRss, TorrentRssConfig,
                                 Torznab, TorznabConfig)

    service = ROMarr({"ROMARR_DATA": str(tmp_path / "state.json")})
    service.prowlarr = Prowlarr(ProwlarrConfig("", ""))
    service._hub_releases = lambda *a, **kw: []
    xml = Torznab(TorznabConfig("https://example.invalid", "unused"))
    feed = TorrentRss(TorrentRssConfig(url="https://example.invalid", name="Feed"))
    potato = TorrentPotato(TorrentPotatoConfig(url="https://example.invalid", name="Potato"))
    service.indexers = [xml, feed, potato]
    xml._get = lambda **kw: "<rss><channel/></rss>"
    feed._body = lambda: "<rss><channel><item><title>Something else</title><link>target</link></item></channel></rss>"
    potato._get = lambda **kw: {"results": []}
    rows, good = service._search_releases("Example Quest", resolve("wiiu"), with_outcomes=True)
    assert not rows and len(good) == 6 and all(q.status == "success" and q.count == 0 for q in good)
    xml._get = lambda **kw: "<error code='503'/>"
    feed._body = lambda: "<broken"
    potato._get = lambda **kw: {}
    rows, bad = service._search_releases("Example Quest", None, with_outcomes=True)
    assert not rows and [(q.status, q.count) for q in bad] == [
        ("failed", None), ("unknown", None), ("unknown", None)]
    potato._get = lambda **kw: {"error": "private error", "results": []}
    rows, failed = service._search_releases("Example Quest", None, with_outcomes=True)
    assert not rows and failed[-1].status == "failed" and failed[-1].count is None
    assert "private error" not in str(failed)
    assert service._search_releases("Example Quest", None) == []
