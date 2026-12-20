"""Private retained release evidence and the bounded, non-authoritative chat view."""

from __future__ import annotations

import json
import re
import secrets
from collections import Counter
from dataclasses import dataclass, replace

from .game_packages import (DLC, PACKAGE_PLATFORMS, PARTS, UPDATE, PackageEvidence,
                            _DLC_WORDS, _UPDATE_WORDS, normalise_parts, package_evidence)
from .indexers import QueryOutcome
from .platforms import Platform, resolve
from .selection import (RegionEvidence, Release, ScoredCandidate, _LANGUAGE_CODES,
                        _SCENE_REGIONS, _TAG_RE, _TOKEN_TO_REGIONS, _normalise_marker, best_scored,
                        collection_content_refusal, infer_platform, region_evidence)
from .store import now_iso
from .support_bundle import scrub_text

RETAIN = 200
PATHLIKE = re.compile(r"""(?:^|[\s:=("'\[])(?:/[^\s/]|[A-Za-z]:[\\/]|\\\\[^\s\\])""")
_RELATIVE_PATH = re.compile(r"(?<![\w./\\-])(?:[~\w.-]+[/\\]+)+[\w.-]+")
_VERSION = re.compile(r"(?<![a-z0-9])(?:v(?:er(?:sion)?)?[ ._-]?\d+(?:\.\d+)*[a-z]?|\d+\.\d+(?:\.\d+)*)(?![a-z0-9])", re.I)
_QUALIFIER = re.compile(r"(?<![a-z0-9])(?:fix|readnfo|nfofix|dirfix|proper|repack|rerip)(?![a-z0-9])", re.I)
_PART_NAMES = {UPDATE, DLC, "base game"}
_PACKAGE_WORDS = {_normalise_marker(m) for m in (*_UPDATE_WORDS, *_DLC_WORDS, *_PART_NAMES)}
_RETRY_PHRASES = _PACKAGE_WORDS | {_normalise_marker(m) for m in _SCENE_REGIONS}


def safe_text(value: str, *, game: str = "") -> str:
    """Keep source text as data, without credentials, links, paths or control lines."""
    def relative(match):
        """Distinguish slash-separated release markers and titles from directory names."""
        token = match.group()
        parts = token.casefold().split("/")
        if "\\" in token or any(not p or p.startswith((".", "~")) for p in parts):
            return "[path omitted]"
        if all(p in _LANGUAGE_CODES or p in _TOKEN_TO_REGIONS or p.isdecimal()
               or _VERSION.fullmatch(p) for p in parts):
            return token
        if len(parts) == 2:
            # One title slash, including dotted scene names and a requested title plus extension.
            scene = "." in parts[0] and any(p in _TOKEN_TO_REGIONS for p in parts[1].split(".")[1:])
            if "." not in parts[1] or scene or token.rsplit(".", 1)[0].casefold() in game.casefold().split():
                return token
        return "[path omitted]"

    text = re.sub(r"(?i)(?:[a-z][a-z0-9+.-]*://|magnet:)\S+", "[URL omitted]", str(value))
    if path := PATHLIKE.search(text):
        text = text[:path.start()] + " [path omitted]"
    text = _RELATIVE_PATH.sub(relative, text)
    text = " ".join(scrub_text(text).split())
    return text if len(text) <= 500 else text[:247] + " […] " + text[-247:]


def encode(data: dict) -> str:
    """Use the exact transport encoding when deciding how many complete rows fit."""
    return (json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            .replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026"))


def _title_details(*titles: str) -> dict:
    """List distinct versions and qualifiers verbatim in member rank order."""
    details = {}
    for field, pattern in (("versions", _VERSION), ("qualifiers", _QUALIFIER)):
        values = dict.fromkeys(value for title in titles for value in pattern.findall(title))
        if values:
            details[field] = list(values)
    return details


def coverage(outcomes: tuple[QueryOutcome, ...]) -> list[dict]:
    """Keep every source and term. Only category fan-out needs an explicit primary/optional flag."""
    return [dict(source=safe_text(q.source), term=safe_text(q.term), status=q.status, count=q.count,
                 **({"category": q.category, "required": q.required} if q.category != "primary" else {}),
                 **({"capped": True} if q.capped else {}),
                 **({"internal": "unknown"} if q.opaque else {})) for q in outcomes]


def same_title(game: str, proposed: str, platform: Platform | None) -> bool:
    """Reuse the full game title with explicit region tags or a package follow-up."""
    original = " ".join(game.casefold().split())
    query = " ".join(proposed.casefold().split())
    if not original or not query:
        return False
    if original == query:
        return True
    if not query.startswith(original + " "):
        return False

    # A tag separates phrases. "Switch (USA) 2" cannot supply the alias "Switch 2".
    chunks = []
    start = len(original)
    for tag in _TAG_RE.finditer(query, start):
        code = tag[1].strip()
        # Compact language codes can name editions, as in Age of Empires II (DE).
        if code in _LANGUAGE_CODES and code not in _SCENE_REGIONS:
            continue
        if region_evidence(tag[0]).basis == "tag":
            chunks.append(query[start:tag.start()])
            start = tag.end()
    chunks.append(query[start:])
    chunks = [chunk for chunk in chunks if chunk.strip()]
    if not chunks:
        return True
    # Marker normalization drops non-ASCII words. They can be part of a different title.
    if not platform or platform.slug not in PACKAGE_PLATFORMS or not query[len(original):].isascii():
        return False

    # A country or platform can complete the game's name (Daytona USA, Mario Kart DS).
    # Bare regions and package aliases need a retry ending in the active platform.
    seen = set()
    for i, chunk in enumerate(chunks):
        words = _normalise_marker(chunk)
        while words:
            phrase = max((p for p in _RETRY_PHRASES if words == p or words.startswith(p + " ")),
                         key=len, default=None)
            if not phrase:
                return i == len(chunks) - 1 and bool(seen & _PACKAGE_WORDS) and resolve(words) == platform
            seen.add(phrase)
            words = words[len(phrase):].lstrip()
    return bool(seen) and seen <= _PART_NAMES


@dataclass(frozen=True)
class Filters:
    """Explicit browse constraints, independent of the Wanted and grab policies."""

    region: str = "any"
    parts: tuple[str, ...] = ()
    mode: str = "all_in_one"

    def apply(self, region, parts, mode) -> Filters:
        """Omitted constraints persist. An empty array restores the platform defaults."""
        override = self.parts if parts is None else normalise_parts(parts) if parts else ()
        return Filters(region or self.region, override, mode or self.mode)


def unavailable(release: Release, platform: Platform | None) -> str:
    """Return the reason a manual choice cannot resolve to a single usable target."""
    if not release.download_url or (release.file_selection_required and not release.torrent_file_path):
        return "No download target."
    if platform is None:
        return "Platform unresolved."
    return collection_content_refusal(release)


@dataclass(frozen=True)
class Row:
    """One permanent label evaluated against the current request."""

    label: str
    scored: ScoredCandidate
    display_title: str
    region: RegionEvidence
    package: PackageEvidence | None

    def matches(self, filters: Filters) -> bool:
        """Apply evidence predicates separately from automatic staged eligibility."""
        if filters.region != "any" and filters.region not in self.region.regions:
            return False
        if not filters.parts:
            return True
        if not self.package:
            return False
        asked = set(self.scored.parts)
        if filters.mode == "any_requested":
            return bool(asked & self.package.supported)
        return asked <= self.package.supported

    def display(self, *, stale=False, explain=False) -> dict:
        """Allowlist facts for a release, never the target or the source record."""
        c, pkg = self.scored, self.package
        r = c.release
        title = self.display_title
        # Remove source and collection hints before attributing a platform to the title.
        named = infer_platform(replace(r, platform_hint="", torrent_file_path="", categories=()))
        refusal = "Refresh failed. Search is read-only." if stale else unavailable(r, c.platform)
        data = dict(label=self.label, title=title, platform=c.platform.slug if c.platform else None,
                    title_platform=named.slug if named else None, size_bytes=r.size if r.size > 0 else None,
                    protocol=safe_text(r.protocol), source=safe_text(r.indexer), seeders=r.seeders,
                    score=c.judgement.points, accepted=c.judgement.accepted, grabbable=not refusal,
                    regions=sorted(self.region.regions), region_basis=self.region.basis,
                    parts=[p for p in PARTS if pkg and p in pkg.parts],
                    parts_basis=pkg.basis if pkg else "unsupported")
        if r.platform_hint:
            data["source_platform"] = safe_text(r.platform_hint)
        if pkg:
            if pkg.id_parts or pkg.multiple_ids or explain:
                data.update(word_parts=[p for p in PARTS if p in pkg.words],
                            id_parts=[p for p in PARTS if p in pkg.id_parts], multiple_ids=pkg.multiple_ids)
            missing = [p for p in c.parts if p not in pkg.supported]
            if missing:
                data["missing"] = missing
        data.update(_title_details(title))
        if refusal:
            data["grab_refusal"] = refusal
        if explain or not c.judgement.accepted:
            data["reasons"] = [safe_text(line) for line in c.reasons()]
        return data


@dataclass(frozen=True)
class Summary:
    """Full, unpaged judgement and evidence for the retained pool at read time."""

    rows: list[Row]
    matches: list[Row]
    pick: str | None
    requested_parts: dict[str, tuple[str, ...]]

    def groups(self) -> list[dict]:
        """Partition identities once, keeping unresolved and disputed evidence distinct."""
        grouped = {}
        for row in self.rows:
            pkg = row.package
            regions = tuple(sorted(row.region.regions))
            parts = tuple(p for p in PARTS if pkg and p in pkg.parts)
            basis = pkg.basis if pkg else "unsupported"
            key = (regions, "" if regions else row.region.basis, parts,
                   basis if basis in ("conflict", "multiple_ids", "unsupported") else "",
                   row.scored.judgement.accepted)
            grouped.setdefault(key, []).append(row)

        groups = []
        for (regions, _, parts, _, accepted), members in grouped.items():
            sizes = [m.scored.release.size for m in members if m.scored.release.size > 0]
            example = next((m for m in members if m.label == self.pick), members[0])
            group = dict(regions=regions, parts=parts, accepted=accepted, count=len(members),
                         region_basis=Counter(m.region.basis for m in members),
                         parts_basis=Counter(m.package.basis if m.package else "unsupported" for m in members),
                         size_bytes=[min(sizes), max(sizes)] if sizes else None,
                         unknown_sizes=len(members) - len(sizes), example=example.label)
            group.update(_title_details(*(m.display_title for m in members)))
            if not accepted:
                group["refusals"] = Counter(safe_text(m.scored.reasons()[0]) for m in members)
            groups.append(group)
        return groups


@dataclass
class ActiveSearch:
    """The sole live search for one conversation. History cannot restore these objects."""

    game: str
    platform: Platform | None
    filters: Filters
    search_id: str
    observed_at: str
    outcomes: tuple[QueryOutcome, ...]
    found: int
    pool: dict[str, tuple[Release, Platform | None]]
    view_id: str = ""
    displayed: tuple[str, ...] = ()
    failed_refresh: tuple[QueryOutcome, ...] | None = None

    @classmethod
    def retain(cls, service, game, platform, filters, releases, outcomes):
        """Label the ranked pool before filtering, preserving arrival order for pick ties."""
        ranked = service.score_candidates(releases, game, platform, filters.parts or None)
        labelled = [(f"r{i:02}", c) for i, c in enumerate(ranked[:RETAIN], 1)]
        pool = {label: (c.release, c.platform)
                for label, c in sorted(labelled, key=lambda pair: pair[1].position)}
        active = cls(game, platform, filters, secrets.token_urlsafe(12), now_iso(),
                     outcomes, len(ranked), pool)
        return active, active.summary(service, labelled)

    def summary(self, service, labelled=None) -> Summary:
        """Rescore every retained observation locally, including prior refusals."""
        if labelled is None:
            # Preserve original labels as the final display tie-break after policy changes.
            labels = sorted(self.pool, key=lambda label: int(label[1:]))
            ranked = service.score_candidates([self.pool[label][0] for label in labels], self.game,
                                              self.platform, self.filters.parts or None)
            labelled = [(labels[c.position], c) for c in ranked]
        rows = []
        for label, candidate in labelled:
            title = candidate.release.title
            pkg = (package_evidence(title, self.game, candidate.platform.slug)
                   if candidate.parts else None)
            rows.append(Row(label, candidate, safe_text(title, game=self.game),
                            region_evidence(title, self.game), pkg))
        requested = {c.platform.slug: c.parts for _, c in labelled if c.parts}
        pick = None
        if self.platform:
            if not rows and self.platform.slug in PACKAGE_PLATFORMS:
                requested[self.platform.slug] = service._request_parts(self.game, self.platform, self.filters.parts or None)
            points = {label: c.judgement.points for label, c in labelled}
            scores = [(points[label], r) for label, (r, _) in self.pool.items()]
            best = best_scored(scores, self.game, self.platform, service.profile_for(self.platform))
            pick = next((label for label, (r, _) in self.pool.items() if r is best), None)
        return Summary(rows, [r for r in rows if r.matches(self.filters)], pick, requested)

    def header(self, summary: Summary) -> dict:
        """Report scope and qualifications independently of the requested page size."""
        f = self.filters
        rows, matches = summary.rows, summary.matches
        gaps = any(q.status != "success" or q.opaque or q.capped for q in self.outcomes)
        unresolved = sum(1 for r in rows if not r.scored.platform
                         or (f.region != "any" and not r.region.regions)
                         or (f.parts and (not r.package or not r.package.supported)))
        clipped = self.found > len(rows)
        quality = "partial" if gaps or clipped or unresolved else "complete"
        data = dict(status="ok", evidence=quality, coverage=coverage(self.outcomes),
                    search_id=self.search_id, observed_at=self.observed_at, game=safe_text(self.game),
                    platform=self.platform.slug if self.platform else None, found=self.found,
                    retained=len(rows), clipped=clipped, unresolved=unresolved,
                    filters=dict(region=f.region, parts=f.parts, mode=f.mode),
                    requested_parts=summary.requested_parts,
                    accepted=sum(r.scored.judgement.accepted for r in rows),
                    matched=len(matches), eligible=sum(r.scored.judgement.accepted for r in matches),
                    region_totals=Counter(region for r in rows for region in sorted(r.region.regions)),
                    automatic_pick=summary.pick, pick_scope="retained" if self.platform else None,
                    pick_matches=any(r.label == summary.pick for r in matches))
        if self.failed_refresh is not None:
            data.update(evidence="stale", failed_refresh=coverage(self.failed_refresh),
                        warning="Refresh failed. Earlier results are read-only.")
        if f.parts:
            data["unsupported_parts"] = sum(r.package is None for r in rows)
            if (self.platform or rows) and not summary.requested_parts:
                data.update(status="unsupported", error="No platform in this search supports package filters.")
        return data

    def view(self, summary: Summary, budget: int, *, limit=10, repeat=False, explain=False, label="") -> dict:
        """Fit whole records, binding ordinals only to a successfully emitted new list."""
        data = self.header(summary)
        if label:
            row = next(r for r in summary.rows if r.label == label)
            data["release"] = row.display(stale=self.failed_refresh is not None, explain=True)
            return data if len(encode(data)) <= budget else too_large()
        groups = summary.groups()
        matches = {r.label for r in summary.matches}
        if (sum(g["count"] for g in groups) != len(self.pool)
                or {r.label for r in summary.rows} != self.pool.keys()
                or (summary.pick is not None and summary.pick not in self.pool)
                or len(matches) != len(summary.matches) or not matches <= self.pool.keys()
                or len(self.pool) > self.found):
            return dict(status="failed", evidence="unavailable", error="Inconsistent search counts.")
        data.update(releases=[], shown=0, omitted=len(summary.matches), truncated=False)
        if repeat:
            data.update(reused=True, view_id=self.view_id or None, displayed=self.displayed)
        if explain and summary.pick:
            # The automatic choice may be outside the page or miss the active bundle filter.
            pick = next(r for r in summary.rows if r.label == summary.pick)
            data["pick_details"] = pick.display(stale=self.failed_refresh is not None, explain=True)
            if len(encode(data)) > budget:
                del data["pick_details"]
                data["truncated"] = True
        if repeat:
            return _with_groups(data, groups, budget) or too_large()

        view_id = secrets.token_urlsafe(10)
        for row in summary.matches[:limit]:
            shown = data["shown"] + 1
            trial = dict(data, view_id=view_id, shown=shown, omitted=len(summary.matches) - shown,
                         releases=[*data["releases"], row.display(stale=self.failed_refresh is not None)])
            if shown == 1:
                # A large set of alternative groups must not crowd out the requested release.
                trial = _with_groups(trial, groups, budget)
            if trial is None or len(encode(trial)) > budget:
                data["truncated"] = True
                break
            data = trial
        if not data["shown"]:
            return _with_groups(data, groups, budget) or too_large()
        self.view_id = view_id
        self.displayed = tuple(r["label"] for r in data["releases"])
        return data


def _with_groups(data: dict, groups: list[dict], budget: int) -> dict | None:
    """Fit whole summary groups around the required scope, counts and first row."""
    data = dict(data, groups=groups.copy())
    while len(encode(data)) > budget:
        if not data["groups"]:
            return None
        data["omitted_group_rows"] = data.get("omitted_group_rows", 0) + data["groups"].pop()["count"]
        data["omitted_groups"] = data.get("omitted_groups", 0) + 1
        data["truncated"] = True
    return data


def too_large() -> dict:
    """Return an unselectable error when even the required evidence cannot fit."""
    return dict(status="failed", evidence="unavailable", error="Release evidence exceeds the result limit.")
