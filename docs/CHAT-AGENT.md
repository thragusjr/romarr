# Chat Agent

ROMarr has a built-in chat agent: talk to your own model about your library and let it use ROMarr's tools for you. Open **Hub → Chat Agent**.

It works with:

| Provider | What to enter | Notes |
| --- | --- | --- |
| **Ollama** | Base URL, e.g. `http://192.168.0.50:11434` | Click **Load models** to pick from `/api/tags`. No key needed. |
| **OpenAI-compatible** | Base URL ending in `/v1`, API key, model | OpenAI, LiteLLM, LM Studio, vLLM, llama.cpp server, OpenRouter, and others. |
| **Anthropic** | API key, model | Base URL defaults to `https://api.anthropic.com`. |

Custom base URLs need approval in the ROMarr process environment before you can connect to them. Set the variable for your provider and restart ROMarr:

| Provider | Environment variable | Example value |
| --- | --- | --- |
| Ollama | `ROMARR_CHAT_OLLAMA_URLS` | `http://192.168.0.50:11434` |
| OpenAI-compatible | `ROMARR_CHAT_OPENAI_URLS` | `https://llm.example.com/v1` |
| Anthropic | `ROMARR_CHAT_ANTHROPIC_URLS` | `https://anthropic-gateway.example.com` |

Separate multiple full base URLs with spaces. Include the scheme, port if present, and any base path. The built-in defaults (local Ollama on port 11434, OpenAI, and Anthropic) already work. For an existing custom configuration, add its saved base URL to the corresponding environment variable when upgrading. In Docker, pass these variables to the ROMarr container. With systemd, set them in the service environment and restart the service.

Fill in the provider, press **Test** (it lists the provider's models and says whether yours is among them), tick **Enable the chat agent** and **Save**.

## What it can do

The agent answers with real data from your server by calling these tools:

| Tool | What it does |
| --- | --- |
| `search_releases` | Searches enabled sources for a game and optional platform. Returns a numbered list with stable labels. |
| `refine_releases` | Filters, rescores or changes the list size locally, including previous refusals. |
| `explain_release` | Explains the evidence and current score or refusal for one label. |
| `explain_search` | Reuses a matching search and explains the automatic pick and refusals. |
| `grab_release` | Proposes one exact release for submission. **Asks you first.** |
| `add_to_wanted` / `add_to_wishlist` | Adds a game to Wanted (optionally searching now) or to the Wishlist. **Asks you first.** |
| `remove_from_wanted` | Takes a game off Wanted or the Wishlist. **Asks you first.** |
| `wanted_list`, `queue_status` | The Wanted list, the Wishlist and the live download queue. |
| `library_stats`, `romarr_library`, `romarr_history`, `romarr_queue`, `romarr_platforms` | Counts, cached library titles, recent history and platform slugs (the same read-only tools [MCP](MCP.md) offers). |
| `set_gaps` | What is missing from a set, against a loaded No-Intro or Redump DAT. |
| `metadata_lookup`, `discover_platform` | Metadata (IGDB) lookups and browsing one platform's catalogue. |
| `health_check` | Which indexers, libraries and DATs are working. |

Each tool call and its result appear in the chat as they happen; expand one to see the arguments and the data the model received.

Try: "What is missing from my SNES set?", "Find Chrono Trigger for snes", "Why was the beta refused?", "Add EarthBound to my wishlist".

## Following up on a search

The Hub and the floating chat share one active search per user. ROMarr keeps up to 200 ranked results in memory. The numbered list normally shows ten. Ask to show more results to change the list size with `refine_releases` (up to 25, subject to the response size limit). Repeating the search leaves the list unchanged. Counts and groups cover the entire retained set, including rows that didn't fit on screen.

For example, search for a game on Wii U, then ask “Which USA releases include the base game and update together?” The default `all_in_one` filter requires evidence for both parts on one release. The automatic pick may be a base game that starts a staged download. Its ranking is separate from the bundle count. Without a selected platform there is no overall pick.

- Ask for **any requested part** (`any_requested`) to include releases that supply only some of the requested parts. Check the missing parts before choosing.
- Filters persist across follow-ups. Ask for **any region** to clear the region, or **default parts** to clear the parts override and use the current Wanted or platform settings. Refinement leaves Wanted and the queue unchanged.
- Ask about a label such as `r27` to see why the scorer accepted or refused it. “The second one” refers to the most recent numbered release list. Explaining one label leaves that order intact.

**Evidence limits.** Titles, source metadata and package IDs are clues. ROMarr has not inspected the files. A base game may be inferred from the absence of markers. Ambiguous regions, conflicting claims, capped or omitted results and failed sources limit what a zero count means. Prowlarr can return results without reporting which indexers answered. Expand the tool details for query coverage, observation time, exact sizes where known and the counts omitted from the list.

**Repeated titles.** Use the full game name and ask for filters separately. Repeating a title keeps the current platform unless you specify a different one. Adding a country, platform or other title word can change the game. Asking for *Daytona USA* after *Daytona*, *Mario Kart DS* after *Mario Kart* or *Monster Hunter World* after *Monster Hunter* starts a new search.

Explicit region tags such as `(USA)` or `[U]` keep the current list and filters. On Wii U, appending `Update` or `USA Update WiiU` to the full title also keeps the list. Check the title beside “Reusing” if these words could belong to the game. For example, search for *Daytona USA* on PS3 first, then ask for updates.

**Freshness.** Send exactly `/refresh` in either web chat to query the sources again with the same filters, without calling the model. A successful refresh replaces the old labels and list, even if every result is refused. If a required query fails, is skipped or has an unknown outcome, the old evidence stays visible and becomes read-only. Try `/refresh` again to get a fresh list. A successful search for a different game or platform, clearing the conversation or restarting ROMarr invalidates previous selections. Saved history alone cannot restore them.

## Confirmations

Anything that changes your library (grab, add to Wanted or the Wishlist) or removes something (drop from Wanted) stops and shows a **Confirm / Cancel** card. Nothing runs until you press **Confirm**. Typing "yes" does not confirm, and nothing the model writes can confirm on your behalf. A confirmation is single-use, belongs to the user it was shown to, and expires after ten minutes; sending a new message cancels it.

For a release, check the label, title, platform, region, parts, size, protocol, source and observation time on the card. Confirmation submits that release through the usual manual download path. Browse filters do not change the acquisition settings. A failed submission can create monitored Wanted work. If the server is busy before it accepts your choice, the card remains available. Chat never retries or substitutes a release. An acknowledgment means the submission was accepted. Check **Activity → Queue** for progress or an unconfirmed outcome, and check the library for import.

## Small local models

**Tool calling** has three modes:

- **Auto** (default): uses the provider's native tool calling. If the model says it does not support tools, the agent switches to JSON mode for that model and tells you so.
- **Native tool calls only.**
- **JSON mode**: for small models without tool calling. The agent describes the tools in the prompt and the model replies with one JSON object per step (`{"tool": ..., "arguments": ...}` or `{"answer": ...}`). With Ollama this also sets `format: json`.

Models in the 7B to 14B range with tool support (for example Qwen 2.5 or Llama 3.1) work well in Auto mode.

## Limits

Each message is bounded by **Max steps** (model turns, default 6), **Max tokens per reply** (default 1024) and a **Token budget per message** (default 16000, counted from what the provider reports, or estimated when it reports nothing), plus a five-minute wall clock. When one is reached the agent stops and says which. Provider failures (wrong key, unreachable URL, unknown model) are shown in the chat in plain words.

## Privacy and security

- Every chat endpoint needs the same sign-in as the rest of the UI.
- The API key is stored as a masked secret: it is never sent back to the browser, never logged, and left out of backups unless you export secrets.
- Tool results sent to the provider leave out filesystem paths and URLs. If you use a hosted provider, the game titles and release names in your questions and results are sent to it; use Ollama to keep everything on your network.
- History is kept per user (the owner, or each SSO/OIDC account) in `chat/` next to `romarr.json`. **Clear conversation** deletes it.

## Why it is built in

ROM Hub plugins run in a sandbox that may only reach the HTTPS hosts their manifest names. The agent has to reach a model on your LAN and ROMarr's own search, queue and library, so it lives in ROMarr (as the [Compressatorium](PLUGINS.md) connection does), with a plugin's surface: off until you enable it, configured on its own page.

## API

| Route | Purpose |
| --- | --- |
| `GET/POST /api/v1/chat/config` | Read (key masked) or save the settings. |
| `POST /api/v1/chat/models`, `POST /api/v1/chat/test` | List models, test the connection. |
| `POST /api/v1/chat` | `{"message": "..."}`; streams NDJSON events: `text`, `tool_call`, `tool_result`, `confirm`, `notice`, `error`, `done`. |
| `POST /api/v1/chat/confirm` | `{"id": "...", "approve": true}`; runs or declines the action, then streams the rest of the reply. |
| `GET/DELETE /api/v1/chat/history` | Read or clear your conversation. |
