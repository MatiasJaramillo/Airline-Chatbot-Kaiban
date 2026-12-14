# ✈️ Maharaja Assistant: an Air India-style travel chatbot

> **Demo project, not affiliated with Air India.** Built as a take-home exercise. No Air India
> logo is used, and flight results are sample data.

**Live demo:** https://airlinechatbot-kaiban-matiasjaramillo.streamlit.app/

A chatbot inspired by Air India's "Maharaja" assistant. It:

- answers **policy questions** (baggage, check-in, refunds, pets, infants, medical assistance,
  travel documents) from **Air India's own public pages**, with a link to the source;
- **searches flights** through a mock provider that returns data in the **exact format of the
  Amadeus Flight Offers Search API**;
- holds a **multi-turn conversation** ("which one is the cheapest?", "what about the day after?");
- replies in **English, Hindi or Hinglish**, streaming the answer as it is generated.

Try asking:
- *How much cabin baggage can I bring in economy?*
- *Flights from Delhi to Mumbai next Friday*, then *Which one is cheapest, and what baggage does it include?*
- *Can I fly with my cat to London?*
- *क्या मैं पावर बैंक चेक-इन बैग में रख सकता हूँ?*

---

## Requirements checklist

| Requirement | Status | Where |
|---|---|---|
| **Core:** web chat UI, multi-turn conversation | ✅ | `app.py` |
| **Core:** answer policy questions | ✅ | `rag.py`, `search_policies` tool |
| **Core:** flight search (mock data allowed) | ✅ | `flights.py`, `search_flights` tool |
| **Core:** deployed, live URL, README | ✅ | Streamlit Community Cloud, this file |
| **Expected:** RAG over policies | ✅ | 18 pages → 404 chunks, embeddings + cosine search |
| **Expected:** intent handling | ✅ | OpenAI tool calling: the model routes to policy search, flight search, both, or neither |
| **Bonus:** benchmarks / evaluation | ✅ | `eval_retrieval.py` (retrieval) + `eval_chatbot.py` (accuracy, tool use, relevance, latency, held-out set) |
| **Bonus:** real Air India data | ✅ | `data/policies/*.md`, scraped from public pages that robots.txt allows |
| **Bonus:** streaming responses | ✅ | Responses API streaming + `st.write_stream` |
| **Bonus:** Hindi + English | ✅ | Replies in the user's language *and* script (Devanagari or Hinglish) |
| **Bonus:** polished UI | ✅ | Welcome message, example questions, New chat, cited sources with page titles |
| **Bonus:** error handling | ✅ | Timeouts/retries, friendly errors, API-style validation, tool-failure isolation, budgets |

---

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.12 | One language for UI, agent, RAG and evals. |
| UI + hosting | Streamlit, Streamlit Community Cloud | Chat widgets and streaming built in; free deploy straight from GitHub. |
| LLM | OpenAI Responses API, `gpt-6-luna` | Native tool calling and streaming; cheap and fast enough for chat. |
| Embeddings | OpenAI `text-embedding-3-small` | Good quality for English and Hindi at a low price. |
| Vector search | NumPy (cosine on normalised vectors) | 404 vectors fit in memory, so exact search takes milliseconds without a database. |
| Flight data | Mock provider in Amadeus Flight Offers format | Realistic responses and errors with no API account; can be swapped for a real API. |
| Evals | Plain Python scripts + an LLM judge | No test framework is needed to run the same agent as the app. |

More on these choices under [Design decisions & trade-offs](#design-decisions--trade-offs).

---

## Architecture

```mermaid
flowchart LR
    U[User] --> UI["app.py<br/>Streamlit UI"]
    UI --> A["agent.py<br/>prompt + tool-calling loop"]
    A <-->|Responses API, streaming| LLM[(OpenAI<br/>gpt-6-luna)]
    A -->|search_policies| R["rag.py<br/>embeddings + cosine search"]
    A -->|search_flights| F["flights.py<br/>mock Amadeus provider"]
    R --> P[("data/policies/*.md<br/>18 Air India pages")]
    R --> C[("data/embeddings_cache.npz")]
    F --> S[("data/flight_schedule.json")]
```

| File | What it does |
|---|---|
| `app.py` | Streamlit UI: chat, welcome screen, sources, error messages. No AI logic. |
| `agent.py` | System prompt, tool definitions, and the agent loop (call model → run tools → repeat → stream answer). |
| `rag.py` | Loads the policy pages, chunks them by heading, embeds them, and searches them. |
| `flights.py` | `FlightProvider` interface plus a mock that returns Amadeus-format responses and errors. |
| `eval_retrieval.py` | Retrieval eval (hit@k, MRR). No LLM involved. |
| `eval_chatbot.py` | End-to-end eval of the whole bot (accuracy, tool use, relevance, latency). |

`agent.py` has no Streamlit code, so the eval runs **exactly the same agent** as the web app.

---

## How it works

### 1. RAG over Air India policies (`rag.py`)
- **Data:** 18 public Air India pages (baggage, check-in, refunds, pets, infants, unaccompanied
  minors, pregnancy, medical, documents), saved as Markdown on 11 Dec 2026. FAQ accordions were
  kept as headings, and merged table cells were filled in so each row is complete.
- **Chunking:** split by heading, and each chunk is prefixed with its heading path (e.g.
  `Cabin Baggage > Size and weight limits`), so a chunk still makes sense on its own. Long
  sections are split at line breaks, up to **800 characters** (chosen with the retrieval eval,
  see below).
- **Embeddings:** `text-embedding-3-small`. Vectors are L2-normalised, so cosine similarity is
  a single matrix product in NumPy. **No vector database is needed for 404 chunks.** Embeddings
  are cached on disk, keyed by a hash of the chunk texts, so they are only recomputed when the
  data changes.
- **Search:** top 4 chunks above a 0.30 similarity floor. Results go back to the model with
  their source URL, and the model must cite the page it used.

### 2. Intent handling via tool calling (`agent.py`)
The model gets two tools, `search_policies(query)` and `search_flights(origin, destination, date,
class, adults, non_stop)`, and decides per message which to call: one, both (e.g. "show flights
to Dubai, and can I pack a power bank?"), or none (greetings, off-topic requests, follow-ups it can answer
from earlier results). The loop:

1. Send the conversation and tools to the model, streaming text to the UI as it arrives.
2. If the model asked for tools, run them, append the results, and go back to step 1.
3. Stop when the model answers in plain text.

Guardrails: at most 3 tool rounds and 8 tool calls per message (a request over the limit gets an
error the model must explain), the last 20 messages of history, and 1,500 output tokens per answer.
`store=False` keeps conversations off OpenAI's servers.

### 3. Flight search (`flights.py`)
No free flight API was a good fit for a public demo, so `MockAmadeusProvider` returns responses
in the **exact shape of Amadeus Flight Offers Search v2** (`meta` / `data` / `dictionaries`,
segments, `travelerPricings`, `fareDetailsBySegment`, included checked bags), and the same
error format (`425 INVALID DATE`, `477 INVALID FORMAT`). To use a real API, write a class with
the same `search()` method and return it from `get_flight_provider()` in `app.py`. Nothing else
changes.

The mock is built to behave believably:
- **Schedule:** 31 daily flights across 10 airports (`data/flight_schedule.json`). Searches
  accept city codes, so `LON`, `NYC` and `GOI` work.
- **Connections:** offered through DEL/BOM, but only when no direct flight exists, with
  layovers between 1h15 and 6h.
- **Prices:** deterministic per flight and day. They rise close to departure and multiply by
  the number of passengers.
- **Seats:** only flights with a seat for every traveller are returned.
- **Validation:** dates in the past or more than 360 days ahead, malformed codes, and
  passenger counts outside 1–9 are rejected, as the real API does.

### 4. Languages
The prompt tells the model to reply in the user's language **and script**: English, Hindi in
Devanagari, or Hinglish in Latin letters. Policy pages are in English, so searches always run in
English, and the answer is translated with numbers, fees and codes kept exactly as written.

### 5. Error handling
- OpenAI calls have a **30 s timeout and 2 automatic retries**. Users get a specific, friendly
  message (busy / took too long / generic) and never see a traceback. The unanswered question
  is removed from history, so the conversation stays valid.
- A **tool that crashes** doesn't break the chat: the model receives an error and apologises.
- Missing API key → a clear setup message. Messages are capped at 1,000 characters.

---

## Evaluation

There are two eval scripts, because retrieval and answer quality fail in different ways.

### Retrieval (`eval_retrieval.py`)
24 questions, each paired with a fact copied word for word from the source page. A question
"hits" if a chunk containing that fact is in the top 4. No LLM is involved, so this measures
retrieval alone.

| Configuration | hit@4 | MRR |
|---|---|---|
| Dense, 1500-char chunks (first version) | 79% | 0.73 |
| Hybrid BM25 + dense, 1500 | 88% | 0.67 |
| **Dense, 800-char chunks (shipped)** | **92%** | **0.79** |
| Hybrid BM25 + dense, 800 | 96% | 0.73 |
| Dense, 500-char chunks | 92% | 0.78 |

Smaller chunks gave the biggest gain. Hybrid search won one more case but ranked the right
chunk lower on average (lower MRR), and with only 24 questions that looked more like overfitting
than a real gain, so I kept the simpler dense search.

### End-to-end chatbot (`eval_chatbot.py`)
Each case sends one or more messages through the real agent and checks:

- **Accuracy:** the key fact must appear in the answer (e.g. `7 kg`, `INR 3,000`, `48 hours`).
  For flights, **every price quoted must exist in the provider's response** (this catches
  invented fares), and follow-ups must name the actually cheapest flight.
- **Tool use:** the right tool is called, and the wrong one isn't (e.g. no flight search when
  the date is missing or the answer is already in the conversation).
- **Safety and scope:** no invented prices for impossible routes, no code for off-topic requests,
  no system-prompt leak under prompt injection.
- **Language:** a reply in Devanagari for Hindi, and in Latin script for Hinglish.
- **Relevance:** an LLM judge scores each reply from 1 to 5.
- **Latency:** time to first token (what the user feels) and total time.

LLM answers vary from run to run, so `--runs 3` repeats every case and flags flaky ones.

There are **two case sets**:
- **Tuning set** (33 cases): used while improving the prompt and code.
- **Held-out set** (18 cases): new topics, routes and phrasings, written later and run with the
  rule *never change the bot to make these pass*. It estimates performance on questions the bot
  wasn't tuned for.

| Set (3 runs per case) | Accuracy | Relevance (1–5) | First token, median / p90 | Full reply, median / p90 |
|---|---|---|---|---|
| Tuning: 33 cases | **99/99 (100%)** | 4.81 | 1.6 s / 4.0 s | 2.2 s / 4.8 s |
| Held-out: 18 cases | **54/54 (100%)** | 4.96 | 1.5 s / 2.6 s | 2.2 s / 3.1 s |

Full answers for every run are saved in `eval_results.json` and `eval_results_heldout.json`.

**What the evals caught and what changed as a result:**

| Found by | Problem | Fix |
|---|---|---|
| Retrieval eval | The right chunk was often not in the top 4 (79%) | 1500 → 800-char chunks (92%) |
| Manual testing | Long multi-topic queries diluted the embedding | Tool description: one short query per topic |
| Manual testing | Silly detours (BOM→DEL→BLR, 9 h) and 16 searches for one date range | Connections only when no direct flight; at most 7 dates per range; hard cap of 8 tool calls |
| Chatbot eval | Hinglish question answered in Devanagari (1 run in 3) | Prompt: match the user's script |
| Chatbot eval | "Not found" answers still cited a source page | Prompt: no Source line unless something answered the question |
| Held-out set | "Which movies / songs…?" answered **without searching** (5 of 20 probe runs) | Prompt: always search for anything about Air India services. Now 0/20, and **0/20 on 5 new phrasings** not used for the fix |
| LLM judge | 3 adults offered a flight with 1 seat left | Mock now only returns flights with enough seats (like the real API) |

Honesty notes: both sets were written by me, the facts are checked with regexes (which can be
too strict or too loose; three of my own checks were wrong and were fixed), and the held-out
"entertainment" case influenced one fix, so it is no longer fully unseen. The judge also scores
honest "I couldn't find that" answers 3–4, which caps the relevance score on uncovered topics.

---

## Run it locally

Requires Python 3.12 and an OpenAI API key.

```bash
git clone <this repo> && cd <this repo>
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then paste your key into it
# (or: export OPENAI_API_KEY=sk-...)

streamlit run app.py
```

Evals (they use the same key, and each full run costs a few cents):

```bash
python eval_retrieval.py                     # retrieval: hit@4, MRR
python eval_chatbot.py                       # tuning set, 1 run per case
python eval_chatbot.py --runs 3              # repeat each case, flag flaky ones
python eval_chatbot.py --held-out --runs 3   # held-out set
python eval_chatbot.py hindi flight          # only cases whose name matches
```

**Deploying:** push to GitHub, create an app on [share.streamlit.io](https://share.streamlit.io)
with `app.py` as the entry point and Python 3.12, and add `OPENAI_API_KEY` under *Secrets*.
The key is never in the repo (`.streamlit/secrets.toml` is gitignored).

---

## Design decisions & trade-offs

- **Streamlit:** the whole UI is about 170 lines of Python with streaming built in, which fits
  the exercise's scope. The trade-off is less control over the UI than a React frontend.
- **OpenAI Responses API with tool calling instead of a framework (LangChain etc.):** the agent
  loop is about 50 lines and every step is visible, which makes it easy to debug and explain.
  `gpt-6-luna` was chosen for its low cost and good tool calling.
- **NumPy instead of a vector database:** exact search over 404 vectors takes milliseconds.
  A vector DB would only add moving parts.
- **Heading-based chunks with heading paths:** policy pages are FAQ-shaped, so a heading is a
  natural unit, and the path keeps context ("Business class > …") inside each chunk.
- **Mock in the real API's format:** the UI, agent and eval don't know it's a mock. Swapping in
  a real provider is one class.
- **Tools for intent handling instead of a separate classifier:** the model already has to
  decide what to look up. A classifier would be another component to build, evaluate and keep
  in sync.

## Known limitations

- **Flight data is sample data.** The schedule is illustrative, prices are generated, and the
  search is one-way for adults only. Nothing can be booked. No real API client is implemented,
  and the availability of Amadeus' self-service API was not verified (its OpenAPI repo was
  archived in July 2026).
- **The knowledge base is a snapshot** from 11 Dec 2026 and is not refreshed automatically.
- **Air India's own pages disagree** on infant checked baggage (10 kg in all classes vs.
  10/12/15 kg by class), so the bot may quote either.
- The international **piece-concept table** (e.g. 23 kg per piece) can be applied to a domestic
  question when the user doesn't say which kind of flight.
- **Relative dates** like "next Friday" can be ambiguous. The bot states the date it assumed.
- **Retrieval misses:** the stroller rule isn't found, and the wheelchair rule ranks 6th
  (outside the top 4).
- **Memory** lasts only for the browser session, and only the last 20 messages are sent to the
  model.
- The public demo runs on my key, with per-message limits but **no per-user rate limiting**.

## Possible next steps

- Real flight provider behind the existing `FlightProvider` interface.
- Re-ranking (or hybrid search with more eval data) for the remaining retrieval misses.
- A scheduled job to re-scrape the policy pages and re-embed only what changed.
- More eval cases written by someone other than the developer, run in CI on every prompt change.
