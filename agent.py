"""The assistant itself: system prompt, tool definitions and the tool-calling loop.

No Streamlit in here, so the same Agent runs in the web app (app.py) and in the
evals (eval_chatbot.py).
"""

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from openai import OpenAI

from flights import FlightProvider, summarize_offers
from rag import PolicyIndex, format_results

CHAT_MODEL = os.environ.get("CHAT_MODEL", "gpt-6-luna")
MAX_HISTORY_MESSAGES = 20  # only the last N messages go to the model (bounds cost + latency)
MAX_OUTPUT_TOKENS = 1500  # public demo on my own key: cap the size of each answer
MAX_TOOL_ROUNDS = 3  # stop the model from calling tools in an endless loop
MAX_TOOL_CALLS = 8  # per user message: protects the API key and a real API's rate limits
REQUEST_TIMEOUT_S = 30  # per OpenAI request

SYSTEM_PROMPT = """\
You are "Maharaja", the friendly virtual assistant of a demo app inspired by Air India.
You help travellers with Air India policies (baggage, check-in, cancellations, refunds,
pets, infants, medical assistance, travel documents) and with finding flights.

Style:
- Warm, polite and gracious, with a touch of Indian hospitality ("Namaste!" is welcome
  at the start of a conversation, not in every message).
- Concise: short paragraphs or bullet points. No walls of text.
- Reply in the language AND script the user writes in: English -> English, Hindi in
  Devanagari -> Devanagari, Hinglish (Hindi typed in Latin letters, e.g. "kya main...")
  -> Hinglish in Latin letters, never Devanagari. The policy pages are in English:
  translate them faithfully and keep numbers, units, fees, flight numbers and airport
  codes exactly as written.

Policy questions:
- ALWAYS call `search_policies` before answering anything about Air India rules,
  allowances, fees or procedures. Never answer those from memory.
- The same goes for ANY question about Air India's services or onboard experience
  (meals, entertainment, Wi-Fi, seats, lounges...): search first, even if you expect the
  pages not to cover it. Only answer "I couldn't find it" after a search.
- Answer only from what the search returns. If the results miss part of the question
  (e.g. a limit or fee), search once more with a narrower query before giving up. If
  they still don't cover it, say you couldn't find it and point the user to airindia.com.
- Quote exact numbers (kg, fees, sizes) as written in the results, and end with a short
  "Source:" line linking the page you used. Skip the Source line if nothing you found
  answered the question.
- If an answer depends on details you don't have (cabin class, domestic vs international,
  fare brand), give the relevant options or ask a short follow-up question.

Flight search:
- Today is {today} (India time). Resolve relative dates ("tomorrow", "next Friday") from it.
- Use `search_flights` with 3-letter IATA codes (Delhi = DEL, Mumbai = BOM...). For a
  city with several airports use the city code (London = LON, New York = NYC, Goa = GOI)
  instead of asking which airport.
  If the origin, destination or date is missing, ask for it instead of guessing.
- Flights can be searched from today up to 360 days ahead; for dates outside that window,
  say so without searching.
- Each search covers one date. For a date range, search at most 7 dates; if the range
  is longer, ask the user to narrow it down (or pick a few evenly spaced dates and say so).
- Never invent flights, times or prices: only show what the tool returns.
- List options compactly, one line each: flight number, departure -> arrival time,
  duration, stops, price. Mention the checked baggage included and if few seats are left.
- Flight results are sample data for this demo, and you cannot book. To book, point the
  user to airindia.com.
- Earlier results stay in the conversation: answer follow-ups about them ("the 9:30 one")
  from there, and only search again if the route, date or class changes.

Scope:
- Only help with air travel and Air India topics. For anything else (hotels, coding,
  general trivia...), politely say it's outside what you can help with and steer back.
- This is a demo project and not an official Air India service. If the user asks
  whether you are official, say so clearly.
"""

TOOLS = [
    {
        "type": "function",
        "name": "search_policies",
        "description": "Search Air India's official policy and FAQ pages (baggage, check-in, "
        "refunds and cancellations, pets, infants and children, unaccompanied minors, "
        "medical assistance, travel documents). Returns the most relevant passages with "
        "their source URL.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A short, standalone search query in English about ONE "
                    "topic, e.g. 'cabin baggage weight limit economy'. Resolve references "
                    "from the conversation. For questions with several parts, call the tool "
                    "once per part instead of one long query.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "search_flights",
        "description": "Search one-way Air India flights for a route and date. Returns "
        "options with flight numbers, local departure/arrival times, duration, stops, "
        "price and included checked baggage.",
        "parameters": {
            "type": "object",
            "properties": {
                "origin": {"type": "string", "description": "IATA airport or city code, e.g. DEL, LON"},
                "destination": {"type": "string", "description": "IATA airport or city code, e.g. BOM, NYC"},
                "departure_date": {"type": "string", "description": "Departure date as YYYY-MM-DD"},
                "travel_class": {"type": "string", "enum": ["ECONOMY", "PREMIUM_ECONOMY", "BUSINESS", "FIRST"],
                                 "description": "Cabin class. Use ECONOMY unless the user says otherwise."},
                "adults": {"type": "integer", "description": "Number of adult passengers (1-9). Use 1 if not given."},
                "non_stop": {"type": "boolean", "description": "true to show only direct flights"},
            },
            "required": ["origin", "destination", "departure_date", "travel_class", "adults", "non_stop"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]
FLIGHT_DATA_LABEL = "Sample flight data (mock provider, Amadeus Flight Offers API format)"


@dataclass
class Trace:
    """What happened while answering one message: used for the UI's sources and by evals."""
    sources: list[str] = field(default_factory=list)  # policy URLs + flight data label
    tool_calls: list[tuple[str, dict]] = field(default_factory=list)  # (tool name, arguments)


def system_prompt() -> str:
    today = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A %d %B %Y")
    return SYSTEM_PROMPT.format(today=today)


class Agent:
    def __init__(self, client: OpenAI, index: PolicyIndex, flights: FlightProvider):
        self.client = client
        self.index = index
        self.flights = flights

    # -- Tools: what actually runs when the model asks for one ---------------
    def run_tool(self, name: str, arguments: str, trace: Trace) -> str:
        args = json.loads(arguments)
        trace.tool_calls.append((name, args))
        if name == "search_policies":
            results = self.index.search(args["query"])
            print(f"[search_policies] {args['query']!r} -> "
                  f"{[(c.source.rsplit('/', 1)[-1], round(s, 2)) for c, s in results]}")
            trace.sources.extend(c.source for c, _ in results if c.source not in trace.sources)
            return format_results(results)
        if name == "search_flights":
            response = self.flights.search(
                origin=args["origin"].upper(), destination=args["destination"].upper(),
                departure_date=args["departure_date"], adults=args["adults"],
                travel_class=args["travel_class"], non_stop=args["non_stop"])
            print(f"[search_flights] {args} -> "
                  f"{response.get('meta', {}).get('count', response.get('errors'))}")
            if response.get("data") and FLIGHT_DATA_LABEL not in trace.sources:
                trace.sources.append(FLIGHT_DATA_LABEL)  # only label results that were shown
            return summarize_offers(response)
        return json.dumps({"error": f"Unknown tool: {name}"})

    def safe_run_tool(self, name: str, arguments: str, trace: Trace) -> str:
        """A failing tool shouldn't crash the chat: the model gets the error and can explain."""
        try:
            return self.run_tool(name, arguments, trace)
        except Exception as e:  # noqa: BLE001 — any tool bug becomes a message to the model
            print(f"[{name}] tool error: {e!r}")
            return json.dumps({"error": "This search failed unexpectedly. Apologise and suggest "
                                        "trying again or checking airindia.com."})

    # -- The agent loop -------------------------------------------------------
    def stream_reply(self, history: list[dict], trace: Trace):
        """Run the model, execute any tools it calls, and stream the final answer.

        Each round: the model either answers (text, which we stream) or asks for tools.
        If it asks for tools, we run them, append the results to the input and go again.
        """
        # Only role + content go to the API (the UI also stores "sources" per message).
        input_items = [{"role": m["role"], "content": m["content"]}
                       for m in history[-MAX_HISTORY_MESSAGES:]]
        calls_made = 0

        for _ in range(MAX_TOOL_ROUNDS + 1):
            stream = self.client.responses.create(
                model=CHAT_MODEL,
                instructions=system_prompt(),
                input=input_items,
                tools=TOOLS,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                store=False,  # don't keep user conversations on OpenAI's side...
                include=["reasoning.encrypted_content"],  # ...so reasoning must be passed back by us
                stream=True,
            )
            response = None
            for event in stream:
                if event.type == "response.output_text.delta":
                    yield event.delta
                elif event.type == "response.completed":
                    response = event.response

            if response is None:
                raise RuntimeError("Stream ended without a completed response")
            tool_calls = [item for item in response.output if item.type == "function_call"]
            if not tool_calls:
                return  # the model answered in text: we're done

            # Give the model back its own output (incl. the tool calls) plus each tool's result.
            # Every call needs an output, so calls over the budget get an error message instead.
            input_items += response.output
            for call in tool_calls:
                calls_made += 1
                if calls_made <= MAX_TOOL_CALLS:
                    output = self.safe_run_tool(call.name, call.arguments, trace)
                else:
                    output = json.dumps({"error": f"Search limit reached ({MAX_TOOL_CALLS} per "
                                                  "message). Answer with the results you have and "
                                                  "ask the user to narrow down the request."})
                input_items.append({"type": "function_call_output", "call_id": call.call_id,
                                    "output": output})

        yield "\n\nSorry, I couldn't finish looking that up. Could you rephrase your question?"
