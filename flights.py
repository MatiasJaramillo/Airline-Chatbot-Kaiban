"""Flight search.

The mock provider returns JSON in the exact shape of the Amadeus Flight Offers Search
API (GET /v2/shopping/flight-offers, per its official OpenAPI spec): same parameters,
same response fields, same error format. So swapping in a real API client later only
means writing another class with the same `search()` method. Nothing else changes,
because `summarize_offers()` only reads the API format.

Two layers:
1. Provider  -> raw API-format JSON (big, verbose, made for machines)
2. summarize_offers() -> compact JSON for the LLM (small, only what a traveller needs)
"""

import hashlib
import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Protocol
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

SCHEDULE_FILE = Path(__file__).parent / "data" / "flight_schedule.json"
HUBS = ("DEL", "BOM")  # where one-stop connections can be made
MIN_LAYOVER, MAX_LAYOVER = timedelta(hours=1, minutes=15), timedelta(hours=6)
CLASSES = ("ECONOMY", "PREMIUM_ECONOMY", "BUSINESS", "FIRST")
# Included checked bags of the cheapest ("VALUE") fare brand, in kg (illustrative).
CHECKED_BAG_KG = {
    "domestic": {"ECONOMY": 15, "PREMIUM_ECONOMY": 15, "BUSINESS": 30, "FIRST": 40},
    "international": {"ECONOMY": 25, "PREMIUM_ECONOMY": 25, "BUSINESS": 35, "FIRST": 40},
}


class FlightProvider(Protocol):
    """Anything that returns Amadeus-format flight offers (mock or a real HTTP client)."""

    def search(self, origin: str, destination: str, departure_date: str, adults: int = 1,
               travel_class: str = "ECONOMY", non_stop: bool = False, max_results: int = 10) -> dict: ...


def api_error(code: int, title: str, detail: str, parameter: str) -> dict:
    """Error body in the Amadeus format."""
    return {"errors": [{"status": 400, "code": code, "title": title, "detail": detail,
                        "source": {"parameter": parameter}}]}


# ---------------------------------------------------------------------------
# Mock provider
# ---------------------------------------------------------------------------
class MockAmadeusProvider:
    """Builds offers from a daily repeating schedule. Deterministic: the same search
    always returns the same prices, so a follow-up question sees consistent data."""

    def __init__(self, schedule_file: Path = SCHEDULE_FILE, today: date | None = None):
        s = json.loads(schedule_file.read_text())
        self.airports, self.aircraft, self.flights = s["airports"], s["aircraft"], s["flights"]
        self._fixed_today = today  # for tests; otherwise "today" moves with the clock

    @property
    def today(self) -> date:
        return self._fixed_today or datetime.now(ZoneInfo("Asia/Kolkata")).date()

    def search(self, origin, destination, departure_date, adults=1,
               travel_class="ECONOMY", non_stop=False, max_results=10) -> dict:
        # Validate like the real API does (same error codes/titles).
        for name, code in (("originLocationCode", origin), ("destinationLocationCode", destination)):
            if not re.fullmatch(r"[A-Z]{3}", code or ""):
                return api_error(477, "INVALID FORMAT", f"{name} must be a 3-letter IATA code", name)
        try:
            day = date.fromisoformat(departure_date)
        except (TypeError, ValueError):
            return api_error(477, "INVALID FORMAT", "departureDate must be YYYY-MM-DD", "departureDate")
        if day < self.today:
            return api_error(425, "INVALID DATE", "Date/Time is in the past", "departureDate")
        if day > self.today + timedelta(days=360):
            return api_error(425, "INVALID DATE", "Date is too far in the future", "departureDate")
        if not isinstance(adults, int) or not 1 <= adults <= 9:
            return api_error(477, "INVALID FORMAT", "adults must be between 1 and 9", "adults")
        if travel_class not in CLASSES:
            return api_error(477, "INVALID FORMAT", f"travelClass must be one of {CLASSES}", "travelClass")

        itineraries = self._direct(origin, destination)
        # Connections only where no direct flight exists: avoids silly detours like
        # BOM -> DEL -> BLR (9h) when BOM -> BLR nonstop takes 1h40.
        if not itineraries and not non_stop:
            itineraries = self._connections(origin, destination, day)
        itineraries = [legs for legs in itineraries
                       if all(travel_class in f["baseFares"] for f in legs)]

        offers = [self._offer(str(i + 1), legs, day, adults, travel_class)
                  for i, legs in enumerate(itineraries)]
        # Like the real API: only flights with a seat for every traveller are offered.
        offers = [o for o in offers if o["numberOfBookableSeats"] >= adults]
        offers.sort(key=lambda o: o["itineraries"][0]["segments"][0]["departure"]["at"])
        offers = offers[:max_results]
        for i, o in enumerate(offers, 1):
            o["id"] = str(i)

        params = {"originLocationCode": origin, "destinationLocationCode": destination,
                  "departureDate": departure_date, "adults": adults,
                  "travelClass": travel_class, "nonStop": str(non_stop).lower(), "max": max_results}
        used = {s["departure"]["iataCode"] for o in offers for s in o["itineraries"][0]["segments"]} | \
               {s["arrival"]["iataCode"] for o in offers for s in o["itineraries"][0]["segments"]}
        planes = {s["aircraft"]["code"] for o in offers for s in o["itineraries"][0]["segments"]}
        return {
            "meta": {"count": len(offers), "links": {
                "self": "https://test.api.amadeus.com/v2/shopping/flight-offers?" + urlencode(params)}},
            "data": offers,
            "dictionaries": {
                "locations": {c: {"cityCode": self.airports[c]["cityCode"],
                                  "countryCode": self.airports[c]["countryCode"]}
                              for c in sorted(used)},
                "aircraft": {c: self.aircraft[c] for c in sorted(planes)},
                "currencies": {"INR": "INDIAN RUPEE"},
                "carriers": {"AI": "AIR INDIA"},
            },
        }

    # -- building blocks ----------------------------------------------------
    def _airports(self, code) -> set[str]:
        """An airport code matches itself; a city code (LON, NYC, GOI) matches all its airports."""
        return {a for a, info in self.airports.items() if code in (a, info["cityCode"])}

    def _direct(self, origin, destination) -> list[list[dict]]:
        froms, tos = self._airports(origin), self._airports(destination)
        return [[f] for f in self.flights if f["from"] in froms and f["to"] in tos]

    def _connections(self, origin, destination, day) -> list[list[dict]]:
        """One-stop itineraries via a hub, if the layover is reasonable."""
        result = []
        for hub in HUBS:
            if hub in self._airports(origin) | self._airports(destination):
                continue
            for [first] in self._direct(origin, hub):
                for [second] in self._direct(hub, destination):
                    arrive = self._times(first, day)[1]
                    # the 2nd flight may leave the same day or the next day
                    for d in (day, day + timedelta(days=1)):
                        layover = self._times(second, d)[0] - arrive
                        if MIN_LAYOVER <= layover <= MAX_LAYOVER:
                            result.append([first, second | {"_date": d}])
        return result

    def _times(self, flight, day) -> tuple[datetime, datetime]:
        """Departure and arrival as timezone-aware datetimes (local time at each airport)."""
        dep = datetime.combine(flight.get("_date", day), datetime.strptime(flight["departs"], "%H:%M").time(),
                               ZoneInfo(self.airports[flight["from"]]["tz"]))
        arr = (dep + timedelta(minutes=flight["durationMin"])).astimezone(
            ZoneInfo(self.airports[flight["to"]]["tz"]))
        return dep, arr

    def _offer(self, offer_id, legs, day, adults, travel_class) -> dict:
        segments, fare_details, base_per_adult = [], [], 0.0
        # Same ticket with an international leg -> international allowance on every leg
        # (this mirrors Air India's real rule, see data/policies/checked-baggage.md).
        scope = "domestic" if all(self._is_domestic(f) for f in legs) else "international"
        for n, f in enumerate(legs, 1):
            dep, arr = self._times(f, day)
            segments.append({
                "departure": {"iataCode": f["from"], "terminal": f["fromTerminal"], "at": local(dep)},
                "arrival": {"iataCode": f["to"], "terminal": f["toTerminal"], "at": local(arr)},
                "carrierCode": "AI", "number": f["number"], "aircraft": {"code": f["aircraft"]},
                "operating": {"carrierCode": "AI"}, "duration": iso_duration(arr - dep),
                "id": str(n), "numberOfStops": 0, "blacklistedInEU": False,
            })
            base_per_adult += f["baseFares"][travel_class] * self._demand(f, day)
            fare_details.append({
                "segmentId": str(n), "cabin": travel_class,
                "fareBasis": f"{travel_class[0]}VAL{f['from']}", "brandedFare": "FIRST" if travel_class == "FIRST" else "VALUE",
                "class": travel_class[0],
                "includedCheckedBags": {"weight": CHECKED_BAG_KG[scope][travel_class], "weightUnit": "KG"},
            })
        if len(legs) > 1:
            base_per_adult *= 0.8  # connections are usually cheaper than the sum of their legs
        first_dep, last_arr = self._times(legs[0], day)[0], self._times(legs[-1], day)[1]

        base = round(base_per_adult) * adults
        taxes = round(base * 0.18)
        total = money(base + taxes)
        per_adult = money((base + taxes) / adults)
        return {
            "type": "flight-offer", "id": offer_id, "source": "GDS",
            "instantTicketingRequired": False, "nonHomogeneous": False, "oneWay": False,
            "lastTicketingDate": day.isoformat(),
            "numberOfBookableSeats": 1 + seed(legs[0]["number"], day) % 9,
            "itineraries": [{"duration": iso_duration(last_arr - first_dep), "segments": segments}],
            "price": {"currency": "INR", "total": total, "base": money(base),
                      "fees": [{"amount": "0.00", "type": "SUPPLIER"}, {"amount": "0.00", "type": "TICKETING"}],
                      "grandTotal": total},
            "pricingOptions": {"fareType": ["PUBLISHED"], "includedCheckedBagsOnly": True},
            "validatingAirlineCodes": ["AI"],
            "travelerPricings": [{
                "travelerId": str(t), "fareOption": "STANDARD", "travelerType": "ADULT",
                "price": {"currency": "INR", "total": per_adult, "base": money(base / adults)},
                "fareDetailsBySegment": fare_details,
            } for t in range(1, adults + 1)],
        }

    def _demand(self, flight, day) -> float:
        """Price multiplier: +/-15% noise per flight and day, pricier when departure is near."""
        noise = 0.85 + (seed(flight["number"], day) % 31) / 100
        days_left = (day - self.today).days
        return noise * (1.3 if days_left < 3 else 1.15 if days_left < 14 else 1.0)

    def _is_domestic(self, flight) -> bool:
        return self.airports[flight["from"]]["countryCode"] == self.airports[flight["to"]]["countryCode"] == "IN"


def seed(*parts) -> int:
    """Stable pseudo-random number (Python's hash() changes between runs, sha256 doesn't)."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest(), 16)


def local(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S")  # Amadeus uses local time without offset


def iso_duration(td: timedelta) -> str:
    minutes = int(td.total_seconds() // 60)
    return f"PT{minutes // 60}H{minutes % 60}M" if minutes % 60 else f"PT{minutes // 60}H"


def money(x: float) -> str:
    return f"{x:.2f}"  # Amadeus sends amounts as strings with 2 decimals


# ---------------------------------------------------------------------------
# API response -> compact summary for the LLM
# ---------------------------------------------------------------------------
def summarize_offers(response: dict) -> str:
    """Reduce an Amadeus response (~2 KB per offer) to the few fields the LLM needs."""
    if "errors" in response:
        e = response["errors"][0]
        return json.dumps({"error": f"{e['title']}: {e.get('detail', '')}"})
    if not response["data"]:
        return json.dumps({"flights": [], "note": "No Air India flights found for this route/date/class."})

    aircraft = response["dictionaries"]["aircraft"]
    flights = []
    for offer in response["data"]:
        itin = offer["itineraries"][0]
        fare = offer["travelerPricings"][0]["fareDetailsBySegment"][0]
        bags = fare["includedCheckedBags"]
        segs = itin["segments"]
        # Layover = next departure - previous arrival (same airport, so local times compare fine).
        layovers = [
            f"{b['departure']['iataCode']} {pretty_timedelta(datetime.fromisoformat(b['departure']['at']) - datetime.fromisoformat(a['arrival']['at']))}"
            for a, b in zip(segs, segs[1:])
        ]
        flights.append({
            "option": int(offer["id"]),
            "stops": len(segs) - 1,
            **({"layovers": layovers} if layovers else {}),
            "total_duration": pretty_duration(itin["duration"]),
            "segments": [{
                "flight": f"{s['carrierCode']} {s['number']}",
                "from": f"{s['departure']['iataCode']} T{s['departure']['terminal']}",
                "departs": s["departure"]["at"].replace("T", " ")[:16],
                "to": f"{s['arrival']['iataCode']} T{s['arrival']['terminal']}",
                "arrives": s["arrival"]["at"].replace("T", " ")[:16],
                "aircraft": aircraft.get(s["aircraft"]["code"], s["aircraft"]["code"]),
            } for s in itin["segments"]],
            "cabin": fare["cabin"].replace("_", " ").title(),
            "fare_brand": fare.get("brandedFare", "").title(),
            "checked_baggage": f"{bags['weight']} {bags['weightUnit'].lower()}" if "weight" in bags
                               else f"{bags.get('quantity')} piece(s)",
            "price_total": f"{offer['price']['currency']} {float(offer['price']['grandTotal']):,.0f}",
            "seats_left": offer["numberOfBookableSeats"],
        })
    return json.dumps({"flights": flights, "note": "Times are local. Prices are for all passengers."})


def pretty_duration(iso: str) -> str:
    h, m = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?", iso).groups()
    return f"{int(h or 0)}h {int(m or 0):02d}m"


def pretty_timedelta(td: timedelta) -> str:
    minutes = int(td.total_seconds() // 60)
    return f"{minutes // 60}h {minutes % 60:02d}m"
