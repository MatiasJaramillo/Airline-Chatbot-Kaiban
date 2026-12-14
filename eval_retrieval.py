"""Retrieval eval: does search() put the chunk containing the answer in the top-k?

Each case is a question plus a short fact string copied from the source page.
A case "hits" if any of the top-k chunks contains that fact. No LLM involved,
so this isolates retrieval quality from answer quality (and costs ~nothing).

Run:  python eval_retrieval.py
"""

import os
import time
import tomllib

from openai import OpenAI

from rag import TOP_K, PolicyIndex

# (question, fact that must appear in a retrieved chunk) — facts copied verbatim from data/policies
CASES = [
    # cabin baggage
    ("What's the cabin baggage weight limit in economy?", "7 kg / 15 lb"),
    ("What happens if my cabin bag is over the limit?", "USD 75"),
    ("Is there a fee for an overweight carry-on bag on a domestic flight?", "INR 3000"),
    ("Can I bring a handbag in addition to my cabin bag?", "one small personal item"),
    ("What can I carry in the cabin for my baby?", "up to a total of 5 kg"),
    # checked baggage
    ("How much checked baggage in business class on a domestic flight?", "40kg/88 lb"),
    ("What is the maximum weight of a single checked bag?", "32 kg/70 lb"),
    ("Does my infant get a checked baggage allowance in premium economy?", "12 kg (26 lb) in Premium Economy"),
    ("Can I bring a stroller for my baby?", "collapsible stroller"),
    ("Can I save money by paying for extra baggage in advance?", "save up to *20%"),
    ("Can I bring my golf clubs?", "sports equipment"),
    # restricted items
    ("Can I take a power bank on board?", "2 power banks"),
    # check-in
    ("When does online check-in open?", "opens 48 hours"),
    ("How late can I check in online for an international flight?", "two hours before departure for international"),
    ("Are there self check-in kiosks at the airport?", "Self-service check-in kiosks"),
    ("What ID do I need for a domestic flight?", "Aadhaar"),
    # refunds
    ("What if I miss my flight without cancelling?", "no-show window"),
    # special travel
    ("Can my cat travel in the cabin, and is there a weight limit?", "must not exceed 10 kg"),
    ("At what age is a child an unaccompanied minor?", "5 to 11 years"),
    ("I'm 34 weeks pregnant, can I fly?", "35th week"),
    ("Can I get a bassinet for my baby?", "bassinet"),
    ("Can I travel with my service dog?", "service dog"),
    ("Do wheelchairs count towards my baggage allowance?", "does not count towards the regular baggage allowance"),
    ("What should I do if my baggage is lost?", "PIR"),
]


def norm(s: str) -> str:
    return " ".join(s.lower().split())


def evaluate(index: PolicyIndex, k: int = TOP_K, verbose: bool = True) -> dict:
    hits, reciprocal_ranks, latencies = 0, [], []
    for question, fact in CASES:
        t = time.perf_counter()
        results = index.search(question, k=20)  # look deeper than k to report the rank
        latencies.append(time.perf_counter() - t)
        rank = next((i + 1 for i, (c, _) in enumerate(results) if norm(fact) in norm(c.text)), None)
        hit = rank is not None and rank <= k
        hits += hit
        reciprocal_ranks.append(1 / rank if rank else 0)
        if verbose:
            print(f"{'✅' if hit else '❌'} rank={rank or '>20':>3}  {question}")
    n = len(CASES)
    summary = {
        f"hit@{k}": hits / n,
        "MRR": sum(reciprocal_ranks) / n,  # 1.0 = answer always ranked first
        "median_latency_ms": sorted(latencies)[n // 2] * 1000,
    }
    if verbose:
        print(f"\nhit@{k}: {hits}/{n} = {summary[f'hit@{k}']:.0%}   "
              f"MRR: {summary['MRR']:.2f}   median latency: {summary['median_latency_ms']:.0f} ms")
    return summary


def make_client() -> OpenAI:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:  # fall back to the same secrets file the Streamlit app uses
        with open(".streamlit/secrets.toml", "rb") as f:
            key = tomllib.load(f)["OPENAI_API_KEY"]
    return OpenAI(api_key=key)


if __name__ == "__main__":
    evaluate(PolicyIndex(make_client()))
