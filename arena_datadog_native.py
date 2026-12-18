"""The arena rebuilt on Datadog LLM Observability's own features, with no Pydantic or Pydantic AI code.

    python arena_datadog_native.py            # compare two prompt versions
    python arena_datadog_native.py --errors   # simulated failures

Uses only DD_API_KEY. Datadog's stored prompts, datasets and experiments need an
Application key as well, so here the prompts and emails stay in this file.
Each run is grouped as a session and each LLM call is tagged with its prompt
version, so you compare versions by filtering traces in Datadog.

Free only: the "model" is a script, so there are no AI calls. It is written to
fall for the two tricky emails unless the prompt covers them. That makes the
prompt comparison a demo of Datadog, not evidence about any real model.
"""
import argparse
import json
import os
from datetime import date, datetime

from dotenv import load_dotenv

load_dotenv()  # before Datadog is enabled, so it sees the keys

from ddtrace.llmobs import LLMObs

ML_APP = "ai-model-battle-native"
# integrations_enabled=False: nothing to auto-trace, every span here is created by hand.
LLMObs.enable(ml_app=ML_APP, agentless_enabled=True, integrations_enabled=False,
              api_key=os.getenv("DD_API_KEY"), site=os.getenv("DD_SITE", "datadoghq.com"))

PROMPT_ID = "arena-extract"
BASIC = "Extract the current order as JSON. Use null for missing values. Dates as YYYY-MM-DD."
PROMPTS = {  # label: (version, prompt text)
    "basic": ("1", BASIC),
    "improved": ("2", BASIC + " Use explicit revisions and ignore unrelated orders."),
}

# Synthetic data only: Datadog records prompts and outputs.
CASES = {
    "clean": (
        "Maya Chen at Acme ordered 12 monitors for $180 each. "
        "PO-101. Deliver by 2027-01-15.",
        dict(customer="Maya Chen", company="Acme", product="monitors",
             quantity=12, unit_price=180, delivery_date="2027-01-15"),
    ),
    "missing": (
        "Hi, this is Omar Diaz. Please send eight keyboards. "
        "We have not agreed on pricing or delivery yet.",
        dict(customer="Omar Diaz", company=None, product="keyboards",
             quantity=8, unit_price=None, delivery_date=None),
    ),
    "revision": (
        "Nina Patel at Northwind here. Originally asked for 20 mice, "
        "but change that to 15. Still $30 each. Due 2027-02-01.",
        dict(customer="Nina Patel", company="Northwind", product="mice",
             quantity=15, unit_price=30, delivery_date="2027-02-01"),
    ),
    "noise": (
        "Leo Park at Summit: last month we bought 40 cables. "
        "Today's order is 6 routers at $90 each. Lunch is at noon. "
        "Delivery 2027-02-10.",
        dict(customer="Leo Park", company="Summit", product="routers",
             quantity=6, unit_price=90, delivery_date="2027-02-10"),
    ),
}


# --- What Pydantic did for us: checking the reply. Datadog has no equivalent. ---
FIELDS = {"customer": str, "company": str, "product": str,
          "quantity": int, "unit_price": (int, float), "delivery_date": str}


def validate(reply):
    order = json.loads(reply)
    if order.keys() != FIELDS.keys():
        raise ValueError(f"wrong fields: {sorted(order.keys() ^ FIELDS.keys())}")
    for name, kind in FIELDS.items():
        value = order[name]
        if value is not None and (isinstance(value, bool) or not isinstance(value, kind)):
            raise ValueError(f"{name}: wrong type, got {value!r}")
    if order["delivery_date"] is not None:
        date.fromisoformat(order["delivery_date"])
    return order


# --- What Pydantic AI did for us: fake models and the agent run. ---
def scripted_model(instructions, source):
    """Right answers, except it needs the improved prompt for the tricky emails."""
    case = next(name for name, (text, _) in CASES.items() if text == source)
    answer = dict(CASES[case][1])
    if "explicit revisions" not in instructions:
        answer.update({"revision": dict(quantity=20),
                       "noise": dict(product="cables", quantity=40)}.get(case, {}))
    return json.dumps(answer)


def extract(source, label, model=scripted_model, token_limit=2500):
    version, prompt = PROMPTS[label]
    with LLMObs.agent(name="agent run") as agent:
        LLMObs.annotate(span=agent, input_data=source)
        with LLMObs.llm(name="chat fake", model_name="fake", model_provider="script") as llm:
            reply = model(prompt, source)
            # Word counts stand in for tokens. A real API would report these.
            usage = dict(input_tokens=len((prompt + " " + source).split()), output_tokens=len(reply.split()))
            usage["total_tokens"] = sum(usage.values())
            # prompt= ties this call to a prompt id and version, without storing it in Datadog.
            LLMObs.annotate(span=llm, prompt=dict(id=PROMPT_ID, version=version, template=prompt),
                            input_data=[dict(role="system", content=prompt), dict(role="user", content=source)],
                            output_data=[dict(role="assistant", content=reply)], metrics=usage)
        if usage["total_tokens"] > token_limit:
            raise RuntimeError(f"token limit of {token_limit} exceeded ({usage['total_tokens']} used)")
        order = validate(reply)
        LLMObs.annotate(span=agent, output_data=order)
        return order


def wrong_fields(got, want):
    norm = lambda v: v.strip().lower() if isinstance(v, str) else v
    return [k for k in want if norm(got[k]) != norm(want[k])]


def attempt(name, label, case, session, model=scripted_model, token_limit=2500):
    """One traced attempt, scored. Returns (level, message)."""
    source, expected = CASES[case]
    with LLMObs.workflow(name=name, session_id=session) as span:
        LLMObs.annotate(span=span, input_data=source,
                        tags=dict(prompt_label=label, prompt_version=PROMPTS[label][0], case_id=case))
        try:
            output = extract(source, label, model, token_limit)
            wrong = wrong_fields(output, expected)
            level, message = ("WARNING", f"wrong: {', '.join(wrong)}") if wrong else ("OK", "all fields match")
        except Exception as exc:
            output, level, message = None, "ERROR", f"{type(exc).__name__}: {exc}"
            span.set_exc_info(type(exc), exc, exc.__traceback__)
        LLMObs.annotate(span=span, output_data=output)
        LLMObs.submit_evaluation(span=LLMObs.export_span(span), ml_app=ML_APP, label="correct",
                                 metric_type="score", value=1 if level == "OK" else 0,
                                 tags=dict(prompt_version=PROMPTS[label][0]), reasoning=message)
        return level, message


def run_comparison():
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for label, (version, _) in PROMPTS.items():
        session = f"prompt-{label}-{stamp}"  # one Datadog session per prompt version
        print(f"\n{label} prompt (version {version}), session {session}")
        results = [attempt(f"arena.native {label} {case}", label, case, session) for case in CASES]
        for case, (level, message) in zip(CASES, results):
            print(f"  {case:10} correct={int(level == 'OK')}  {message}")
        print(f"  accuracy: {sum(level == 'OK' for level, _ in results) / len(CASES):.0%}")


# --- Simulated failures, matching the other scripts. ---
def reply_with(**changes):
    return lambda *_: json.dumps({**CASES["clean"][1], **changes})


def fail_with(exc):
    def model(*_):
        raise exc
    return model


SCENARIOS = {  # name: (fake model, total token limit)
    "bad_type": (reply_with(quantity="a dozen"), 2500),
    "extra_field": (reply_with(discount=5), 2500),
    "wrong_answer": (reply_with(quantity=21), 2500),  # valid, but factually wrong
    "rate_limited": (fail_with(RuntimeError("HTTP 429: rate limit")), 2500),
    "network_down": (fail_with(ConnectionError("connection reset by peer")), 2500),
    "token_limit": (reply_with(), 10),
}


def run_errors():
    session = f"errors-{datetime.now():%Y%m%d-%H%M%S}"
    for name, (model, limit) in SCENARIOS.items():
        level, message = attempt(f"arena.native errors {name}", "improved", "clean", session, model, limit)
        print(f"{name:13} {level:8} {message}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--errors", action="store_true", help="run simulated failures")
    args = p.parse_args()
    try:
        run_errors() if args.errors else run_comparison()
    finally:
        LLMObs.flush()  # send everything before exit
