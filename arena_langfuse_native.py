"""The arena rebuilt on Langfuse's own features, with no Pydantic or Pydantic AI code.

    python arena_langfuse_native.py            # compare two prompt versions on a dataset
    python arena_langfuse_native.py --errors   # simulated failures

Free only: the "model" is a script, so there are no AI calls. It is written to
fall for the two tricky emails unless the prompt covers them. That makes the
prompt comparison a demo of Langfuse, not evidence about any real model.

Needs LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL in .env.
"""
import argparse
import json
from datetime import date, datetime

from dotenv import load_dotenv

load_dotenv()  # before the client is created, so it sees the keys

from langfuse import Evaluation, get_client
from langfuse.api import NotFoundError

langfuse = get_client()

DATASET = "arena-orders"
PROMPT_NAME = "arena-extract"
BASIC = "Extract the current order as JSON. Use null for missing values. Dates as YYYY-MM-DD."
PROMPTS = {  # Langfuse label: prompt text
    "basic": BASIC,
    "improved": BASIC + " Use explicit revisions and ignore unrelated orders.",
}

# Synthetic data only: Langfuse records prompts and outputs.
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


# --- What Pydantic did for us: checking the reply. Langfuse has no equivalent. ---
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


def extract(source, prompt, model=scripted_model, token_limit=2500):
    with langfuse.start_as_current_observation(name="agent run", as_type="agent", input=source) as agent:
        # prompt= links this call to the exact prompt version in Langfuse.
        with langfuse.start_as_current_observation(
                name="chat fake", as_type="generation", model="fake", prompt=prompt,
                input=[dict(role="system", content=prompt.prompt),
                       dict(role="user", content=source)]) as generation:
            reply = model(prompt.prompt, source)
            # Word counts stand in for tokens. A real API would report these.
            usage = dict(input=len((prompt.prompt + " " + source).split()), output=len(reply.split()))
            generation.update(output=reply, usage_details=usage)
        total = sum(usage.values())
        if total > token_limit:
            raise RuntimeError(f"token limit of {token_limit} exceeded ({total} used)")
        order = validate(reply)
        agent.update(output=order)
        return order


def wrong_fields(got, want):
    norm = lambda v: v.strip().lower() if isinstance(v, str) else v
    return [k for k in want if norm(got[k]) != norm(want[k])]


# --- Langfuse's own features: prompts, dataset, experiments. ---
def get_prompt(label):
    """Fetch the prompt from Langfuse, creating it the first time only."""
    try:
        return langfuse.get_prompt(PROMPT_NAME, label=label)
    except NotFoundError:
        langfuse.create_prompt(name=PROMPT_NAME, prompt=PROMPTS[label], labels=[label])
        return langfuse.get_prompt(PROMPT_NAME, label=label)


def get_dataset():
    """Upload the four emails. Fixed ids mean reruns update them, not duplicate them."""
    langfuse.create_dataset(name=DATASET, description="Four synthetic purchase-order emails")
    for case, (source, expected) in CASES.items():
        langfuse.create_dataset_item(dataset_name=DATASET, id=f"{DATASET}-{case}", input=source,
                                     expected_output=expected, metadata=dict(case_id=case))
    return langfuse.get_dataset(DATASET)


def correct(*, output, expected_output, **_):
    wrong = wrong_fields(output, expected_output)
    return Evaluation(name="correct", value=0 if wrong else 1,
                      comment=f"wrong: {', '.join(wrong)}" if wrong else "all fields match")


def accuracy(*, item_results, **_):
    scores = [e.value for r in item_results for e in r.evaluations if e.name == "correct"]
    return Evaluation(name="accuracy", value=sum(scores) / len(CASES))


def run_experiments():
    dataset = get_dataset()
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for label in PROMPTS:
        prompt = get_prompt(label)
        result = dataset.run_experiment(
            name=f"prompt-{label}", run_name=f"{label} {stamp}",
            task=lambda *, item, **_: extract(item.input, prompt),
            evaluators=[correct], run_evaluators=[accuracy],
            metadata=dict(prompt_label=label, prompt_version=str(prompt.version)))
        print(f"\n{label} prompt (version {prompt.version})")
        for r in sorted(result.item_results, key=lambda r: r.item.id):
            for e in r.evaluations:
                print(f"  {r.item.metadata['case_id']:10} {e.name}={e.value}  {e.comment}")
        for e in result.run_evaluations:
            print(f"  {e.name}: {e.value:.0%}")
        print(f"  {result.experiment_url}")


# --- Simulated failures, matching the other three scripts. ---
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
    prompt = get_prompt("improved")
    source, expected = CASES["clean"]
    for name, (model, limit) in SCENARIOS.items():
        with langfuse.start_as_current_observation(name=f"arena.native errors {name}", input=source) as span:
            try:
                output = extract(source, prompt, model, limit)
                wrong = wrong_fields(output, expected)
                level, message = ("WARNING", f"wrong: {', '.join(wrong)}") if wrong else ("DEFAULT", None)
            except Exception as exc:
                output, level, message = None, "ERROR", f"{type(exc).__name__}: {exc}"
            span.update(output=output, level=level, status_message=message)
            span.score_trace(name="correct", value=1 if level == "DEFAULT" else 0)
            print(f"{name:13} {level:8} {message}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--errors", action="store_true", help="run simulated failures")
    args = p.parse_args()
    try:
        run_errors() if args.errors else run_experiments()
    finally:
        langfuse.shutdown()  # send everything before exit
