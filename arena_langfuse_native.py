"""The arena rebuilt on Langfuse's own features, with no Pydantic or Pydantic AI code.

    python arena_langfuse_native.py            # compare two prompt versions on a dataset
    python arena_langfuse_native.py --errors   # simulated failures
    python arena_langfuse_native.py --chat     # customer conversations (sessions)
    python arena_langfuse_native.py --grade    # score past runs against a new rule

Free only: the "model" is a script, so there are no AI calls. It is written to
fall for the two tricky emails unless the prompt covers them. That makes the
prompt comparison a demo of Langfuse, not evidence about any real model.

Needs LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL in .env.
"""
import argparse
import json
from collections import Counter
from datetime import date, datetime, timedelta, timezone

from dotenv import load_dotenv

load_dotenv()  # before the client is created, so it sees the keys

from langfuse import Evaluation, EvaluatorInputs, get_client, propagate_attributes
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


def extract(source, prompt, model=scripted_model, token_limit=2500, history=()):
    """history is the earlier messages in a conversation, which the model sees again."""
    messages = [dict(role="system", content=prompt.prompt), *history, dict(role="user", content=source)]
    with langfuse.start_as_current_observation(name="agent run", as_type="agent", input=source) as agent:
        # prompt= links this call to the exact prompt version in Langfuse.
        with langfuse.start_as_current_observation(
                name="chat fake", as_type="generation", model="fake", prompt=prompt,
                input=messages) as generation:
            reply = model(prompt.prompt, source)
            # Word counts stand in for tokens. A real API would report these.
            usage = dict(input=sum(len(m["content"].split()) for m in messages), output=len(reply.split()))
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


# --- Conversations: one trace per message, grouped into a Langfuse session. ---
FIRST = dict(customer="Maya Chen", company="Acme", product="monitors",
             quantity=12, unit_price=180, delivery_date=None)
CHANGED = {**FIRST, "quantity": 15}
DATED = {**CHANGED, "delivery_date": "2027-01-15"}
CHAT = [  # (customer message, the order as it should stand after it)
    ("Maya Chen at Acme here. Please send 12 monitors at $180 each.", FIRST),
    ("Actually, make that 15.", CHANGED),
    ("Please deliver by 2027-01-15.", DATED),
]
CONVERSATIONS = {  # name: the fake model's order after each message
    "remembers": [FIRST, CHANGED, DATED],
    "forgets": [FIRST, CHANGED, {**DATED, "quantity": 12}],  # loses the change to 15
}


def run_chats():
    prompt = get_prompt("improved")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for name, orders in CONVERSATIONS.items():
        session_id = f"chat-{name}-{stamp}"
        history, all_correct = [], True
        print(f"\n{session_id}")
        # Everything started in this block gets the session, user and tags.
        with propagate_attributes(session_id=session_id, user_id="customer-maya", tags=["chat", name]):
            for turn, ((message, expected), order) in enumerate(zip(CHAT, orders), 1):
                reply = json.dumps(order)
                with langfuse.start_as_current_observation(name=f"chat turn {turn}", input=message) as span:
                    output = extract(message, prompt, lambda *_: reply, history=history)
                    wrong = wrong_fields(output, expected)
                    comment = f"wrong: {', '.join(wrong)}" if wrong else "all fields match"
                    span.update(output=output, level="WARNING" if wrong else "DEFAULT",
                                status_message=comment if wrong else None)
                    span.score_trace(name="correct", value=0 if wrong else 1, comment=comment)
                all_correct = all_correct and not wrong
                history += [dict(role="user", content=message), dict(role="assistant", content=reply)]
                print(f"  turn {turn}: {comment}")
        # A score on the whole conversation, not on any single message.
        langfuse.create_score(name="conversation_correct", value=1 if all_correct else 0,
                              session_id=session_id, data_type="BOOLEAN")


# --- Grading past runs: a new rule, applied to runs already stored in Langfuse. ---
GRADE = "ready_to_ship"
NEEDED = ("quantity", "unit_price", "delivery_date")


def already_graded():
    """Ids of runs that have this score. Langfuse would add a second one on a rerun."""
    ids, cursor = set(), None
    while True:
        page = langfuse.api.scores.get_many(name=GRADE, fields="core,subject", limit=100, cursor=cursor)
        ids |= {score.subject.id for score in page.data}
        cursor = page.meta.cursor
        if not cursor:
            return ids


def ready_to_ship(*, output, **_):
    """The new rule: an order can only ship with a quantity, price and delivery date."""
    missing = [name for name in NEEDED if output.get(name) is None]
    return Evaluation(name=GRADE, value=0 if missing else 1, data_type="BOOLEAN",
                      comment=f"missing: {', '.join(missing)}" if missing else "nothing missing")


def grade_past_runs(days=30):
    done, skipped = already_graded(), Counter()

    def read_run(*, item):
        return EvaluatorInputs(input=item.input, output=json.loads(item.output) if item.output else None,
                               metadata=dict(id=item.id))

    def grade(*, output, metadata, **_):
        reason = ("already graded" if metadata["id"] in done
                  else "no order, because the run failed" if output is None else None)
        if reason:
            skipped[reason] += 1
            return []  # no score
        return ready_to_ship(output=output)

    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    result = langfuse.run_batched_evaluation(
        mapper=read_run, evaluators=[grade], filter=json.dumps([
            dict(type="string", column="name", operator="=", value="agent run"),
            dict(type="datetime", column="startTime", operator=">=", value=since)]))

    graded = [e for evaluations in result.item_evaluations.values() for e in evaluations]
    print(f"Found {result.total_items_fetched} runs from the last {days} days")
    print(f"  graded: {len(graded)}, of which {sum(e.value for e in graded)} are ready to ship")
    for comment, count in Counter(e.comment for e in graded if not e.value).most_common():
        print(f"    {count} {comment}")
    for reason, count in skipped.items():
        print(f"  skipped: {count} {reason}")
    if not result.completed or result.total_items_failed or result.total_evaluations_failed:
        print(f"  WARNING: some runs were not graded: {result.error_summary}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--errors", action="store_true", help="run simulated failures")
    p.add_argument("--chat", action="store_true", help="run customer conversations")
    p.add_argument("--grade", action="store_true", help="score past runs against a new rule")
    args = p.parse_args()
    try:
        if args.errors:
            run_errors()
        elif args.chat:
            run_chats()
        elif args.grade:
            grade_past_runs()
        else:
            run_experiments()
    finally:
        langfuse.shutdown()  # send everything before exit
