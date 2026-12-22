"""Arena traced with Pydantic Logfire. Needs LOGFIRE_TOKEN in .env (else prints to console)."""
import argparse
import json
import os
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

load_dotenv()  # before the tracer import, so it sees the keys

import logfire
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, ConfigDict
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage, UsageLimits

# Sends to Logfire only when LOGFIRE_TOKEN is set; otherwise prints spans to the console.
logfire.configure(service_name="ai-model-battle", send_to_logfire="if-token-present")
logfire.instrument_pydantic_ai()
# Jamie Note: Auto-span'ing via OpenTelemetry


# Synthetic data only: the tracer records prompts and outputs.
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


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer: str | None
    company: str | None
    product: str | None
    quantity: int | None
    unit_price: float | None
    delivery_date: date | None


PROMPT = (
    "Extract the current order into the schema. "
    "Use null for missing values. Do not guess or calculate. "
    "Use explicit revisions and ignore unrelated orders. "
    "Normalize full dates to YYYY-MM-DD."
)

# "test" is free and offline: Pydantic AI's TestModel fakes the LLM but still
# produces the full agent/model-request span tree.
MODELS = {
    "test": None,
    "openai": "openai:" + os.getenv("OPENAI_MODEL", "gpt-6.2-sol"),
    "anthropic": "anthropic:" + os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
}
PAID_LIMIT = 10  # hard cap on paid attempts for the whole project, shared by all three scripts via attempts.jsonl
LEDGER = Path("attempts.jsonl")


def append(row):
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def reserve(provider, case):
    """Count a paid attempt *before* calling the API, so crashes still count."""
    rows = LEDGER.read_text().splitlines() if LEDGER.exists() else []
    paid = sum(1 for r in rows if json.loads(r).get("event") == "start")
    if paid >= PAID_LIMIT:
        raise SystemExit(f"{PAID_LIMIT}-attempt project limit reached.")
    append(dict(event="start", provider=provider, case=case))


def mismatches(got: Order, want: Order):
    """Field-level diff; strings compared case-insensitively."""
    norm = lambda v: v.strip().lower() if isinstance(v, str) else v
    g, w = got.model_dump(), want.model_dump()
    return [k for k in w if norm(g[k]) != norm(w[k])]


def pick_model(provider, case, model=None):
    """Return (model, model_id, source_text, expected Order)."""
    source, expected = CASES.get(case, CASES["clean"])  # error scenarios reuse "clean"
    expected = Order.model_validate(expected)
    if model is not None:
        return model, "fake", source, expected
    if provider == "test":
        return TestModel(custom_output_args=expected.model_dump(mode="json")), "test", source, expected
    reserve(provider, case)
    return MODELS[provider], MODELS[provider], source, expected


# --- Free error scenarios: a scripted fake model (FunctionModel), no API calls. ---
def fake(args=None, exc=None, then=None):
    """Scripted model. With `then`, it answers `args` first and `then` on any retry."""
    def respond(messages, info):
        if exc:
            raise exc
        retrying = then is not None and any(isinstance(m, ModelResponse) for m in messages)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, then if retrying else args)])
    return FunctionModel(respond, model_name="fake")


GOOD = CASES["clean"][1]
SCENARIOS = {  # name: (fake model, total token limit, retries allowed)
    "bad_type": (fake({**GOOD, "quantity": "a dozen"}), 2500, 0),      # Pydantic rejects the type
    "extra_field": (fake({**GOOD, "discount": 5}), 2500, 0),           # extra="forbid" rejects it
    "wrong_answer": (fake({**GOOD, "quantity": 21}), 2500, 0),         # valid, but factually wrong
    "rate_limited": (fake(exc=ModelHTTPError(429, "fake", {"error": "rate limit"})), 2500, 0),
    "network_down": (fake(exc=ConnectionError("connection reset by peer")), 2500, 0),
    "token_limit": (fake(GOOD), 10, 0),                                 # usage limit exceeded
    # Business rules: valid types, but the values break a rule.
    "rule_zero_quantity": (fake({**GOOD, "quantity": 0}), 2500, 0),
    "rule_negative_price": (fake({**GOOD, "unit_price": -180}), 2500, 0),
    "rule_past_date": (fake({**GOOD, "delivery_date": "2020-01-15"}), 2500, 0),
    "rule_too_large": (fake({**GOOD, "quantity": 1200}), 2500, 0),     # 1200 x $180 = $216,000
    "rule_no_customer": (fake({**GOOD, "customer": None}), 2500, 0),
    "rule_blank_product": (fake({**GOOD, "product": "  "}), 2500, 0),
    "rule_price_without_qty": (fake({**GOOD, "quantity": None}), 2500, 0),
    "rule_weekend_delivery": (fake({**GOOD, "delivery_date": "2027-01-16"}), 2500, 0),  # a Saturday
    "rule_too_far_ahead": (fake({**GOOD, "delivery_date": "2028-06-01"}), 2500, 0),
    "rule_several_broken": (fake({**GOOD, "customer": None, "quantity": 0}), 2500, 0),
    # Breaks a rule, gets the rule's message back, and fixes its answer on the retry.
    "rule_retry_fixes": (fake({**GOOD, "delivery_date": "2020-01-15"}, then=GOOD), 2500, 1),
}


# --- Business rules: checked after Pydantic accepts the types. ---
MAX_ORDER_VALUE = 50_000  # larger orders are more likely a misread number
MAX_DAYS_AHEAD = 365      # later dates are more likely a misread year


def rule_results(order: Order):
    """(rule name, passed, message) for every rule."""
    value = (order.quantity or 0) * (order.unit_price or 0)
    when = order.delivery_date
    return [
        ("customer_required", bool(order.customer and order.customer.strip()),
         "customer is missing; every order needs a named contact"),
        ("product_required", bool(order.product and order.product.strip()),
         "product is missing or blank"),
        ("price_needs_quantity", order.unit_price is None or order.quantity is not None,
         "unit_price is set but quantity is missing"),
        ("quantity_positive", order.quantity is None or order.quantity > 0,
         f"quantity must be above 0, got {order.quantity}"),
        ("price_positive", order.unit_price is None or order.unit_price > 0,
         f"unit_price must be above 0, got {order.unit_price}"),
        ("delivery_not_past", order.delivery_date is None or order.delivery_date >= date.today(),
         f"delivery_date {order.delivery_date} is in the past"),
        ("order_value_limit", value <= MAX_ORDER_VALUE,
         f"order value ${value:,.0f} is over ${MAX_ORDER_VALUE:,}; recheck quantity and price"),
        ("delivery_on_weekday", when is None or when.weekday() < 5,
         f"delivery_date {when} is a {when:%A}; we only deliver Monday to Friday" if when else ""),
        ("delivery_within_year", when is None or when <= date.today() + timedelta(days=MAX_DAYS_AHEAD),
         f"delivery_date {when} is more than {MAX_DAYS_AHEAD} days away; recheck the year"),
    ]


def check_rules(order: Order) -> Order:
    """Runs as the agent's output validator. Each rule gets its own span."""
    with logfire.span("rules.check") as rules_span:
        failed = []
        for name, passed, message in rule_results(order):
            with logfire.span("rule {rule}", rule=name, passed=passed) as span:
                if not passed:
                    span.set_level("warn")
                    span.set_attribute("message", message)
                    failed.append(message)
        rules_span.set_attribute("failed_rules", len(failed))
        if failed:
            rules_span.set_level("warn")
            # ModelRetry sends these messages back to the model, if retries are allowed.
            raise ModelRetry("Business rules failed: " + "; ".join(failed))
    return order


def run(provider, case, model=None, token_limit=2500, retries=0):
    model, model_id, source, expected = pick_model(provider, case, model)
    agent = Agent(model, output_type=Order, instructions=PROMPT, retries=retries,
                  model_settings={"max_tokens": 512, "timeout": 60})
    agent.output_validator(check_rules)
    usage = RunUsage()
    row = dict(event="result", benchmark_record=True, provider=provider,
               model=model_id, case_id=case, success=False, wrong_fields=None, error=None)

    with logfire.span("arena.extract {provider} {case_id}", provider=provider, case_id=case) as span:
        start = perf_counter()
        try:
            # Timing spans: gap between step.run_sync and its child "agent run" = event-loop overhead.
            with logfire.span("step.run_sync"):
                result = agent.run_sync(source, usage=usage,
                                        usage_limits=UsageLimits(request_limit=1 + retries, total_tokens_limit=token_limit))
            with logfire.span("step.score"):
                row["output"] = result.output.model_dump(mode="json")
                row["wrong_fields"] = mismatches(result.output, expected)
                row["success"] = not row["wrong_fields"]
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
            # We catch the exception here, so the span would otherwise count as a success.
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, row["error"]))
            span.set_level("error")
            # Error-level log with the full traceback attached.
            logfire.exception("arena.error {error_type}", error_type=type(exc).__name__)
        finally:
            row["latency_ms"] = round((perf_counter() - start) * 1000, 1)
            row["input_tokens"] = usage.input_tokens or None
            row["output_tokens"] = usage.output_tokens or None
            row["requests"] = usage.requests
            if provider not in ("test", "errors"):
                append(row)
            logfire.log("info" if row["success"] else "warn", "arena.result", attributes=row)
            with logfire.span("step.print"):
                print(json.dumps(row, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--provider", choices=MODELS)
    p.add_argument("--case", choices=CASES)
    p.add_argument("--errors", action="store_true", help="run free error scenarios")
    args = p.parse_args()
    try:
        if args.errors:
            for name, (model, limit, retries) in SCENARIOS.items():
                run("errors", name, model=model, token_limit=limit, retries=retries)
        elif args.provider and args.case:
            run(args.provider, args.case)
        elif args.provider == "test":
            for c in CASES:
                run("test", c)
        elif not args.provider and not args.case:
            with logfire.span("arena.smoke"):
                logfire.info("No AI call made")
        else:
            p.error("Specify both --provider and --case (or just --provider test)")
    finally:
        logfire.shutdown()
