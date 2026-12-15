"""Same arena, traced with Datadog LLM Observability (ddtrace).

Needs DD_API_KEY and DD_SITE in .env. Runs "agentless": sends straight to
Datadog, so no local Datadog Agent install is needed.
"""
import argparse
import json
import os
from datetime import date
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

load_dotenv()  # before the tracer import, so it sees the keys

from ddtrace.llmobs import LLMObs
from pydantic import BaseModel, ConfigDict
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage, UsageLimits

ML_APP = "ai-model-battle"
# integrations_enabled patches pydantic_ai (agent spans) and the openai /
# anthropic SDKs (LLM spans). The free fake models make no SDK call, so
# Datadog shows the agent span but no LLM child span for them.
LLMObs.enable(ml_app=ML_APP, agentless_enabled=True, integrations_enabled=True,
              api_key=os.getenv("DD_API_KEY"), site=os.getenv("DD_SITE", "datadoghq.com"))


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
def fake(args=None, exc=None):
    def respond(messages, info):
        if exc:
            raise exc
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])
    return FunctionModel(respond, model_name="fake")


GOOD = CASES["clean"][1]
SCENARIOS = {  # name: (fake model, total token limit)
    "bad_type": (fake({**GOOD, "quantity": "a dozen"}), 2500),      # Pydantic rejects the type
    "extra_field": (fake({**GOOD, "discount": 5}), 2500),           # extra="forbid" rejects it
    "wrong_answer": (fake({**GOOD, "quantity": 21}), 2500),         # valid, but factually wrong
    "rate_limited": (fake(exc=ModelHTTPError(429, "fake", {"error": "rate limit"})), 2500),
    "network_down": (fake(exc=ConnectionError("connection reset by peer")), 2500),
    "token_limit": (fake(GOOD), 10),                                 # usage limit exceeded
}


def run(provider, case, model=None, token_limit=2500):
    model, model_id, source, expected = pick_model(provider, case, model)
    agent = Agent(model, output_type=Order, instructions=PROMPT, retries=0,
                  model_settings={"max_tokens": 512, "timeout": 60})
    usage = RunUsage()
    row = dict(provider=provider, model=model_id, case_id=case,
               success=False, wrong_fields=None, error=None)

    with LLMObs.workflow(name=f"arena.extract {provider} {case}") as span:
        LLMObs.annotate(span=span, input_data=source, tags=dict(provider=provider, case_id=case))
        start = perf_counter()
        try:
            with LLMObs.task(name="step.run_sync"):
                result = agent.run_sync(source, usage=usage,
                                        usage_limits=UsageLimits(request_limit=1, total_tokens_limit=token_limit))
            with LLMObs.task(name="step.score"):
                row["output"] = result.output.model_dump(mode="json")
                row["wrong_fields"] = mismatches(result.output, expected)
                row["success"] = not row["wrong_fields"]
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
            # Marks the workflow span as errored, with type, message and stack trace.
            span.set_exc_info(type(exc), exc, exc.__traceback__)
        finally:
            row["latency_ms"] = round((perf_counter() - start) * 1000, 1)
            row["input_tokens"] = usage.input_tokens or None
            row["output_tokens"] = usage.output_tokens or None
            row["requests"] = usage.requests
            if provider not in ("test", "errors"):
                append(dict(event="result", tracer="datadog", **row))
            LLMObs.annotate(span=span, output_data=row,
                            metrics={"input_tokens": row["input_tokens"] or 0,
                                     "output_tokens": row["output_tokens"] or 0})
            # Datadog's equivalent of a Langfuse score: a custom evaluation.
            LLMObs.submit_evaluation(span=LLMObs.export_span(span), ml_app=ML_APP,
                                     label="correct", metric_type="score",
                                     value=1 if row["success"] else 0)
            print(json.dumps(row, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--provider", choices=MODELS)
    p.add_argument("--case", choices=CASES)
    p.add_argument("--errors", action="store_true", help="run free error scenarios")
    args = p.parse_args()
    try:
        if args.errors:
            for name, (model, limit) in SCENARIOS.items():
                run("errors", name, model=model, token_limit=limit)
        elif args.provider and args.case:
            run(args.provider, args.case)
        elif args.provider == "test":
            for c in CASES:
                run("test", c)
        elif not args.provider and not args.case:
            with LLMObs.workflow(name="arena.smoke") as span:
                LLMObs.annotate(span=span, input_data="No AI call made")
        else:
            p.error("Specify both --provider and --case (or just --provider test)")
    finally:
        LLMObs.flush()
