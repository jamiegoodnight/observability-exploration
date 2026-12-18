"""Prompt comparison with Pydantic Evals, reported to Logfire.

    python arena_logfire_evals.py

The Pydantic answer to Langfuse experiments: the four emails become eval
cases, each prompt version is one experiment, and the second report is
printed against the first as a baseline. Both experiments appear in Logfire.

Free only: the "model" is a script, so there are no AI calls. It is written to
fall for the two tricky emails unless the prompt covers them. That makes the
prompt comparison a demo of Pydantic Evals, not evidence about any real model.
"""
from dataclasses import dataclass
from datetime import date

from dotenv import load_dotenv

load_dotenv()  # before the tracer import, so it sees the keys

import logfire
from pydantic import BaseModel, ConfigDict
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EqualsExpected, EvaluationReason, Evaluator, EvaluatorContext

logfire.configure(service_name="ai-model-battle", send_to_logfire="if-token-present")
logfire.instrument_pydantic_ai()


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer: str | None
    company: str | None
    product: str | None
    quantity: int | None
    unit_price: float | None
    delivery_date: date | None


BASIC = "Extract the current order into the schema. Use null for missing values."
PROMPTS = {
    "basic": BASIC,
    "improved": BASIC + " Use explicit revisions and ignore unrelated orders.",
}

# Synthetic data only: Logfire records prompts and outputs.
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


def scripted_model(messages, info: AgentInfo):
    """Right answers, except it needs the improved prompt for the tricky emails."""
    request = messages[-1]
    source = request.parts[-1].content
    case = next(name for name, (text, _) in CASES.items() if text == source)
    answer = dict(CASES[case][1])
    if "explicit revisions" not in (request.instructions or ""):
        answer.update({"revision": dict(quantity=20),
                       "noise": dict(product="cables", quantity=40)}.get(case, {}))
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)])


@dataclass
class FieldsCorrect(Evaluator):
    """Share of the six fields that match, with the wrong ones named.

    EqualsExpected (also used) only says pass or fail; this shows how close it got.
    """

    def evaluate(self, ctx: EvaluatorContext) -> EvaluationReason:
        norm = lambda v: v.strip().lower() if isinstance(v, str) else v
        got, want = ctx.output.model_dump(), ctx.expected_output.model_dump()
        wrong = [k for k in want if norm(got[k]) != norm(want[k])]
        return EvaluationReason(value=1 - len(wrong) / len(want),
                                reason=f"wrong: {', '.join(wrong)}" if wrong else "all fields match")


dataset = Dataset(
    name="arena-orders",
    cases=[Case(name=case, inputs=source, expected_output=Order.model_validate(expected))
           for case, (source, expected) in CASES.items()],
    evaluators=[EqualsExpected(), FieldsCorrect()],
)


if __name__ == "__main__":
    try:
        reports = {}
        for label, prompt in PROMPTS.items():
            agent = Agent(FunctionModel(scripted_model, model_name="fake"), output_type=Order,
                          instructions=prompt, retries=0)

            def extract(source: str) -> Order:
                return agent.run_sync(source).output

            reports[label] = dataset.evaluate_sync(extract, name=f"prompt-{label}", progress=False)

        reports["basic"].print(include_reasons=True)
        print("\nimproved prompt, compared with basic as the baseline:")
        reports["improved"].print(baseline=reports["basic"], include_reasons=True)
    finally:
        logfire.shutdown()
