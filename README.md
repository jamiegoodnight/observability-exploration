# Logfire battle arena

A small harness for trying out Pydantic Logfire. The "arena" part is only there to give it something to trace.

## Setup (already done)
`.venv` is created and the packages in `requirements.txt` are installed.

## 1. Connect Logfire (free)
1. In Logfire, create the project `ai-model-battle`. Then go to Settings → Write tokens → New token.
2. Copy `.env.example` to `.env` and paste the token into `LOGFIRE_TOKEN`.

## 2. Free runs ($0)
```powershell
.\.venv\Scripts\python arena_logfire.py                   # smoke trace, no AI
.\.venv\Scripts\python arena_logfire.py --provider test   # all 4 cases, fake model
```
In Logfire Live you should see `arena.extract → agent run → chat test` along with `arena.result` events.

## 3. Paid runs (optional, needs API keys with credit)
```powershell
.\.venv\Scripts\python arena_logfire.py --provider openai --case clean
.\.venv\Scripts\python arena_logfire.py --provider anthropic --case clean
```
Paid attempts are capped at 10 in total. `attempts.jsonl` counts them. Don't delete it.

## SQL (Logfire → Explore)
```sql
SELECT attributes->>'model' AS model, COUNT(*) AS attempts,
       AVG((attributes->>'latency_ms')::float) AS avg_ms,
       SUM((attributes->>'input_tokens')::int) AS in_tok,
       SUM((attributes->>'output_tokens')::int) AS out_tok
FROM records WHERE attributes->>'benchmark_record' = 'true'
GROUP BY 1
```

## Langfuse version (`arena_langfuse.py`)
Same cases, same fake models and same error scenarios as `arena_logfire.py`. Each script is standalone (cases, schema and scenarios are copied into each).
1. Sign up at cloud.langfuse.com (free Hobby plan) and create a project. Then go to Settings → API Keys.
2. Fill in `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` in `.env`.
```powershell
.\.venv\Scripts\python arena_langfuse.py --provider test
.\.venv\Scripts\python arena_langfuse.py --errors
```

## Datadog version (`arena_datadog.py`)
Needs `DD_API_KEY` and `DD_SITE` in `.env`. View it under LLM Observability → Traces, filtered to ml_app `ai-model-battle`. ⚠️ This is a paid product after the trial ends.
```powershell
.\.venv\Scripts\python arena_datadog.py --provider test
.\.venv\Scripts\python arena_datadog.py --errors
```

## Langfuse native version (`arena_langfuse_native.py`)
Uses Langfuse's own prompt management, dataset and experiments, with no Pydantic or Pydantic AI code in the script. Validation and the fake model are written by hand, because Langfuse doesn't provide them.
```powershell
.\.venv\Scripts\python arena_langfuse_native.py            # compare two prompt versions
.\.venv\Scripts\python arena_langfuse_native.py --errors   # simulated failures
.\.venv\Scripts\python arena_langfuse_native.py --chat     # customer conversations
.\.venv\Scripts\python arena_langfuse_native.py --grade    # score past runs against a new rule
```
`--chat` runs two three-message conversations. Each message is its own trace, and Langfuse groups them into a session under **Sessions**. In one of them the fake model is scripted to forget an earlier change, so the last message and the whole conversation are scored as wrong.

`--grade` reads the last 30 days of runs back from Langfuse and adds a `ready_to_ship` score to each one: does the order have a quantity, price and delivery date? No model is called. Runs that failed have no order to grade, and runs that already have the score are skipped.

Every order is checked against the same nine business rules as `arena_logfire.py`. In the trace, `rules.check` holds one step per rule, using Langfuse's guardrail type, and broken rules are marked as warnings. `--errors` runs the same 17 scenarios as the Logfire script, so you can open the same failure in both tools. The rule steps make each run larger, which uses more of the Langfuse plan's monthly units.

Every run gets these scores in Langfuse:
- `correct`: 1 if every field is right, otherwise 0.
- `field_quantity`, `field_product` and so on: one per field, with the expected and actual values when it's wrong. Failed runs have no order, so they don't get these.
- `mistake`: the kind of mistake, such as `wrong quantity`, `missed revision` or `broke a business rule`.

Runs with a bad answer also get the right one attached, which Langfuse shows as **Corrected Output**.

In the prompt comparison, the fake model is scripted to miss two emails unless the prompt covers them, so the 50% vs 100% result shows how experiments work. It says nothing about real models.

## Datadog native version (`arena_datadog_native.py`)
The same prompt comparison built from Datadog LLM Observability's own span types, with no Pydantic code. It needs only `DD_API_KEY`. Datadog's stored prompts, datasets and experiments also need an Application key, so the prompts and emails stay in the script. Each prompt version runs as its own session, and each LLM call is tagged with its prompt version. In Datadog, filter LLM Observability by ml_app `ai-model-battle-native`.
```powershell
.\.venv\Scripts\python arena_datadog_native.py            # compare two prompt versions
.\.venv\Scripts\python arena_datadog_native.py --errors   # simulated failures
```

## Pydantic Evals version (`arena_logfire_evals.py`)
Pydantic's counterpart to Langfuse experiments. The four emails are eval cases, each prompt version is one experiment, and the improved prompt's report is printed against the basic one as a baseline. Both experiments are sent to Logfire.
```powershell
.\.venv\Scripts\python arena_logfire_evals.py
```
The fake model is scripted to miss two emails unless the prompt covers them, so the 50% → 100% result shows how evals work. It says nothing about real models.
