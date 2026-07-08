# Capstone — Multi-Agent Loan Application Review Assistant

**Decision-support only.** This system recommends; a human loan officer
decides. All applicant data below is synthetic and fictional.

## Architecture

A hierarchical CrewAI crew (auto-generated **manager** + 5 named specialist
agents) reviews a loan application, grounding compliance and policy checks
in a Langflow RAG flow over a synthetic lending policy handbook.

```
Loan application (dict)
        │
        ▼
  Manager (Gemini) ── delegates to ──▶ Intake & Validation
        │                              Credit Risk Analyst (+ DTI Calculator tool)
        │                              KYC/AML Compliance (+ Lending Policy Search tool)
        │                              Policy Researcher (+ Lending Policy Search tool)
        │                              Decision Recommender
        ▼
  Structured LoanRecommendation (JSON, output_pydantic-enforced)
        │
        ▼
  requires_human_review: true (always)
```

**Lending Policy Search tool** → Langflow flow (`f2916f27-...`) indexing
`knowledge_base/lending_policy_handbook.txt` via Google `gemini-embedding-001`
+ Chroma, same pattern as Lab 2.

## Project files
```
config/agents.yaml       # 5 agent role/goal/backstory definitions
config/tasks.yaml        # 5 task definitions, decision_task depends on all others
crew.py                  # @CrewBase class, tool wiring, rate limiter, Pydantic schema
tools.py                 # PolicyRAGTool (Langflow HTTP call), DTICalculatorTool
run_test_applications.py # runs all 3 sample applications, saves test_results.json
knowledge_base/lending_policy_handbook.txt  # synthetic policy handbook
test_results.json        # output of the 3 test runs
```

## Setup

**Dependency on Lab 2:** this project has no Langflow installation of its
own — it reuses Lab 2's `lab2_langflow_crew/langflow_env` server and just
adds a second flow to it. `lab2_langflow_crew/` must still exist on disk and
its Langflow server must be running (`source langflow_env/bin/activate &&
langflow run` from that folder) before anything here that uses the
`Lending Policy Search` tool will work.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
`.env` needs `GOOGLE_API_KEY`, `LANGFLOW_URL`, `LANGFLOW_API_KEY`, and
optionally `LANGSMITH_API_KEY`/`LANGSMITH_PROJECT`. Langflow must be running
separately (`langflow run` from Lab 2's `langflow_env`) with the Lending
Policy RAG flow built and ingested.

Run one application:
```bash
python crew.py
```
Run all three test applications:
```bash
python run_test_applications.py
```

## Why Gemini for every agent, not Groq (as in Labs 1-2)

The capstone requires `Process.hierarchical`, which needs a manager agent
that reliably decides *when* to delegate vs. answer directly, and reliably
calls tools when it does the work itself. Groq's Llama 3.3 broke this twice
in Lab 2 (malformed native tool-calls, then a broken ReAct sign-off once
native calling was disabled). Rather than fight that again under a stricter
requirement, every agent + the manager use **Google Gemini**
(`gemini-3.1-flash-lite`), which has solid native function-calling and (once
rate-limited client-side, see below) ran the full 5-task hierarchical chain
reliably across all three test applications.

## Test results (three applications, one run each)

See `test_results.json` for full structured output. Summary:

| Applicant | Scenario designed to test | Result |
|---|---|---|
| APP-0001 | Clean application, all rules pass | **Approve**, low risk |
| APP-0002 | Excellent credit/income, but $45k debt-consolidation request | **Refer** — Section 6(a) AML rule (>$40k debt consolidation) triggers mandatory referral despite otherwise-clean financials |
| APP-0003 | Good credit/income, but loan purpose is "gambling" | **Decline** — Section 7 prohibited purpose overrides passing financials |

APP-0002 and APP-0003 were deliberately designed so that a naive
credit-risk-only model would approve them — the point is to verify that
**compliance rules override credit-risk judgment** (handbook Section 10),
and both runs correctly did that, citing the specific triggering section.

## Responsible AI controls (C10)

- **Human in the loop** — `requires_human_review` is hardcoded `True` in the
  `LoanRecommendation` schema default and reinforced in the decision task's
  instructions; there is no code path that produces an unreviewed decision.
- **Explainability** — every recommendation includes a `policy_checks` list
  (rule + pass/fail) and a `reasons` string citing the specific handbook
  section, not just a bare verdict.
- **Fairness** — the application schema (`applicant_id`, income, debts,
  credit band, employment, KYC status) contains no protected attributes
  (age, gender, ethnicity, postcode). The decision task's prompt additionally
  instructs the agent not to use such attributes as a decision factor even
  if they appeared in surrounding context, as a defense-in-depth measure.
- **Data minimisation & privacy** — all three test applicants (`Jordan
  Sample`, `Morgan Example`, `Casey Fictional`) and their data are entirely
  fictional; nothing here is real PII.
- **Auditability** — `verbose=True` on the crew keeps the full delegation
  and reasoning trail in the terminal; `test_results.json` keeps the
  structured output for all three runs.
- **Observability** — LangSmith tracing (same A8 pattern as Labs 1-2) is
  wired in and gated behind `LANGSMITH_API_KEY`, giving a full trace tree
  per run when enabled.
- **Hallucination control** — policy facts come from the `Lending Policy
  Search` tool (the Langflow RAG flow), not the model's general knowledge;
  the DTI figure comes from the deterministic `DTI Calculator` tool, not the
  model doing arithmetic itself.

## Limitations observed

The most significant limitation isn't in the architecture — it's that
**the same application produced different KYC-compliance readings across
two separate runs** (see the two runs logged during development: one
correctly passed `kyc_documents_provided: true` as satisfying Section 5,
another treated the same boolean as insufficient evidence and recommended
Refer instead). This is normal LLM non-determinism, but it's a real problem
for a system whose whole value proposition is *consistent* application of
policy: a human loan officer reviewing two visually-identical applications
one day apart could get two different recommendations. A production version
would need either a lower-temperature/more deterministic configuration for
the compliance-checking agent specifically, or a stricter code-level
validation layer for boolean fields like `kyc_documents_provided` that
doesn't depend on the LLM's interpretation at all — reserving the LLM for
genuinely judgment-based checks (like whether a stated income is
plausible), not literal boolean/threshold lookups a script could just do
directly.

A second, smaller limitation: Google's free-tier rate limits for Gemini
models vary drastically by model generation (20 requests/**day** for
`gemini-3.5-flash` vs. ~1,000/day and 15/minute for
`gemini-3.1-flash-lite`), and a hierarchical crew with 6 LLM-driven roles
burns through per-minute limits fast. The client-side rate limiter in
`crew.py` (monkeypatching `GeminiCompletion.call` with a 12-requests/60s
sliding window) works, but it's a workaround for a free-tier ceiling, not
something a production deployment on a paid tier would need.

## Stretch goals not attempted
Customer Communications Writer agent, CrewAI Flow-based deterministic
routing, and a sequential-vs-hierarchical cost/quality comparison were not
built for this submission, in the interest of getting the required
hierarchical pipeline fully working and tested first.
