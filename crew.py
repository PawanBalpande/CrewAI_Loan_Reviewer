"""
Capstone - Multi-Agent Loan Application Review Assistant
A hierarchical crew (Loan Officer Coordinator + 5 specialists) reviews a
synthetic loan application, grounds compliance/policy checks in a Langflow
RAG flow over the lending policy handbook, and produces a structured,
human-review-required recommendation.

Decision-support only: this system recommends, it does not decide.
See README.md for the full responsible-AI control list.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# --- LangSmith tracing (see course A8) --------------------------------
if os.getenv("LANGSMITH_API_KEY"):
    from langsmith.integrations.otel import OtelSpanProcessor
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.instrumentation.crewai import CrewAIInstrumentor
    from opentelemetry.instrumentation.openai import OpenAIInstrumentor

    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)

    provider.add_span_processor(OtelSpanProcessor())
    CrewAIInstrumentor().instrument(tracer_provider=provider)
    OpenAIInstrumentor().instrument(tracer_provider=provider)
# ------------------------------------------------------------------------

from crewai import Agent, Task, Crew, Process, LLM
from crewai.project import CrewBase, agent, task, crew
from pydantic import BaseModel, Field

from tools import PolicyRAGTool, DTICalculatorTool

# --- Client-side rate limiter for Gemini's free-tier RPM cap -----------
# LLM(model="gemini/...") dispatches to CrewAI's native GeminiCompletion
# class (not the generic litellm-based LLM class), so a subclass override
# of .call() would never actually run. Monkeypatching GeminiCompletion.call
# directly is what actually protects every agent + the manager, since they
# all share this one class under the hood. Google's free tier allows ~15
# requests/minute for gemini-3.1-flash-lite; a 6-role hierarchical crew
# (manager + 5 specialists), each making several calls per task, blows
# through that in seconds without this.
import threading
import time
from collections import deque

from crewai.llms.providers.gemini.completion import GeminiCompletion

_rate_lock = threading.Lock()
_call_times: deque[float] = deque()
_MAX_CALLS_PER_WINDOW = 12
_WINDOW_SECONDS = 60.0
_original_gemini_call = GeminiCompletion.call


def _rate_limited_call(self, *args, **kwargs):
    with _rate_lock:
        now = time.monotonic()
        while _call_times and now - _call_times[0] > _WINDOW_SECONDS:
            _call_times.popleft()
        if len(_call_times) >= _MAX_CALLS_PER_WINDOW:
            time.sleep(_WINDOW_SECONDS - (now - _call_times[0]) + 1)
        _call_times.append(time.monotonic())
    return _original_gemini_call(self, *args, **kwargs)


GeminiCompletion.call = _rate_limited_call
# -------------------------------------------------------------------------

policy_tool = PolicyRAGTool()
dti_tool = DTICalculatorTool()

# All agents + the manager use Gemini: it has reliable native tool calling,
# which the hierarchical manager role and the tool-using specialist agents
# both depend on (see README for why Groq's Llama 3.3 was dropped here).
gemini_llm = LLM(model="gemini/gemini-3.1-flash-lite")


class PolicyCheck(BaseModel):
    rule: str
    result: str


class LoanRecommendation(BaseModel):
    applicant_id: str
    recommendation: str = Field(..., description="Approve, Refer, or Decline")
    risk_rating: str = Field(..., description="low, medium, or high")
    policy_checks: list[PolicyCheck]
    reasons: str
    requires_human_review: bool = True


@CrewBase
class LoanReviewCrew:
    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def intake_agent(self) -> Agent:
        return Agent(config=self.agents_config["intake_agent"], llm=gemini_llm, verbose=True)

    @agent
    def credit_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["credit_analyst"],
            tools=[dti_tool],
            llm=gemini_llm,
            verbose=True,
        )

    @agent
    def kyc_compliance_agent(self) -> Agent:
        return Agent(
            config=self.agents_config["kyc_compliance_agent"],
            tools=[policy_tool],
            llm=gemini_llm,
            verbose=True,
        )

    @agent
    def policy_researcher(self) -> Agent:
        return Agent(
            config=self.agents_config["policy_researcher"],
            tools=[policy_tool],
            llm=gemini_llm,
            verbose=True,
        )

    @agent
    def decision_recommender(self) -> Agent:
        return Agent(config=self.agents_config["decision_recommender"], llm=gemini_llm, verbose=True)

    @task
    def intake_task(self) -> Task:
        return Task(config=self.tasks_config["intake_task"])

    @task
    def credit_risk_task(self) -> Task:
        return Task(config=self.tasks_config["credit_risk_task"])

    @task
    def compliance_task(self) -> Task:
        return Task(config=self.tasks_config["compliance_task"])

    @task
    def policy_research_task(self) -> Task:
        return Task(config=self.tasks_config["policy_research_task"])

    @task
    def decision_task(self) -> Task:
        return Task(
            config=self.tasks_config["decision_task"],
            output_pydantic=LoanRecommendation,
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.hierarchical,
            manager_llm=gemini_llm,
            verbose=True,
        )


if __name__ == "__main__":
    sample_application = {
        "applicant_id": "APP-0001",
        "name": "Jordan Sample",
        "annual_income": 62000,
        "employment_status": "full_time",
        "monthly_debt_payments": 950,
        "requested_amount": 18000,
        "loan_purpose": "car",
        "term_months": 48,
        "credit_score_band": "good",
        "kyc_documents_provided": True,
    }
    result = LoanReviewCrew().crew().kickoff(inputs={"application": sample_application})
    print("\n\n========== FINAL RECOMMENDATION ==========\n")
    print(result)
