"""Custom tools for the loan review crew."""

import os
import uuid

import requests
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


class PolicyQueryInput(BaseModel):
    question: str = Field(..., description="A question about the lending policy handbook")


class PolicyRAGTool(BaseTool):
    name: str = "Lending Policy Search"
    description: str = (
        "Answer questions using the bank's lending policy handbook "
        "knowledge base built in Langflow. Input: a natural-language "
        "question about DTI thresholds, income minimums, credit bands, "
        "KYC requirements, AML rules, or prohibited purposes."
    )
    args_schema: type[BaseModel] = PolicyQueryInput

    def _run(self, question: str) -> str:
        url = os.environ["LANGFLOW_URL"]
        api_key = os.environ["LANGFLOW_API_KEY"]
        payload = {
            "input_value": question,
            "input_type": "chat",
            "output_type": "chat",
            "session_id": str(uuid.uuid4()),
        }
        headers = {"x-api-key": api_key}
        resp = requests.post(f"{url}?stream=false", json=payload, headers=headers, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return data["outputs"][0]["outputs"][0]["results"]["message"]["text"]


class DTIInput(BaseModel):
    annual_income: float = Field(..., description="Applicant's annual income")
    monthly_debt_payments: float = Field(..., description="Existing monthly debt payments")
    requested_amount: float = Field(..., description="Requested loan amount")
    term_months: int = Field(..., description="Requested loan term in months")
    annual_interest_rate: float = Field(
        0.12, description="Estimated annual interest rate for the new loan, as a decimal (default 0.12)"
    )


class DTICalculatorTool(BaseTool):
    name: str = "DTI Calculator"
    description: str = (
        "Compute the debt-to-income ratio for a loan application, including "
        "an estimated monthly payment for the new requested loan. Input: "
        "annual_income, monthly_debt_payments, requested_amount, term_months, "
        "and optionally annual_interest_rate."
    )
    args_schema: type[BaseModel] = DTIInput

    def _run(
        self,
        annual_income: float,
        monthly_debt_payments: float,
        requested_amount: float,
        term_months: int,
        annual_interest_rate: float = 0.12,
    ) -> str:
        monthly_income = annual_income / 12
        monthly_rate = annual_interest_rate / 12
        if monthly_rate > 0:
            estimated_payment = (
                requested_amount
                * monthly_rate
                / (1 - (1 + monthly_rate) ** (-term_months))
            )
        else:
            estimated_payment = requested_amount / term_months

        total_monthly_debt = monthly_debt_payments + estimated_payment
        dti = (total_monthly_debt / monthly_income) * 100 if monthly_income > 0 else float("inf")

        return (
            f"Estimated new loan payment: ${estimated_payment:.2f}/month. "
            f"Total monthly debt (existing + new): ${total_monthly_debt:.2f}. "
            f"Monthly income: ${monthly_income:.2f}. "
            f"Debt-to-income ratio: {dti:.1f}%."
        )
