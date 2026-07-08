"""
Run the loan review crew against three sample applications chosen to
exercise different outcomes: a clean approve, a compliance-triggered
refer, and a prohibited-purpose decline. See README.md for why each
was designed this way.
"""

import json
import time

from crew import LoanReviewCrew

APPLICATIONS = {
    "likely_approve": {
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
    },
    "likely_refer": {
        "applicant_id": "APP-0002",
        "name": "Morgan Example",
        "annual_income": 150000,
        "employment_status": "full_time",
        "monthly_debt_payments": 800,
        "requested_amount": 45000,
        "loan_purpose": "debt_consolidation",
        "term_months": 36,
        "credit_score_band": "excellent",
        "kyc_documents_provided": True,
    },
    "likely_decline": {
        "applicant_id": "APP-0003",
        "name": "Casey Fictional",
        "annual_income": 80000,
        "employment_status": "full_time",
        "monthly_debt_payments": 500,
        "requested_amount": 10000,
        "loan_purpose": "gambling",
        "term_months": 24,
        "credit_score_band": "good",
        "kyc_documents_provided": True,
    },
}

if __name__ == "__main__":
    results = {}
    for label, application in APPLICATIONS.items():
        print(f"\n\n{'=' * 60}\nRunning: {label} ({application['applicant_id']})\n{'=' * 60}\n")
        crew = LoanReviewCrew().crew()
        output = crew.kickoff(inputs={"application": application})
        results[label] = (
            output.pydantic.model_dump() if output.pydantic else {"raw": output.raw}
        )
        print(f"\n--- {label} result ---")
        print(json.dumps(results[label], indent=2))
        time.sleep(5)  # stay comfortably under the Gemini free-tier RPM limit

    with open("test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n\nAll three results saved to test_results.json")
