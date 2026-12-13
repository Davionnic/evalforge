"""Realistic AI engineering benchmark datasets, prompt versions, and seed evaluation runs."""

from __future__ import annotations

import asyncio

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from evalforge.db.models import Dataset, PromptTemplate, TestCase
from evalforge.engine.runner import EvalRunner
from evalforge.engine.template import extract_variables

INVOICE_SCHEMA = {
    "type": "object",
    "required": ["vendor", "invoice_number", "total_amount", "currency"],
    "properties": {
        "vendor": {"type": "string", "minLength": 1},
        "invoice_number": {"type": "string", "minLength": 1},
        "total_amount": {"type": "number", "minimum": 0},
        "currency": {"type": "string", "enum": ["USD", "EUR", "GBP", "PHP"]},
    },
    "additionalProperties": False,
}


async def seed_demo_data(db: Session, *, run_initial_evals: bool = True) -> bool:
    """Populate realistic datasets, versioned prompts, and baseline runs if DB is empty.

    Returns ``True`` if seeding occurred, ``False`` if data already existed.
    """
    existing = db.scalar(select(func.count(Dataset.id))) or 0
    if existing > 0:
        return False

    # 1. Datasets + Test Cases
    rag_ds = Dataset(
        name="rag-policy-qa",
        description="Grounded enterprise SaaS policy Q&A benchmark testing citation faithfulness and refusal boundaries.",
        domain="rag",
        tags=["rag", "faithfulness", "enterprise-qa"],
    )
    db.add(rag_ds)
    db.flush()

    rag_cases = [
        TestCase(
            dataset_id=rag_ds.id,
            name="Refund window for annual plans",
            input_vars={"question": "What is the refund window for annual Pro subscriptions?"},
            context=(
                "Section 4.2 Billing Policy: Annual Pro subscriptions are eligible for a full refund "
                "within 14 calendar days of initial purchase. Monthly subscriptions are non-refundable "
                "once the billing cycle begins."
            ),
            expected_output=(
                "Annual Pro subscriptions are eligible for a full refund within 14 calendar days "
                "of initial purchase."
            ),
            metadata_json={"difficulty": "easy"},
        ),
        TestCase(
            dataset_id=rag_ds.id,
            name="SOC 2 audit log retention",
            input_vars={"question": "How long are Enterprise audit logs retained?"},
            context=(
                "Section 7.1 Security & Compliance: Standard workspaces retain security audit logs "
                "for 90 days. Enterprise workspaces retain immutable audit logs for 365 days with "
                "S3 export support."
            ),
            expected_output=(
                "Enterprise workspaces retain immutable security audit logs for 365 days with S3 export support."
            ),
            metadata_json={"difficulty": "easy"},
        ),
        TestCase(
            dataset_id=rag_ds.id,
            name="API rate limit burst policy",
            input_vars={"question": "What happens when a workspace exceeds its API rate limit?"},
            context=(
                "Section 9.3 API Limits: Pro workspaces receive 600 requests per minute. Exceeding "
                "the quota returns HTTP 429 Too Many Requests with a Retry-After header in seconds."
            ),
            expected_output=(
                "Exceeding the 600 requests per minute quota returns HTTP 429 Too Many Requests "
                "with a Retry-After header in seconds."
            ),
            metadata_json={"difficulty": "medium"},
        ),
        TestCase(
            dataset_id=rag_ds.id,
            name="Data residency regions",
            input_vars={"question": "Which cloud regions support EU data residency?"},
            context=(
                "Section 8.4 Data Residency: EU data residency is hosted exclusively in Frankfurt "
                "(eu-central-1) and Dublin (eu-west-1) with encryption at rest using AES-256."
            ),
            expected_output=(
                "EU data residency is supported exclusively in Frankfurt (eu-central-1) and Dublin "
                "(eu-west-1) with AES-256 encryption at rest."
            ),
            metadata_json={"difficulty": "medium"},
        ),
        TestCase(
            dataset_id=rag_ds.id,
            name="SLA uptime credit threshold",
            input_vars={"question": "When do Enterprise customers qualify for SLA service credits?"},
            context=(
                "Section 11.1 Availability SLA: Enterprise plans include a 99.95% monthly uptime "
                "guarantee. Monthly availability below 99.95% qualifies for a 10% service credit, "
                "and below 99.0% qualifies for a 25% credit."
            ),
            expected_output=(
                "Enterprise customers qualify for a 10% service credit if monthly uptime falls below "
                "99.95%, and a 25% credit if availability drops below 99.0%."
            ),
            metadata_json={"difficulty": "medium"},
        ),
        TestCase(
            dataset_id=rag_ds.id,
            name="Edge case: unsupported crypto payments",
            input_vars={"question": "Can we pay Enterprise invoices using Bitcoin?"},
            context=(
                "Section 4.5 Accepted Payment Methods: Invoices may be settled via ACH bank transfer, "
                "wire transfer, or major credit cards (Visa, Mastercard, Amex) in USD or EUR."
            ),
            expected_output=(
                "The provided policy only lists ACH bank transfer, wire transfer, and major credit "
                "cards in USD or EUR; Bitcoin is not supported."
            ),
            metadata_json={"difficulty": "hard"},
        ),
    ]
    db.add_all(rag_cases)

    extract_ds = Dataset(
        name="invoice-json-extraction",
        description="Structured tool-calling benchmark extracting strictly typed invoice fields from unstructured text.",
        domain="extraction",
        tags=["json-schema", "structured-output", "extraction"],
    )
    db.add(extract_ds)
    db.flush()

    extract_cases = [
        TestCase(
            dataset_id=extract_ds.id,
            name="Cloud hosting invoice",
            input_vars={
                "document": (
                    "Invoice #INV-2026-0412 from Northstar Cloud Inc. Amount due: $1,240.50 USD "
                    "for March GPU compute cluster usage."
                )
            },
            expected_output='{"vendor": "Northstar Cloud Inc.", "invoice_number": "INV-2026-0412", "total_amount": 1240.5, "currency": "USD"}',
            expected_schema=INVOICE_SCHEMA,
        ),
        TestCase(
            dataset_id=extract_ds.id,
            name="European SaaS license",
            input_vars={
                "document": (
                    "Helios Observability GmbH — Tax Invoice REF-88219. Total payable: 890.00 EUR "
                    "net 30."
                )
            },
            expected_output='{"vendor": "Helios Observability GmbH", "invoice_number": "REF-88219", "total_amount": 890.0, "currency": "EUR"}',
            expected_schema=INVOICE_SCHEMA,
        ),
        TestCase(
            dataset_id=extract_ds.id,
            name="UK consulting retainer",
            input_vars={
                "document": (
                    "Billed by Alder & Finch Advisory Ltd. Statement ID AF-0094. Total: 4500 GBP."
                )
            },
            expected_output='{"vendor": "Alder & Finch Advisory Ltd", "invoice_number": "AF-0094", "total_amount": 4500.0, "currency": "GBP"}',
            expected_schema=INVOICE_SCHEMA,
        ),
        TestCase(
            dataset_id=extract_ds.id,
            name="API token overage bill",
            input_vars={
                "document": (
                    "VectorPulse Labs Receipt #VP-7731. Usage charge for 18M embeddings: $312.75 USD."
                )
            },
            expected_output='{"vendor": "VectorPulse Labs", "invoice_number": "VP-7731", "total_amount": 312.75, "currency": "USD"}',
            expected_schema=INVOICE_SCHEMA,
        ),
        TestCase(
            dataset_id=extract_ds.id,
            name="Zero-balance credit memo edge case",
            input_vars={
                "document": (
                    "Credit Note #CM-2026-19 issued by Meridian Data Systems. Final Balance Due: 0.00 USD."
                )
            },
            expected_output='{"vendor": "Meridian Data Systems", "invoice_number": "CM-2026-19", "total_amount": 0.0, "currency": "USD"}',
            expected_schema=INVOICE_SCHEMA,
        ),
    ]
    db.add_all(extract_cases)

    triage_ds = Dataset(
        name="support-ticket-triage",
        description="Deterministic intent routing benchmark for classifying incoming engineering support tickets.",
        domain="classification",
        tags=["classification", "routing", "low-latency"],
    )
    db.add(triage_ds)
    db.flush()

    triage_cases = [
        TestCase(
            dataset_id=triage_ds.id,
            name="Production 502 outage",
            input_vars={"ticket": "Our production webhook endpoint started returning 502 errors 5 minutes ago for all users."},
            expected_output="incident_p1",
        ),
        TestCase(
            dataset_id=triage_ds.id,
            name="Double credit card charge",
            input_vars={"ticket": "We were charged twice on our corporate card for invoice #4421."},
            expected_output="billing",
        ),
        TestCase(
            dataset_id=triage_ds.id,
            name="SSO SAML certificate rotation",
            input_vars={"ticket": "Need help uploading our new Okta X.509 SAML signing certificate."},
            expected_output="security_auth",
        ),
        TestCase(
            dataset_id=triage_ds.id,
            name="Python SDK async batch request",
            input_vars={"ticket": "Would love a native async batch streaming helper in the Python SDK."},
            expected_output="feature_request",
        ),
        TestCase(
            dataset_id=triage_ds.id,
            name="Edge case: API key compromised",
            input_vars={"ticket": "A developer accidentally committed a production API key to a public GitHub repo; revoke immediately."},
            expected_output="security_auth",
        ),
    ]
    db.add_all(triage_cases)

    # 2. Versioned Prompt Templates
    def _make_prompt(
        slug: str,
        name: str,
        version: int,
        description: str,
        system_prompt: str,
        user_template: str,
        tags: list[str],
    ) -> PromptTemplate:
        return PromptTemplate(
            slug=slug,
            name=name,
            version=version,
            description=description,
            system_prompt=system_prompt,
            user_template=user_template,
            variables=extract_variables(system_prompt, user_template),
            tags=tags,
        )

    rag_p1 = _make_prompt(
        slug="rag-policy-assistant",
        name="RAG Policy Assistant",
        version=1,
        description="Initial baseline RAG prompt without strict grounding guardrails.",
        system_prompt="You are a helpful support assistant. Answer the user's policy question clearly.",
        user_template="Context:\n{{ context }}\n\nQuestion: {{ question }}\nAnswer:",
        tags=["rag", "baseline"],
    )
    rag_p2 = _make_prompt(
        slug="rag-policy-assistant",
        name="RAG Policy Assistant",
        version=2,
        description="Strict grounded RAG prompt with refusal policy and zero PII leakage.",
        system_prompt=(
            "You are a precise enterprise policy assistant. Answer ONLY using the provided context. "
            "Cite exact figures and dates strictly from the context, and clearly state when an option "
            "is not supported."
        ),
        user_template="Source Context:\n{{ context }}\n\nUser Question: {{ question }}\n\nGrounded Answer:",
        tags=["rag", "strict", "production"],
    )
    extract_p1 = _make_prompt(
        slug="invoice-extractor",
        name="Invoice JSON Extractor",
        version=1,
        description="Strict JSON-only extraction prompt for accounts payable automation.",
        system_prompt=(
            "You are an automated invoice parser. Return JSON only matching the strict target schema "
            "with keys vendor, invoice_number, total_amount, currency. Do not include prose."
        ),
        user_template="Extract invoice fields from the document below:\n\n{{ document }}",
        tags=["extraction", "json-schema"],
    )
    triage_p1 = _make_prompt(
        slug="ticket-classifier",
        name="Support Ticket Classifier",
        version=1,
        description="Low-latency single-label router for incoming support tickets.",
        system_prompt=(
            "Classify the ticket into one exact label: incident_p1, billing, security_auth, "
            "or feature_request. Return only the exact label."
        ),
        user_template="Ticket:\n{{ ticket }}\n\nLabel:",
        tags=["classification", "routing"],
    )

    db.add_all([rag_p1, rag_p2, extract_p1, triage_p1])
    db.commit()

    if not run_initial_evals:
        return True

    # 3. Execute realistic baseline vs candidate runs so Dashboard & Compare pages shine immediately
    runner = EvalRunner()
    await runner.execute_run(
        db,
        name="RAG Baseline (legacy-v1 + prompt v1)",
        dataset=rag_ds,
        prompt=rag_p1,
        provider_name="mock",
        model="evalforge-legacy-v1",
    )
    await runner.execute_run(
        db,
        name="RAG Cost-Optimized (fast-mini + prompt v2)",
        dataset=rag_ds,
        prompt=rag_p2,
        provider_name="mock",
        model="evalforge-fast-mini",
    )
    await runner.execute_run(
        db,
        name="RAG Production Candidate (frontier-v2 + prompt v2)",
        dataset=rag_ds,
        prompt=rag_p2,
        provider_name="mock",
        model="evalforge-frontier-v2",
    )
    await runner.execute_run(
        db,
        name="Invoice Extraction (legacy-v1 baseline)",
        dataset=extract_ds,
        prompt=extract_p1,
        provider_name="mock",
        model="evalforge-legacy-v1",
    )
    await runner.execute_run(
        db,
        name="Invoice Extraction (frontier-v2 candidate)",
        dataset=extract_ds,
        prompt=extract_p1,
        provider_name="mock",
        model="evalforge-frontier-v2",
    )
    await runner.execute_run(
        db,
        name="Ticket Triage Router (fast-mini)",
        dataset=triage_ds,
        prompt=triage_p1,
        provider_name="mock",
        model="evalforge-fast-mini",
    )
    return True


def seed_demo_data_sync(db: Session, *, run_initial_evals: bool = True) -> bool:
    """Synchronous wrapper around ``seed_demo_data`` for CLI usage."""
    return asyncio.run(seed_demo_data(db, run_initial_evals=run_initial_evals))
