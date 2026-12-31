import json
import os
import re
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from langchain_core.messages import AIMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompt_values import PromptValue
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator


RouteIntent = Literal["financial_summary", "market_news"]

_FINANCIAL_KEYWORDS = (
    "revenue",
    "net income",
    "income",
    "earnings",
    "eps",
    "quarter",
    "q1",
    "q2",
    "q3",
    "q4",
    "profit",
    "margin",
    "financial",
    "balance sheet",
    "ebitda",
)

_NEWS_KEYWORDS = (
    "news",
    "headline",
    "headlines",
    "sentiment",
    "market",
    "analyst",
    "upgrade",
    "downgrade",
    "media",
    "press",
    "rumor",
)


# ------------------------------------------------------------------------
# 1. Pydantic Models (Strict Data Contracts)
# ------------------------------------------------------------------------


class FinancialSummary(BaseModel):
    """Strict structural contract for quarterly financial summaries.

    Eliminates free-form LLM noise and schema drift before records reach
    FinCorp's downstream automated reporting dashboard.
    """

    company_name: str = Field(
        ...,
        min_length=1,
        description=(
            "Official ticker or registered name of the entity "
            "(e.g., 'FinCorp Inc.', 'TechGlobal Corp', 'AAPL')."
        ),
    )
    quarter: str = Field(
        ...,
        pattern=r"^Q[1-4]\s\d{4}$",
        description=(
            "Fiscal quarter and year referenced in the query. "
            "Must strictly follow the format 'QX YYYY' (e.g., 'Q3 2023')."
        ),
    )
    total_revenue: float = Field(
        ...,
        ge=0.0,
        description=(
            "Total consolidated revenue reported for the specified quarter, "
            "represented as a numeric float in millions (e.g., 12450.50)."
        ),
    )
    net_income: float = Field(
        ...,
        description=(
            "Bottom-line net income reported for the specified quarter, "
            "represented as a numeric float in millions (e.g., 3120.75)."
        ),
    )


class MarketNews(BaseModel):
    """Strict structural contract for aggregated market news synthesis.

    Converts unstructured, noisy news wire copy into a bounded sentiment
    score and an exact top-3 headline list for downstream analytics.
    """

    company_name: str = Field(
        ...,
        min_length=1,
        description=(
            "Target company being analyzed in the market news aggregator "
            "(e.g., 'TechGlobal Corp', 'FinCorp Inc.')."
        ),
    )
    sentiment_score: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description=(
            "Calculated sentiment score derived from the aggregated news. "
            "Must be a float strictly between -1.0 (Highly Negative) and 1.0 (Highly Positive)."
        ),
    )
    top_headlines: List[str] = Field(
        ...,
        min_length=3,
        max_length=3,
        description=(
            "List containing exactly the top 3 most relevant news headlines "
            "impacting the company's market perception."
        ),
    )

    @field_validator("top_headlines")
    @classmethod
    def validate_non_empty_headlines(cls, headlines: List[str]) -> List[str]:
        """Reject blank or whitespace-only headline entries."""
        cleaned = [item.strip() for item in headlines]
        if any(not item for item in cleaned):
            raise ValueError("All entries in top_headlines must be non-empty strings.")
        return cleaned


# ------------------------------------------------------------------------
# 2. Mock Data Retrieval Functions
# ------------------------------------------------------------------------


def _extract_query_text(payload: Union[str, Dict[str, Any]]) -> str:
    """Normalize either a raw query string or pipeline input dict to a query string."""
    if isinstance(payload, dict):
        return str(payload.get("query", "")).strip()
    return str(payload).strip()


def _infer_company_name(query: str, explicit_company: Optional[str] = None) -> str:
    """Resolve the target company from explicit input or fallback query cues."""
    if explicit_company and explicit_company.strip():
        return explicit_company.strip()
    lowered = query.lower()
    if "techglobal" in lowered:
        return "TechGlobal Corp"
    if "aapl" in lowered or "apple" in lowered:
        return "AAPL"
    return "FinCorp Inc."


def fetch_structured_financials(query: Union[str, Dict[str, Any]]) -> str:
    """Mock document loader simulating FinCorp's structured financial database."""
    query_text = _extract_query_text(query)
    lowered = query_text.lower()
    if "techglobal" in lowered or "q2 2023" in lowered:
        return (
            "Financial DB Record | Entity: TechGlobal Corp | Period: Q2 2023 | "
            "Total Consolidated Revenue: $14,500.00M | Bottom-Line Net Income: $2,100.50M | "
            f"Query Context: '{query_text}'"
        )
    return (
        "Financial DB Record | Entity: FinCorp Inc. | Period: Q3 2023 | "
        "Total Consolidated Revenue: $12,450.50M | Bottom-Line Net Income: $3,120.75M | "
        f"Query Context: '{query_text}'"
    )


def fetch_market_news_aggregator(query: Union[str, Dict[str, Any]]) -> str:
    """Mock document loader simulating FinCorp's unstructured market news aggregator."""
    query_text = _extract_query_text(query)
    lowered = query_text.lower()
    if "techglobal" in lowered:
        return (
            "Market News Wire (TechGlobal Corp) | Aggregate Sentiment: Positive (0.65) | "
            "Headlines: "
            "1) TechGlobal announces breakthrough in enterprise AI; "
            "2) Analyst upgrades TechGlobal stock to 'Strong Buy'; "
            "3) TechGlobal faces minor supply chain disruptions in Q2. | "
            f"Query Context: '{query_text}'"
        )
    return (
        "Market News Wire (FinCorp Inc.) | Aggregate Sentiment: Positive (0.72) | "
        "Headlines: "
        "1) FinCorp deploys schema-driven LCEL RAG orchestration across wealth desks; "
        "2) Institutional desks raise FinCorp FY outlook after margin expansion; "
        "3) FinCorp partners with NexusFlow AI to cut reporting latency by 42%. | "
        f"Query Context: '{query_text}'"
    )


# Preserve compatibility with the starter stub's symbol name.
fetch_unstructured_news = fetch_market_news_aggregator


# ------------------------------------------------------------------------
# 3. Parallel Data Aggregation
# ------------------------------------------------------------------------


def build_parallel_data_loader() -> RunnableParallel:
    """Construct a concurrent data-fetching stage using RunnableParallel.

    Both data sources execute concurrently on the incoming pipeline payload:
    - ``structured_data`` <- ``fetch_structured_financials(inputs["query"])``
    - ``news_feed``       <- ``fetch_market_news_aggregator(inputs["query"])``
    """
    return RunnableParallel(
        structured_data=RunnableLambda(_extract_query_text)
        | RunnableLambda(fetch_structured_financials),
        news_feed=RunnableLambda(_extract_query_text)
        | RunnableLambda(fetch_market_news_aggregator),
    )


# ------------------------------------------------------------------------
# 4. Prompt Templates, LLM Factory & Parsers
# ------------------------------------------------------------------------


def build_output_parsers() -> Tuple[PydanticOutputParser, PydanticOutputParser]:
    """Create strict PydanticOutputParser instances for both data contracts."""
    financial_parser = PydanticOutputParser(pydantic_object=FinancialSummary)
    news_parser = PydanticOutputParser(pydantic_object=MarketNews)
    return financial_parser, news_parser


def build_prompt_templates(
    financial_parser: PydanticOutputParser,
    news_parser: PydanticOutputParser,
) -> Tuple[PromptTemplate, PromptTemplate]:
    """Define PromptTemplates with explicit placeholders and documented mappings.

    Variable Mapping Across LCEL Stages:
    1. Caller input supplies ``{"company": <str>, "query": <str>, ...}``.
    2. ``RunnablePassthrough.assign(context=parallel_data_fetcher)`` enriches the
       payload with ``inputs["context"]["structured_data"]`` and
       ``inputs["context"]["news_feed"]``.
    3. The active router branch projects the nested payload into flat template keys:
       - Financial branch: ``company``, ``structured_data``, ``query``
       - News branch:      ``company``, ``news_feed``, ``query``
    4. ``format_instructions`` is pre-bound via ``partial_variables`` directly
       from each branch's ``PydanticOutputParser.get_format_instructions()``.
    """
    financial_prompt = PromptTemplate(
        template=(
            "You are a senior financial data extraction engine for FinCorp.\n"
            "Extract the exact structured metrics for {company} strictly from the "
            "retrieved financial record below. Output valid JSON only.\n\n"
            "Target Company: {company}\n"
            "Structured Financial Record: {structured_data}\n"
            "User Query: {query}\n\n"
            "{format_instructions}"
        ),
        input_variables=["company", "structured_data", "query"],
        partial_variables={
            "format_instructions": financial_parser.get_format_instructions()
        },
    )

    news_prompt = PromptTemplate(
        template=(
            "You are a market intelligence analyst for FinCorp.\n"
            "Synthesize the market news feed for {company} into a bounded sentiment "
            "score and the top 3 headlines. Output valid JSON only.\n\n"
            "Target Company: {company}\n"
            "Market News Feed: {news_feed}\n"
            "User Query: {query}\n\n"
            "{format_instructions}"
        ),
        input_variables=["company", "news_feed", "query"],
        partial_variables={
            "format_instructions": news_parser.get_format_instructions()
        },
    )

    return financial_prompt, news_prompt


def _extract_prompt_field(prompt_text: str, label: str) -> str:
    """Read a labeled line from the rendered prompt text for offline simulation."""
    match = re.search(rf"^{re.escape(label)}:\s*(.+)$", prompt_text, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


def _offline_mock_llm(prompt_value: Union[PromptValue, str]) -> AIMessage:
    """Deterministic offline LLM simulator returning schema-compliant JSON.

    Used only when OPENAI_API_KEY is unset (or ``use_mock=True``) so the full
    PromptTemplate -> LLM -> PydanticOutputParser pipeline can be executed and
    validated locally without network calls.
    """
    prompt_text = (
        prompt_value.to_string()
        if hasattr(prompt_value, "to_string")
        else str(prompt_value)
    )
    company = _extract_prompt_field(prompt_text, "Target Company") or "FinCorp Inc."

    if "Structured Financial Record:" in prompt_text:
        record = _extract_prompt_field(prompt_text, "Structured Financial Record")
        quarter_match = re.search(r"\b(Q[1-4]\s\d{4})\b", record)
        quarter = quarter_match.group(1) if quarter_match else "Q3 2023"

        rev_match = re.search(r"Total Consolidated Revenue:\s*\$([\d,]+\.\d+)M", record)
        inc_match = re.search(r"Bottom-Line Net Income:\s*\$([\d,]+\.\d+)M", record)

        total_revenue = (
            float(rev_match.group(1).replace(",", "")) if rev_match else 12450.50
        )
        net_income = (
            float(inc_match.group(1).replace(",", "")) if inc_match else 3120.75
        )
        payload = {
            "company_name": company,
            "quarter": quarter,
            "total_revenue": total_revenue,
            "net_income": net_income,
        }
        return AIMessage(content=json.dumps(payload))

    feed = _extract_prompt_field(prompt_text, "Market News Feed")
    sent_match = re.search(r"Aggregate Sentiment:\s*[A-Za-z]+\s*\((-?\d+\.\d+)\)", feed)
    sentiment_score = float(sent_match.group(1)) if sent_match else 0.72

    headlines_section = feed.split("Headlines:", 1)[-1].split("|", 1)[0]
    headline_matches = re.findall(r"\b\d\)\s*([^;]+)", headlines_section)
    headlines = [h.strip().rstrip(".") for h in headline_matches[:3] if h.strip()]
    if len(headlines) != 3:
        headlines = [
            f"{company} accelerates enterprise AI workflow rollout",
            f"Analysts maintain positive outlook on {company}",
            f"{company} reduces reporting latency across core desks",
        ]
    payload = {
        "company_name": company,
        "sentiment_score": sentiment_score,
        "top_headlines": headlines,
    }
    return AIMessage(content=json.dumps(payload))


def build_llm(use_mock: Optional[bool] = None) -> Runnable:
    """Instantiate ChatOpenAI(gpt-4o-mini) when an API key is available.

    Falls back to a deterministic offline RunnableLambda simulator when
    ``OPENAI_API_KEY`` is not set (or ``use_mock=True``) so local verification
    and unit tests run without external API dependencies.
    """
    has_api_key = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    should_use_mock = (not has_api_key) if use_mock is None else use_mock
    if not should_use_mock:
        return ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return RunnableLambda(_offline_mock_llm)


# ------------------------------------------------------------------------
# 5. Conditional Routing
# ------------------------------------------------------------------------


def classify_query(query: str, intent: Optional[str] = None) -> RouteIntent:
    """Classify a user request into 'financial_summary' or 'market_news'."""
    if intent is not None and intent.strip():
        normalized = intent.strip().lower()
        if normalized in {"financial", "financial_summary", "finance", "earnings"}:
            return "financial_summary"
        if normalized in {"news", "market_news", "sentiment"}:
            return "market_news"
        raise ValueError(
            f"Unsupported explicit intent '{intent}'. "
            "Expected 'financial_summary' or 'market_news'."
        )

    lowered = query.lower()
    news_hits = sum(1 for kw in _NEWS_KEYWORDS if kw in lowered)
    financial_hits = sum(1 for kw in _FINANCIAL_KEYWORDS if kw in lowered)

    if news_hits > financial_hits:
        return "market_news"
    if financial_hits > 0:
        return "financial_summary"
    return "market_news"


def _map_financial_inputs(inputs: Dict[str, Any]) -> Dict[str, str]:
    """Map pipeline state to the financial PromptTemplate placeholders."""
    query = _extract_query_text(inputs)
    context = inputs.get("context", {})
    return {
        "company": _infer_company_name(query, inputs.get("company")),
        "structured_data": str(context.get("structured_data", "")),
        "query": query,
    }


def _map_news_inputs(inputs: Dict[str, Any]) -> Dict[str, str]:
    """Map pipeline state to the market news PromptTemplate placeholders."""
    query = _extract_query_text(inputs)
    context = inputs.get("context", {})
    return {
        "company": _infer_company_name(query, inputs.get("company")),
        "news_feed": str(context.get("news_feed", "")),
        "query": query,
    }


def build_branch_chains(
    llm: Optional[Runnable] = None,
    use_mock: Optional[bool] = None,
) -> Tuple[Runnable, Runnable]:
    """Build the two typed LCEL branch chains: (PromptTemplate | llm | Parser)."""
    active_llm = llm if llm is not None else build_llm(use_mock=use_mock)
    financial_parser, news_parser = build_output_parsers()
    financial_prompt, news_prompt = build_prompt_templates(
        financial_parser, news_parser
    )

    financial_branch = financial_prompt | active_llm | financial_parser
    news_branch = news_prompt | active_llm | news_parser
    return financial_branch, news_branch


def route_query(
    inputs: Dict[str, Any],
    financial_branch: Optional[Runnable] = None,
    news_branch: Optional[Runnable] = None,
) -> Runnable:
    """Dynamically route classified queries to the matching LCEL branch chain."""
    if financial_branch is None or news_branch is None:
        default_fin, default_news = build_branch_chains()
        financial_branch = financial_branch or default_fin
        news_branch = news_branch or default_news

    route = classify_query(
        query=_extract_query_text(inputs),
        intent=inputs.get("intent"),
    )
    if route == "financial_summary":
        return RunnableLambda(_map_financial_inputs) | financial_branch
    return RunnableLambda(_map_news_inputs) | news_branch


# ------------------------------------------------------------------------
# 6. Pipeline Assembly
# ------------------------------------------------------------------------


def build_fincorp_pipeline(use_mock: Optional[bool] = None) -> Runnable:
    """Assemble the complete parallel + conditional-routing LCEL pipeline.

    Pipeline flow:
        input (company, query, [intent])
          -> RunnablePassthrough.assign(context=parallel_data_fetcher)
          -> router_chain (RunnableLambda classifying query & invoking branch)
          -> FinancialSummary | MarketNews
    """
    llm = build_llm(use_mock=use_mock)
    financial_branch, news_branch = build_branch_chains(llm=llm)
    parallel_data_fetcher = build_parallel_data_loader()

    router_chain = RunnableLambda(
        lambda inputs: route_query(
            inputs,
            financial_branch=financial_branch,
            news_branch=news_branch,
        )
    )

    pipeline = RunnablePassthrough.assign(context=parallel_data_fetcher) | router_chain
    return pipeline


if __name__ == "__main__":
    mode = "Live OpenAI (gpt-4o-mini)" if os.environ.get("OPENAI_API_KEY") else "Offline Mock LLM"
    print(f"Starting NexusFlow AI - FinCorp LCEL Pipeline PoC [{mode}]...\n")

    pipeline = build_fincorp_pipeline()

    financial_test_input = {
        "company": "TechGlobal Corp",
        "query": "Provide the Q2 2023 total revenue and net income financial summary for TechGlobal Corp.",
    }
    news_test_input = {
        "company": "FinCorp Inc.",
        "query": "Summarize the latest market news headlines and sentiment score for FinCorp Inc.",
    }

    for label, payload in (
        ("Test Case 1 - Financial Summary Route", financial_test_input),
        ("Test Case 2 - Market News Route", news_test_input),
    ):
        print(f"=== {label} ===")
        result = pipeline.invoke(payload)
        print(f"Output Model: {type(result).__name__}")
        print(result.model_dump_json(indent=2))
        print()
