import os
import unittest
from unittest.mock import patch

from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from workflow_architecture import (
    FinancialSummary,
    MarketNews,
    build_fincorp_pipeline,
    build_llm,
    build_output_parsers,
    build_parallel_data_loader,
    build_prompt_templates,
    classify_query,
    fetch_market_news_aggregator,
    fetch_structured_financials,
    route_query,
)


class TestPydanticContracts(unittest.TestCase):
    """Verify strict Pydantic v2 schema contracts for FinCorp models."""

    def test_financial_summary_valid(self) -> None:
        summary = FinancialSummary(
            company_name="TechGlobal Corp",
            quarter="Q2 2023",
            total_revenue=14500.00,
            net_income=2100.50,
        )
        self.assertEqual(summary.company_name, "TechGlobal Corp")
        self.assertEqual(summary.quarter, "Q2 2023")
        self.assertEqual(summary.total_revenue, 14500.00)
        self.assertEqual(summary.net_income, 2100.50)

    def test_financial_summary_rejects_invalid_quarter_and_negative_revenue(self) -> None:
        with self.assertRaises(ValidationError):
            FinancialSummary(
                company_name="TechGlobal Corp",
                quarter="2023-Q2",
                total_revenue=14500.00,
                net_income=2100.50,
            )

        with self.assertRaises(ValidationError):
            FinancialSummary(
                company_name="TechGlobal Corp",
                quarter="Q2 2023",
                total_revenue=-10.0,
                net_income=2100.50,
            )

    def test_market_news_valid(self) -> None:
        news = MarketNews(
            company_name="TechGlobal Corp",
            sentiment_score=0.65,
            top_headlines=[
                "TechGlobal announces breakthrough in enterprise AI",
                "Analyst upgrades TechGlobal stock to 'Strong Buy'",
                "TechGlobal faces minor supply chain disruptions in Q2",
            ],
        )
        self.assertEqual(len(news.top_headlines), 3)
        self.assertAlmostEqual(news.sentiment_score, 0.65)

    def test_market_news_rejects_out_of_bounds_sentiment_and_headline_count(self) -> None:
        with self.assertRaises(ValidationError):
            MarketNews(
                company_name="FinCorp Inc.",
                sentiment_score=1.25,
                top_headlines=["H1", "H2", "H3"],
            )

        with self.assertRaises(ValidationError):
            MarketNews(
                company_name="FinCorp Inc.",
                sentiment_score=0.2,
                top_headlines=["Only one headline"],
            )

        with self.assertRaises(ValidationError):
            MarketNews(
                company_name="FinCorp Inc.",
                sentiment_score=0.2,
                top_headlines=["Headline 1", "   ", "Headline 3"],
            )


class TestLCELComponents(unittest.TestCase):
    """Verify PromptTemplates, RunnableParallel, LLM factory, and routing logic."""

    def test_parallel_data_loader_aggregates_both_sources(self) -> None:
        loader = build_parallel_data_loader()
        result = loader.invoke({"query": "Q2 2023 revenue for TechGlobal Corp"})
        self.assertIn("structured_data", result)
        self.assertIn("news_feed", result)
        self.assertIn("TechGlobal Corp", result["structured_data"])
        self.assertIn("TechGlobal Corp", result["news_feed"])

    def test_mock_retrievers_accept_strings(self) -> None:
        fin = fetch_structured_financials("FinCorp Inc. Q3 2023")
        news = fetch_market_news_aggregator("FinCorp Inc. headlines")
        self.assertIn("FinCorp Inc.", fin)
        self.assertIn("FinCorp Inc.", news)

    def test_prompt_templates_declare_expected_placeholders(self) -> None:
        fin_parser, news_parser = build_output_parsers()
        fin_prompt, news_prompt = build_prompt_templates(fin_parser, news_parser)

        self.assertEqual(
            set(fin_prompt.input_variables),
            {"company", "structured_data", "query"},
        )
        self.assertIn("format_instructions", fin_prompt.partial_variables)
        self.assertEqual(
            set(news_prompt.input_variables),
            {"company", "news_feed", "query"},
        )
        self.assertIn("format_instructions", news_prompt.partial_variables)

    def test_classify_query_and_invalid_intent(self) -> None:
        self.assertEqual(
            classify_query("What was Q3 2023 total revenue and net income?"),
            "financial_summary",
        )
        self.assertEqual(
            classify_query("Analyze latest market news headlines and sentiment."),
            "market_news",
        )
        self.assertEqual(
            classify_query("Anything", intent="financial"),
            "financial_summary",
        )
        self.assertEqual(
            classify_query("Anything", intent="news"),
            "market_news",
        )
        with self.assertRaises(ValueError):
            classify_query("Anything", intent="unsupported_route")

    def test_build_llm_uses_gpt_4o_mini_when_api_key_present(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-dummy-key"}, clear=False):
            llm = build_llm()
            self.assertIsInstance(llm, ChatOpenAI)
            self.assertEqual(llm.model_name, "gpt-4o-mini")
            self.assertEqual(llm.temperature, 0.0)

    def test_route_query_returns_executable_branch(self) -> None:
        branch = route_query(
            {"query": "Q2 2023 revenue", "context": {"structured_data": "x", "news_feed": "y"}}
        )
        self.assertTrue(hasattr(branch, "invoke"))


class TestEndToEndPipeline(unittest.TestCase):
    """Verify end-to-end LCEL pipeline execution with offline mock LLM."""

    def test_pipeline_financial_summary_route(self) -> None:
        pipeline = build_fincorp_pipeline(use_mock=True)
        result = pipeline.invoke(
            {
                "company": "TechGlobal Corp",
                "query": "Extract Q2 2023 total revenue and net income for TechGlobal Corp.",
            }
        )
        self.assertIsInstance(result, FinancialSummary)
        self.assertEqual(result.company_name, "TechGlobal Corp")
        self.assertEqual(result.quarter, "Q2 2023")
        self.assertAlmostEqual(result.total_revenue, 14500.00)
        self.assertAlmostEqual(result.net_income, 2100.50)

    def test_pipeline_market_news_route(self) -> None:
        pipeline = build_fincorp_pipeline(use_mock=True)
        result = pipeline.invoke(
            {
                "company": "FinCorp Inc.",
                "query": "Summarize latest market news headlines and sentiment score for FinCorp Inc.",
            }
        )
        self.assertIsInstance(result, MarketNews)
        self.assertEqual(result.company_name, "FinCorp Inc.")
        self.assertGreaterEqual(result.sentiment_score, -1.0)
        self.assertLessEqual(result.sentiment_score, 1.0)
        self.assertEqual(len(result.top_headlines), 3)


if __name__ == "__main__":
    unittest.main()
