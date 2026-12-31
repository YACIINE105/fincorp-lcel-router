# FinCorp LCEL Multi-Source Router

Schema-driven LangChain Expression Language (LCEL) orchestration proof of concept for FinCorp's multi-source financial & market-intelligence pipeline.

## Project Structure

```text
fincorp-lcel-router/
├── design_proposal.md
├── workflow_architecture.py
├── tests/
│   └── test_workflow_architecture.py
├── README.md
└── .gitignore
```

## Architecture Highlights

- **Strict Pydantic v2 Contracts:** `FinancialSummary` and `MarketNews` validate entity names, fiscal quarters (`QX YYYY`), bounded sentiment scores (`[-1.0, 1.0]`), and exact top-3 headline lists before data reaches downstream reporting systems.
- **Concurrent Retrieval (`RunnableParallel`):** `fetch_structured_financials` and `fetch_market_news_aggregator` execute in parallel via `RunnablePassthrough.assign(context=...)`.
- **Dynamic Routing (`RunnableLambda`):** `classify_query` + `route_query` dynamically select the matching `PromptTemplate | llm | PydanticOutputParser` branch (`financial_summary` vs. `market_news`).
- **Model Configuration:** Instantiates `ChatOpenAI(model="gpt-4o-mini", temperature=0)` when `OPENAI_API_KEY` is set, and falls back to a deterministic offline `RunnableLambda` simulator when `OPENAI_API_KEY` is absent so local execution and unit tests pass offline.

## Quick Start

Run the end-to-end LCEL pipeline (offline mock mode by default, or live `gpt-4o-mini` if `OPENAI_API_KEY` is exported):

```bash
python workflow_architecture.py
```

Run the unit test suite:

```bash
python -m unittest discover -s tests -v
```
