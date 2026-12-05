# my_weird_model

A collection of ML projects: a tool-using market research agent, the Unsloth fine-tune that powers it, an LSTM stock-return predictor that the agent calls as a tool, and a GNN-based anti-money-laundering notebook. Ping me for Colab help on Discord: **adnan_waasi**

## Projects

### Market research agent: `market_research_agent/`

A Hermes-style research agent built with LangChain + LangGraph that gathers web and market data and writes a fully cited report.

- **Plan -> sweep -> follow-up (LangGraph):** a local model (via Ollama) plans 5-7 searches, a parallel sweep runs quote, price history, financials, SEC filings, news, LSTM forecast and the planned searches, then an agentic loop opens URLs and fills gaps (`--max-steps`, default 8).
- **Write:** the writer model produces the final report, citing every claim as `[E#]` against a numbered evidence log. If the writer fails (e.g. no API key), the researcher model writes it instead.
- **Models:** `get_llm.py` builds every model from a `provider:model` spec. Providers today: `ollama`, `anthropic`.
- **Free data only:** DuckDuckGo web and news (`ddgs`), page scraping (`trafilatura`), yfinance quotes/history/financials, SEC EDGAR filings, and the LSTM forecaster below.

```bash
cd market_research_agent
pip install -r requirements.txt
python research.py "Is NVIDIA still a buy after the latest earnings?" --ticker NVDA
```

Reports are saved to `market_research_agent/reports/YYYY-MM-DD-<slug>.md`.

### Unsloth fine-tune: `unsloth_finetuning/`

Colab notebook that fine-tunes `Qwen2.5-3B-Instruct` (4-bit) with LoRA on `NousResearch/hermes-function-calling-v1` (tool use) plus `gbharti/finance-alpaca` (domain knowledge), then exports a Q4_K_M GGUF. `make_ollama_model.sh` registers the GGUF with Ollama using the official `qwen2.5:3b` template so tool calls are parsed. This is the default researcher model of the agent.

[Open in Colab](https://colab.research.google.com/github/adnanwaasi/my_weird_model/blob/main/unsloth_finetuning/unsloth_market_researcher.ipynb) (T4 GPU)

```bash
cd unsloth_finetuning
./make_ollama_model.sh ~/Downloads/<file>.gguf market-researcher
```

### LSTM stock predictor: `stock_market_prediction/`

Predicts the next-day log return from a window (default 30 days) of price and volume features, with chronological train/test splits and evaluation against naive baselines (predict-zero RMSE, always-up direction accuracy). Includes pytest tests for leakage, windowing and shapes.

```bash
cd stock_market_prediction
pip install -r requirements.txt
python train.py --ticker AAPL      # saves artifacts/AAPL_lstm.pt + plot, prints test metrics
python predict.py --ticker AAPL    # next-day forecast from the saved checkpoint
pytest
```

`train.py` options: `--start`, `--end`, `--window`, `--epochs`, `--batch-size`, `--lr`, `--hidden`, `--patience`, `--out`, `--seed`.

### Anti money laundering: `anti_money_laundering/`

Jupyter notebook for GNN node classification on the IBM AML `HI-Small_Trans.csv` transaction dataset using PyTorch Geometric. Accounts become nodes and transactions become edges; the model is a two-layer GAT (`GATConv`) with a linear sigmoid head. My 5th semester project: the data-to-graph pipeline is from another developer, I changed the model architecture. The dataset is not included; set the CSV path in the notebook.

## How they fit together

```
unsloth_finetuning ──(GGUF -> Ollama)──► market_research_agent ◄──(lstm_forecast tool)── stock_market_prediction
                                                │
                                         writer model writes the report
```

## Tech stack

Python, PyTorch, LangChain, LangGraph, Ollama, Anthropic API, Unsloth / TRL / Hugging Face Datasets, PyTorch Geometric, yfinance, pandas, NumPy, pytest.

## Repository structure

```
.
├── market_research_agent/
│   ├── research.py        # CLI entry point
│   ├── graph.py           # LangGraph state, nodes, wiring
│   ├── tools.py           # web/news search, page fetch, yfinance, SEC EDGAR, LSTM forecast
│   ├── get_llm.py         # provider:model -> LangChain chat model
│   ├── prompts.py
│   └── requirements.txt
├── unsloth_finetuning/
│   ├── unsloth_market_researcher.ipynb
│   └── make_ollama_model.sh
├── stock_market_prediction/
│   ├── data.py  model.py  train.py  predict.py
│   ├── tests/test_data.py
│   └── requirements.txt
└── anti_money_laundering/
    └── anti_money_laundering_detection_with_gnn.ipynb
```

## Configuration

Environment variables used by the market research agent:

| Variable | Purpose |
|---|---|
| `RESEARCHER_LLM` | Override researcher model spec (default `ollama:market-researcher`; also `--researcher`) |
| `WRITER_LLM` | Override writer model spec (default `anthropic:claude-opus-5-5`; also `--writer`) |
| `ANTHROPIC_API_KEY` | Enables the Anthropic writer (optional) |
| `OLLAMA_HOST` | Ollama base URL (default `http://localhost:11434`) |
| `SEC_USER_AGENT` | Identifies the client to SEC EDGAR (e.g. `"YourName your@email.com"`) |

Until the fine-tune is ready, `ollama pull qwen2.5:3b` and pass `--researcher ollama:qwen2.5:3b`.

## Notes

- Each project folder has its own README with more detail.
- The root-level `unsloth` file is an empty Colab notebook stub; the real notebook is in `unsloth_finetuning/`.
- Ideas for next: F1 race prediction (GNN).
- Nothing here is investment advice.
