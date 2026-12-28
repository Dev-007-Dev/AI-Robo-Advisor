# AI Robo-Advisor & ML Algorithmic Trading System

An end-to-end **Machine Learning Algorithmic Trading & Robo-Advisor Platform** built for the **Top 50 S&P 500 companies**. It combines technical indicators (OHLCV) and fundamental financial ratios, compares multiple ML classifiers, optimizes portfolios via Mean-Variance Optimization, and provides a conversational AI Financial Advisor chatbot with serverless cloud handlers.

> **Zero-Cloud Local Mode by Default:** Runs **100% locally** with **no AWS, GCP, or Azure keys required**. Optional cloud keys (AWS Lex V2, Google Dialogflow, Alpha Vantage, OpenAI/Gemini) can be supplied via `.env`, CLI prompt (`--ask-keys`), or the Streamlit sidebar to unlock cloud integrations as an additional capability.

---

## Key Features

- **Top-50 Universe & Dual Datasets**:
  - **Historical OHLCV**: Yahoo Finance (`yfinance`) with local CSV caching (`data/ohlcv_top50.csv`) and deterministic offline fallback.
  - **Fundamental Financials**: P/E, P/B, ROE, Profit Margin, Debt-to-Equity, Revenue Growth, Dividend Yield, Market Cap, Beta (`data/fundamentals_top50.csv`), with optional Alpha Vantage enrichment.
- **ML Model Comparison & Hyperparameter Tuning**:
  - Compares `MLPNeuralNet`, `LogisticRegression`, `RandomForest`, and `HistGradientBoosting` using time-ordered train/test splits and `TimeSeriesSplit` `GridSearchCV`.
- **ML-Tilted Mean-Variance Portfolio Optimizer**:
  - Combines ML outperformance probabilities with regularized covariance (`scipy.optimize.minimize`) across `conservative`, `moderate`, and `aggressive` risk profiles.
- **Dual-Mode AI Financial Advisor Chatbot**:
  - **Local Financial NLP** (zero keys) for portfolio optimization, ML trading signals, model comparison, backtest metrics, fundamentals, and paper trade execution.
  - **Optional Cloud Mode** supporting **AWS Lex V2** and **Google Dialogflow** when credentials are provided.
- **Serverless Cloud Functions**:
  - Ready-to-deploy handlers for **AWS Lambda** (`cloud/aws_lambda/lambda_function.py`), **Google Cloud Functions** (`cloud/gcp_cloud_function/main.py`), and **Azure Functions** (`cloud/azure_function/function_app.py`), all testable locally.

---

## Performance Findings (Out-of-Sample Backtest, Top 50 Companies)

### ML Model Comparison (20-Day Cross-Sectional Outperformance)

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Signal Sharpe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLPNeuralNet** *(Best)* | **0.5175** | **0.5151** | 0.5016 | **0.5083** | **0.5193** | **0.266** |
| LogisticRegression | 0.4941 | 0.4938 | 0.4720 | 0.4827 | 0.4855 | -0.382 |
| RandomForest | 0.4790 | 0.4805 | **0.5176** | 0.4984 | 0.4683 | -0.195 |
| HistGradientBoosting | 0.4687 | 0.4715 | 0.5167 | 0.4931 | 0.4594 | -0.129 |

### Strategy vs. Benchmark Backtest Summary

| Strategy | Cumulative Return | Annualized Return | Volatility | Sharpe Ratio | Sortino Ratio | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ML-Optimized Strategy** | **+10.68%** | **+20.86%** | 15.34% | **1.099** | **1.554** | -9.84% |
| Actual Equal-Weight Top 50 | +8.06% | +15.57% | **13.37%** | 0.866 | 1.071 | **-8.90%** |
| Momentum Rule Baseline | +8.81% | +17.07% | 18.98% | 0.689 | 0.898 | -11.26% |

### Visual Results
- **Cumulative Returns & Drawdown**: [outputs/cumulative_returns_comparison.png](outputs/cumulative_returns_comparison.png)
- **ML Model Comparison**: [outputs/model_comparison.png](outputs/model_comparison.png)
- **Portfolio Allocation & Sectors**: [outputs/portfolio_allocation.png](outputs/portfolio_allocation.png)

---

## Project Structure

```text
├── app.py                              # Streamlit Web Dashboard (Local + Optional Cloud Keys)
├── cli.py                              # CLI & Interactive Chatbot (--ask-keys for optional cloud)
├── requirements.txt
├── .env.example                        # Optional cloud/API keys template
├── src/
│   ├── config.py                       # Top-50 tickers, risk profiles, CloudConfig
│   ├── data_loader.py                  # OHLCV & Fundamentals ingestion + CSV cache
│   ├── features.py                     # Technical + Fundamental feature engineering
│   ├── models.py                       # 4 ML classifiers + TimeSeriesSplit tuning
│   ├── portfolio_optimizer.py          # ML-tilted Mean-Variance Optimization
│   ├── backtester.py                   # Backtest engine & PNG plot generator
│   ├── chatbot.py                      # Dual-mode Chatbot (Local NLP + AWS Lex / Dialogflow)
│   └── trading_bot.py                  # End-to-end RoboAdvisorBot orchestrator
├── cloud/
│   ├── aws_lambda/lambda_function.py   # AWS Lambda + Lex V2 fulfillment handler
│   ├── gcp_cloud_function/main.py      # GCP Cloud Function + Dialogflow webhook
│   ├── azure_function/function_app.py  # Azure Functions v2 HTTP trigger
│   ├── lex_bot_definition.json         # AWS Lex V2 bot schema
│   └── dialogflow_intents.json         # Google Dialogflow intents schema
├── notebooks/
│   └── robo_advisor_ml_trading.ipynb   # Full Jupyter Notebook implementation
├── docs/
│   └── DEPLOYMENT.md                   # AWS, GCP, Azure & Local deployment guide
└── tests/
    └── test_robo_advisor.py            # Automated test suite
```

---

## Quickstart (Runs Without Any Cloud Keys)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the interactive Streamlit Dashboard
streamlit run app.py

# 3. Or run the CLI + Interactive Chatbot
python cli.py --capital 100000 --risk moderate --chat

# 4. Optional: Prompt for AWS / GCP / Alpha Vantage keys at runtime
python cli.py --ask-keys --chat

# 5. Run automated tests
python -m unittest discover -s tests -v
```

For cloud deployment instructions (AWS Lambda + Lex, GCP Cloud Functions + Dialogflow, Azure Functions), see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

---

## Conclusions

1. **Cross-Sectional Relative Modeling + Risk-Adjusted Sizing**: Predicting 20-day cross-sectional outperformance (`MLPNeuralNet`) combined with inverse-volatility conviction weighting outperformed both the Equal-Weight Top-50 benchmark (`+10.68%` vs `+8.06%`, Sharpe `1.099` vs `0.866`) and the Momentum baseline (`+8.81%`, Sharpe `0.689`).
2. **Local-First, Cloud-Ready Architecture**: Decoupling core ML/optimization logic from cloud SDKs allows the entire Robo-Advisor to run locally with zero credentials while remaining deployable to AWS Lambda, Google Cloud Functions, or Azure Functions.
