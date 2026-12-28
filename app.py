"""Streamlit Web Dashboard for the ML Robo-Advisor Trading System.

Runs 100% locally with zero cloud keys required.
Optionally accepts AWS Lex, Google Dialogflow, or Alpha Vantage keys in the sidebar.
"""

from __future__ import annotations

import json
import streamlit as st

from cloud.aws_lambda.lambda_function import lambda_handler
from src.chatbot import FinancialAdvisorChatbot
from src.config import CloudConfig
from src.trading_bot import RoboAdvisorBot

st.set_page_config(
    page_title="AI Robo-Advisor | ML Algorithmic Trading",
    page_icon="📈",
    layout="wide",
)

st.title("📈 AI Robo-Advisor & ML Algorithmic Trading Platform")
st.caption(
    "Top-50 S&P 500 Universe • ML Signal Engine • Mean-Variance Optimization • "
    "Dual-Mode Chatbot (Local Zero-Cloud + Optional AWS Lex / Dialogflow)"
)

with st.sidebar:
    st.header("⚙️ Execution Mode & Optional Keys")
    mode = st.radio(
        "Cloud Integration Mode",
        ["Local Only (Zero Keys Required)", "Cloud-Enhanced (Enter Optional Keys)"],
        index=0,
    )

    cloud_cfg = CloudConfig()
    if mode == "Cloud-Enhanced (Enter Optional Keys)":
        with st.expander("Optional Market Data & Cloud Keys", expanded=True):
            cloud_cfg.alpha_vantage_api_key = st.text_input(
                "Alpha Vantage API Key (optional)", type="password", value=cloud_cfg.alpha_vantage_api_key or ""
            ) or None
            cloud_cfg.aws_access_key_id = st.text_input(
                "AWS Access Key ID (optional)", type="password", value=cloud_cfg.aws_access_key_id or ""
            ) or None
            cloud_cfg.aws_secret_access_key = st.text_input(
                "AWS Secret Access Key (optional)", type="password", value=cloud_cfg.aws_secret_access_key or ""
            ) or None
            cloud_cfg.aws_lex_bot_id = st.text_input(
                "AWS Lex Bot ID (optional)", value=cloud_cfg.aws_lex_bot_id or ""
            ) or None
            cloud_cfg.aws_lex_bot_alias_id = st.text_input(
                "AWS Lex Bot Alias ID (optional)", value=cloud_cfg.aws_lex_bot_alias_id or ""
            ) or None
            cloud_cfg.dialogflow_project_id = st.text_input(
                "Dialogflow Project ID (optional)", value=cloud_cfg.dialogflow_project_id or ""
            ) or None

    st.divider()
    st.header("💼 Portfolio Parameters")
    capital = st.number_input("Investment Capital ($)", min_value=1000.0, value=100_000.0, step=5000.0)
    risk_profile = st.selectbox("Risk Profile", ["conservative", "moderate", "aggressive"], index=1)
    max_weight = st.slider("Max Single-Stock Weight", 0.04, 0.30, 0.12, 0.01)
    signal_thresh = st.slider("Min ML Buy Probability", 0.45, 0.65, 0.52, 0.01)
    rebalance_horizon = st.selectbox("ML Prediction Horizon (Days)", [5, 10, 20], index=0)

    if st.button("🔄 Refresh Market Data & Retrain", use_container_width=True):
        st.session_state.pop("bot", None)


@st.cache_resource(show_spinner="Loading Top-50 market data & training ML models...")
def init_bot(_horizon: int) -> RoboAdvisorBot:
    bot = RoboAdvisorBot()
    bot.initialize(horizon_days=_horizon, optimize_hyperparams=True)
    return bot


if "bot" not in st.session_state:
    st.session_state["bot"] = init_bot(rebalance_horizon)

bot: RoboAdvisorBot = st.session_state["bot"]
bot.cloud_config = cloud_cfg
allocation = bot.recommend_portfolio(
    capital=capital,
    risk_profile=risk_profile,
    max_weight=max_weight,
    signal_threshold=signal_thresh,
    save_plots=True,
)

status = cloud_cfg.mode_summary()
st.info(
    f"**Active Data Source:** {bot.data_source} | "
    f"**Best ML Model:** {bot.model_result.best_model_name} | "
    f"**Chatbot Backend:** {status['chatbot']}"
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📊 Optimized Portfolio",
        "🤖 ML Model Comparison",
        "📈 Backtest & Cumulative Returns",
        "💬 AI Advisor Chatbot",
        "☁️ Serverless Function Simulator",
    ]
)

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Invested Capital", f"${allocation.invested_capital:,.0f}")
    c2.metric("Expected Annual Return", f"{allocation.expected_annual_return * 100:.2f}%")
    c3.metric("Expected Volatility", f"{allocation.expected_annual_volatility * 100:.2f}%")
    c4.metric("Expected Sharpe Ratio", f"{allocation.expected_sharpe_ratio:.2f}")

    st.subheader("Recommended Portfolio Holdings")
    st.dataframe(allocation.holdings_df, use_container_width=True)

    if st.button("⚡ Execute Paper Trades"):
        orders = bot.execute_paper_trades(allocation)
        st.success(f"Executed {len(orders)} paper-trading orders!")
        st.dataframe(orders, use_container_width=True)

with tab2:
    st.subheader("Out-of-Sample ML Classifier Comparison (Top 50 Companies)")
    st.dataframe(bot.model_result.metrics_df, use_container_width=True)
    if bot.model_result.tuned_params:
        st.caption(f"Tuned Hyperparameters ({bot.model_result.best_model_name}): `{bot.model_result.tuned_params}`")
    if "model_comparison" in bot.backtest_result.plot_paths:
        st.image(bot.backtest_result.plot_paths["model_comparison"], use_container_width=True)

with tab3:
    st.subheader("Strategy vs. Actual Top-50 Equal-Weight Benchmark")
    st.dataframe(bot.backtest_result.summary_df, use_container_width=True)
    if "cumulative_returns" in bot.backtest_result.plot_paths:
        st.image(bot.backtest_result.plot_paths["cumulative_returns"], use_container_width=True)

with tab4:
    st.subheader("Conversational Financial Advisor")
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = [
            {
                "role": "assistant",
                "content": "Hello! Ask me to optimize a portfolio, show top ML signals, compare models, or explain stock fundamentals.",
            }
        ]
    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask e.g. 'Optimize an aggressive portfolio for $50,000'")
    if prompt:
        st.session_state["chat_history"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        chatbot = FinancialAdvisorChatbot(bot, cloud_cfg)
        resp = chatbot.reply(prompt)
        full_reply = f"{resp.message}\n\n*Intent: `{resp.intent}` • Backend: `{resp.backend}`*"
        st.session_state["chat_history"].append({"role": "assistant", "content": full_reply})
        with st.chat_message("assistant"):
            st.markdown(full_reply)

with tab5:
    st.subheader("Local Serverless Function Tester (AWS Lambda / GCP Cloud Function)")
    sample_payload = json.dumps(
        {"action": "optimize", "capital": capital, "risk_profile": risk_profile},
        indent=2,
    )
    payload_str = st.text_area("Event JSON Payload", value=sample_payload, height=140)
    if st.button("Invoke Local Lambda Handler"):
        event = json.loads(payload_str)
        result = lambda_handler(event)
        st.json(json.loads(result["body"]))
