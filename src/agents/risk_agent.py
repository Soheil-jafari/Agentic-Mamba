"""
Risk Agent module.

Defines a LangChain ReAct Agent that orchestrates the four tools:
  1. query_asset_history     — DB history lookup
  2. run_mamba_inference     — Mamba model prediction
  3. explain_risk_with_shap  — SHAP feature attribution
  4. generate_intervention_plan — NL maintenance plan

The agent reasons step-by-step before producing a final structured report.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import yaml
from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_classic.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from loguru import logger

from src.agents.tools import (
    get_db_query_tool,
    get_intervention_tool,
    get_model_inference_tool,
    get_shap_explainer_tool,
)


SYSTEM_PROMPT = """You are an expert Predictive Maintenance AI Engineer.
You have access to the following tools to diagnose and plan maintenance for industrial assets:

{tools}

Your goal is to produce a complete risk assessment and intervention plan for an asset.

Follow this EXACT reasoning workflow:
1. ALWAYS start by querying the asset history database using `query_asset_history`.
2. Run the Mamba model using `run_mamba_inference` to get the current RUL and risk score.
3. If risk_score > 0.3, use `explain_risk_with_shap` to identify root-cause sensor anomalies.
4. Finally, use `generate_intervention_plan` with ALL gathered context to produce a maintenance plan.

Use the following format EXACTLY:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}"""


def build_risk_agent(cfg: Optional[Dict[str, Any]] = None) -> AgentExecutor:
    """
    Construct and return the LangChain ReAct risk agent.

    Args:
        cfg: Optional config dict. Loads from config/config.yaml if None.

    Returns:
        Configured AgentExecutor instance.
    """
    if cfg is None:
        with open("config/config.yaml") as fh:
            cfg = yaml.safe_load(fh)

    agent_cfg = cfg.get("agent", {})
    model_name = agent_cfg.get("model_name", "gpt-4o")
    temperature = agent_cfg.get("temperature", 0.1)
    max_iterations = agent_cfg.get("max_iterations", 6)

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY environment variable is not set. "
            "Copy .env.example to .env and add your key."
        )

    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
        streaming=False,
    )

    tools = [
        get_db_query_tool(),
        get_model_inference_tool(),
        get_shap_explainer_tool(),
        get_intervention_tool(),
    ]

    prompt = PromptTemplate.from_template(SYSTEM_PROMPT)
    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=max_iterations,
        handle_parsing_errors=True,
        return_intermediate_steps=True,
    )

    logger.info(f"Risk agent built: model={model_name}, max_iterations={max_iterations}")
    return executor


def run_risk_assessment(unit_id: int, executor: Optional[AgentExecutor] = None) -> Dict[str, Any]:
    """
    Run a full risk assessment for a given asset.

    Args:
        unit_id: Asset unit identifier.
        executor: Pre-built AgentExecutor. Builds one if not provided.

    Returns:
        Dict with 'output' (the final plan) and 'intermediate_steps'.
    """
    if executor is None:
        executor = build_risk_agent()

    query = (
        f"Perform a complete risk assessment for asset unit_id={unit_id}. "
        f"Query its history, run the Mamba model to get the current RUL and risk score, "
        f"explain why the risk is at this level using SHAP, and generate a detailed "
        f"maintenance and intervention plan."
    )

    logger.info(f"Running risk assessment for unit_id={unit_id} …")
    result = executor.invoke({"input": query})
    logger.success(f"Risk assessment complete for unit_id={unit_id}")
    return result
