import os
import json
import time
import uuid
from typing import Annotated, Any, Dict, List, Optional, TypedDict

import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from transformers import logging as hf_logging

hf_logging.set_verbosity_error()
load_dotenv(override=True)

from used_tools_3 import (
    search_hr_policies,
    query_hr_graph,
    predict_employee_attrition,
)

# ---------------------------------------------------------------------------
# 1. Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HR Attrition Assistant",
    page_icon="📊",
    layout="centered",
)

# ---------------------------------------------------------------------------
# 2. LangGraph Agent Setup (Cached once across Streamlit reruns)
# ---------------------------------------------------------------------------
MAX_ITERATIONS = 5

SYSTEM_PROMPT = """You are an Employee Attrition HR Assistant.
You have 3 structured JSON tools:
1. `predict_employee_attrition`: Predicts attrition probability & risk segment using the saved ML model in ./models. If the user gives an `employee_id`, pass `employee_id` so the tool automatically fetches features from Neo4j. If neither `employee_id` nor `employee_data` is available in the conversation, DO NOT guess—ask the user directly for the missing `employee_id` or employee details.
2. `query_hr_graph`: Queries Neo4j for relationships between employees, departments, job roles, managers, and retention rules.
3. `search_hr_policies`: Retrieves company HR policies, retention programs, overtime/burnout guidelines, promotion criteria, and employee development rules from ChromaDB.

Operating Rules:
- After every tool result (returned as JSON), inspect what was found and decide whether another tool call is needed.
- **Strict No-Inference & No-Carryover Rule:** When the user provides `employee_data` instead of an `employee_id`, pass ONLY the exact attributes explicitly provided by the user. NEVER invent, estimate, or fill in default values for missing fields (such as `YearsWithCurrManager`, `PerformanceRating`, `DailyRate`, `HourlyRate`, `MonthlyRate`, etc.), and NEVER copy or retain omitted fields from previous conversation turns unless the user explicitly asks you to reuse them.
- If a tool returns `status: "missing_input"` or required parameters are missing from the user's request, stop calling tools immediately and ask the user clearly for the exact missing fields listed in `missing_features` (or an `employee_id`).
- Once you have sufficient evidence (or no more tools are needed), write a clear, grounded final response."""

SUGGESTED_PROMPTS = [
    {
        "label": "1. Predict (Missing Field Test)",
        "prompt": (
            "Predict attrition risk for employee_ Age=35, BusinessTravel=Travel_Rarely, "
            "DailyRate=800, Department=Sales, DistanceFromHome=10, Education=3, "
            "EducationField=Life Sciences, EnvironmentSatisfaction=2, Gender=Male, "
            "HourlyRate=65, JobInvolvement=3, JobLevel=2, JobRole=Sales Executive, "
            "JobSatisfaction=2, MaritalStatus=Single, MonthlyIncome=5200, MonthlyRate=14000, "
            "NumCompaniesWorked=3, OverTime=Yes, PercentSalaryHike=13, PerformanceRating=3, "
            "RelationshipSatisfaction=2, StockOptionLevel=0, TotalWorkingYears=8, "
            "TrainingTimesLastYear=2, WorkLifeBalance=2, YearsAtCompany=4, "
            "YearsInCurrentRole=2, YearsSinceLastPromotion=2"
        ),
    },
    {
        "label": "2. Follow-up: Add Manager Years",
        "prompt": "Using the employee from our previous message YearsWithCurrManager=2",
    },
    {
        "label": "3. HR Policy: Burnout & Retention",
        "prompt": "what is our hr policy for employee burnout and retention?",
    },
    {
        "label": "4. Neo4j: Employee 7 Department",
        "prompt": "in which department did the employee with employee_id=7 work in our company?",
    },
    {
        "label": "5. Predict (Ask for Employee ID)",
        "prompt": "Predict attrition risk for the employee.",
    },
    {
        "label": "6. Follow-up: Employee ID = 7",
        "prompt": "from the previous conversation, the employee id = 7.",
    },
]


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    iteration_count: int
    tool_results: list[dict[str, Any]]
    user_query: str
    final_answer: str
    error: Optional[str]


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ]
        return "".join(parts).strip()
    return str(content).strip()


@st.cache_resource
def build_retention_agent():
    tools = [
        search_hr_policies,
        query_hr_graph,
        predict_employee_attrition,
    ]
    tools_by_name = {t.name: t for t in tools}

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        max_output_tokens=400,
    )
    llm_with_tools = llm.bind_tools(tools)

    def prepare_turn_node(state: AgentState) -> Dict[str, Any]:
        latest_human = ""
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, HumanMessage):
                latest_human = str(msg.content)
                break
        return {
            "iteration_count": 0,
            "tool_results": [],
            "user_query": latest_human,
            "final_answer": "",
            "error": None,
        }

    def decision_llm_node(state: AgentState) -> Dict[str, Any]:
        current_iter = state.get("iteration_count", 0)
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        try:
            response = llm_with_tools.invoke(messages)
            return {
                "messages": [response],
                "iteration_count": current_iter + 1,
            }
        except Exception as exc:
            err_msg = f"LLM decision error: {exc}"
            return {
                "messages": [AIMessage(content=err_msg)],
                "iteration_count": current_iter + 1,
                "error": err_msg,
            }

    def execute_tools_node(state: AgentState) -> Dict[str, Any]:
        last_message = state["messages"][-1]
        tool_messages: List[ToolMessage] = []
        recorded_results = list(state.get("tool_results", []))
        latest_error = state.get("error")

        for tc in getattr(last_message, "tool_calls", []):
            tool_name = tc["name"]
            tool_args = tc.get("args", {})
            tool_fn = tools_by_name.get(tool_name)

            if tool_fn is None:
                payload = {
                    "status": "error",
                    "tool": tool_name,
                    "error": f"Unknown tool '{tool_name}'. Available tools: {list(tools_by_name.keys())}",
                }
                json_str = json.dumps(payload, ensure_ascii=False)
                latest_error = payload["error"]
            else:
                try:
                    raw_result = tool_fn.invoke(tool_args)
                    if isinstance(raw_result, str):
                        try:
                            payload = json.loads(raw_result)
                        except json.JSONDecodeError:
                            payload = {"status": "success", "tool": tool_name, "result": raw_result}
                    else:
                        payload = (
                            raw_result
                            if isinstance(raw_result, dict)
                            else {"status": "success", "tool": tool_name, "result": raw_result}
                        )

                    if payload.get("status") == "error":
                        latest_error = payload.get("error")
                    json_str = json.dumps(payload, ensure_ascii=False, default=str)
                except Exception as exc:
                    payload = {"status": "error", "tool": tool_name, "error": str(exc)}
                    latest_error = str(exc)
                    json_str = json.dumps(payload, ensure_ascii=False)

            recorded_results.append({
                "iteration": state.get("iteration_count", 0),
                "tool": tool_name,
                "args": tool_args,
                "output": payload,
            })
            tool_messages.append(
                ToolMessage(content=json_str, tool_call_id=tc["id"], name=tool_name)
            )

        return {
            "messages": tool_messages,
            "tool_results": recorded_results,
            "error": latest_error,
        }

    def route_after_decision(state: AgentState) -> str:
        last_message = state["messages"][-1]
        has_tool_calls = bool(getattr(last_message, "tool_calls", None))

        if state.get("iteration_count", 0) >= MAX_ITERATIONS:
            return "generate_final"
        if has_tool_calls:
            return "tools"
        return "generate_final"

    def generate_final_node(state: AgentState) -> Dict[str, Any]:
        reached_max = state.get("iteration_count", 0) >= MAX_ITERATIONS
        last_message = state["messages"][-1] if state.get("messages") else None
        has_pending_tool_calls = bool(getattr(last_message, "tool_calls", None))

        if not reached_max and isinstance(last_message, AIMessage) and not has_pending_tool_calls:
            existing_text = _extract_text(last_message.content)
            if existing_text:
                return {"final_answer": existing_text}

        structured_results = json.dumps(
            state.get("tool_results", []), indent=2, ensure_ascii=False, default=str
        )

        if reached_max:
            synthesis_instruction = (
                f"The agent reached the maximum limit of {MAX_ITERATIONS} iterations.\n"
                f"Original user query: {state.get('user_query', '')}\n"
                f"Structured tool results gathered so far:\n{structured_results}\n\n"
                "Write a clear final answer divided into two explicit sections:\n"
                "1. **What Was Found**: Summarize all verified findings from the ML model, Neo4j graph, and HR policies.\n"
                "2. **What Is Still Unresolved**: State clearly which questions, checks, or missing inputs could not be completed within the 5-iteration limit."
            )
        else:
            synthesis_instruction = (
                f"Original user query: {state.get('user_query', '')}\n"
                f"Structured tool results gathered:\n{structured_results}\n\n"
                "Provide a clear, grounded final response answering the user's request based on the tool outputs and conversation history. "
                "If any required information (such as an employee_id or employee attributes) is missing to run a tool, politely ask the user for those specific details."
            )

        history = list(state["messages"])
        cleanup_ops: List[BaseMessage] = []
        while history and isinstance(history[-1], AIMessage):
            removed = history.pop()
            if getattr(removed, "id", None):
                cleanup_ops.append(RemoveMessage(id=removed.id))

        prompt_messages = (
            [SystemMessage(content=SYSTEM_PROMPT)]
            + history
            + [HumanMessage(content=synthesis_instruction)]
        )
        response = llm.invoke(prompt_messages)
        final_text = _extract_text(response.content)

        return {
            "messages": cleanup_ops + [AIMessage(content=final_text)],
            "final_answer": final_text,
        }

    workflow = StateGraph(AgentState)
    workflow.add_node("prepare_turn", prepare_turn_node)
    workflow.add_node("decision_llm", decision_llm_node)
    workflow.add_node("tools", execute_tools_node)
    workflow.add_node("generation_llm", generate_final_node)

    workflow.add_edge(START, "prepare_turn")
    workflow.add_edge("prepare_turn", "decision_llm")
    workflow.add_conditional_edges(
        "decision_llm",
        route_after_decision,
        {
            "tools": "tools",
            "generate_final": "generation_llm",
        },
    )
    workflow.add_edge("tools", "decision_llm")
    workflow.add_edge("generation_llm", END)

    memory = InMemorySaver()
    return workflow.compile(checkpointer=memory)


retention_agent = build_retention_agent()

# ---------------------------------------------------------------------------
# 3. Session State Initialization
# ---------------------------------------------------------------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = None

# ---------------------------------------------------------------------------
# 4. Sidebar Controls (New Chat, Suggested Prompts & Stop / Close App)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Controls")

    if st.button("New Conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.chat_history = []
        st.session_state.queued_prompt = None
        st.rerun()

    st.divider()
    st.subheader("Suggested Prompts")

    for idx, item in enumerate(SUGGESTED_PROMPTS):
        if st.button(item["label"], key=f"suggested_{idx}", use_container_width=True):
            st.session_state.queued_prompt = item["prompt"]
            st.rerun()

    st.divider()

    if st.button("Stop & Close App", type="primary", use_container_width=True):
        st.warning("Shutting down Streamlit server... You can close this browser tab.")
        time.sleep(0.5)
        os._exit(0)

# ---------------------------------------------------------------------------
# 5. Main Chat Interface
# ---------------------------------------------------------------------------
st.title("HR Employee Attrition Assistant")
st.caption("Ask about an employee ID, predict attrition risk, or query company retention policies.")

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

chat_input_prompt = st.chat_input("e.g., Predict attrition risk for employee_id = 7")
active_prompt = st.session_state.queued_prompt or chat_input_prompt

if active_prompt:
    st.session_state.queued_prompt = None
    st.session_state.chat_history.append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(active_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing..."):
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            result = retention_agent.invoke(
                {"messages": [HumanMessage(content=active_prompt)]},
                config=config,
            )
            answer = result.get("final_answer", "No response generated.")
            st.markdown(answer)

            with st.expander(f"Execution Details ({result.get('iteration_count', 0)} iterations)"):
                st.json(result.get("tool_results", []))

    st.session_state.chat_history.append({"role": "assistant", "content": answer})
