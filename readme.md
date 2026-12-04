# 🧠 HR Attrition Prediction & Retention Intelligence System (Agentic AI)

An end-to-end **Agentic AI & Hybrid Graph-RAG HR Assistant** built with **LangGraph**, **Scikit-Learn**, **Neo4j**, and **ChromaDB**. This system combines classical Machine Learning attrition risk scoring with Knowledge Graph relational queries and Vector-based HR policy retrieval to help HR teams predict employee turnover, uncover root causes, and recommend actionable retention strategies.

## 🏗️ System Architecture

The assistant orchestrates three specialized intelligence layers via a **LangGraph** multi-tool agent (`app_v3.py` / `used_tools_3.py`):

1. **Predictive ML Layer (`Scikit-Learn` + `Joblib`)**: Evaluates employee features (satisfaction metrics, tenure, compensation, overtime, and promotion history) using a trained classification pipeline (`models/ML_model.joblib`) to estimate attrition probability and key risk drivers.

2. **Knowledge Graph Layer (`Neo4j`)**: Models structured organizational relationships (`Employee`, `Department`, `JobRole`, `Manager`, attrition patterns, and peer comparisons) to answer multi-hop relational queries.

3. **Policy & Guidelines RAG Layer (`ChromaDB` + HuggingFace Embeddings)**: Performs semantic search over internal HR policy documents (burnout prevention, promotion criteria, retention playbooks, and career growth guidelines) to ground recommendations in company policy.

## 📂 Repository & Folder Structure

```
Agentic AI/
├── chroma_hr_db/                     # Persisted ChromaDB vector store for HR policy documents
├── data/                             # Raw tabular dataset & unstructured HR policy markdown/docs
│   ├── employee_development_gr...md  # Career growth & L&D policy guidelines
│   ├── employee_retention_engag...md # Employee engagement & retention strategies
│   ├── employee_retention_guideli...md# Standard retention intervention protocols
│   ├── general_hr_policies_handbo...md# General HR handbook & workplace policies
│   ├── overtime_burnout_preventi...md # Overtime limits & burnout prevention policies
│   ├── promotion_criteria_career_...md# Promotion eligibility & career ladder criteria
│   └── WA_Fn-UseC_-HR-Employee...csv # IBM HR Analytics Employee Attrition dataset
├── models/                           # Saved ML artifacts & local HuggingFace embedding caches
│   ├── hf_cache/                     # Primary HuggingFace model/tokenizer cache
│   ├── hf_cache2/                    # Secondary HuggingFace cache
│   └── ML_model.joblib               # Serialized Scikit-Learn attrition prediction pipeline
├── neo4j/                            # Neo4j Aura / local instance credentials & connection config
│   └── Neo4j-25804acd-Created-2...txt# Neo4j connection URI, username, and password reference
├── .env                              # Environment variables (LLM API keys, Neo4j credentials, etc.)
├── Agentic AI Projects.pdf           # Project specification & architectural requirements
├── DS project discussion.pdf         # Data science methodology & design notes
├── ML_model3.ipynb                   # EDA, preprocessing, model comparison & training of ML_model.joblib
├── chromadb_pipeline.ipynb           # Document chunking, embedding & ingestion into chroma_hr_db/
├── neo4j_hr-v4.ipynb                 # Graph schema design & ingestion of HR CSV data into Neo4j
├── langgraph_agent_v3.ipynb          # Interactive prototyping & testing of the LangGraph agent workflow
├── langgraph_agent_qwen.ipynb        # Experimental LangGraph agent variant powered by Qwen LLM
├── used_tools_3.py                   # Modular LangChain/LangGraph tools (ML predictor, Neo4j Cypher, Chroma RAG)
└── app_v3.py                         # Main application entry point (UI / API server for the HR Agent)

```

## ⚙️ Prerequisites & Environment Setup

### 1. Python Environment

Ensure you have **Python 3.10+** installed. Create and activate a virtual environment, then install the required dependencies:

```
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install langchain langgraph langchain-community langchain-huggingface chromadb neo4j scikit-learn pandas numpy joblib python-dotenv streamlit

```

*(Note: Install `streamlit`, `gradio`, or `fastapi` depending on the frontend framework configured inside `app_v3.py`.)*

### 2. Environment Variables (`.env`)

Configure your `.env` file in the root directory using the credentials from `neo4j/Neo4j-25804acd-Created-2...txt` and your LLM provider:

```
# LLM Configuration (e.g., OpenAI, Groq, OpenRouter, or HuggingFace)
OPENAI_API_KEY=your_api_key_here
# GROQ_API_KEY=your_groq_key_here

# Neo4j Database Credentials
NEO4J_URI=neo4j+s://25804acd.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password_here

# Local Paths & Caches
HF_HOME=./models/hf_cache
CHROMA_DB_DIR=./chroma_hr_db
MODEL_PATH=./models/ML_model.joblib

```

## 🚀 How to Run the Project

### Step 1: Build the Data & Model Artifacts *(Optional — Pre-built artifacts are already included)*

If you want to rebuild the databases or retrain the ML model from scratch, run the notebooks in the following order:

1. **Train the Attrition Model (`ML_model3.ipynb`)**:

   * Loads `data/WA_Fn-UseC_-HR-Employee...csv`, performs preprocessing and cross-validation, and exports `models/ML_model.joblib`.

2. **Populate the Vector Store (`chromadb_pipeline.ipynb`)**:

   * Reads the markdown policy files in `data/`, splits them into semantic chunks, generates embeddings (cached in `models/hf_cache`), and persists the index to `chroma_hr_db/`.

3. **Populate the Knowledge Graph (`neo4j_hr-v4.ipynb`)**:

   * Connects to your Neo4j instance and loads employee records, departments, roles, and attrition relationships into the graph database.

### Step 2: Test the Agent Workflows in Jupyter *(Optional)*

* Open `langgraph_agent_v3.ipynb` (or `langgraph_agent_qwen.ipynb` for the Qwen-based setup) to inspect tool routing, Cypher query generation, and multi-step reasoning traces.

### Step 3: Launch the Application (`app_v3.py`)

Run the main application script from the root `Agentic AI` directory:

```
# open the terminal of the project folder then copy-paste
streamlit run app_v3.py

```

## 💬 Example Queries Supported by the Agent

* **Attrition Risk Assessment (ML Tool):**

  > *"What is the attrition risk for an R&D Sales Executive working overtime with low job satisfaction and 4 years since their last promotion?"*

* **Organizational & Graph Insights (Neo4j Tool):**

  > *"Which departments have the highest attrition rate among employees who work overtime, and what is their average monthly income?"*

* **Policy-Grounded Retention Plan (ChromaDB RAG + ML + Graph):**

  > *"Employee #1042 has a high risk of leaving due to burnout and promotion stagnation. Based on our company's retention and promotion policies, what concrete actions should their manager take?"*