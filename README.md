# 📊 Conversational AI Business Intelligence Dashboard

> **Transform raw data into interactive boardroom-ready dashboards using everyday language.**

![Hackathon App](https://img.shields.io/badge/Status-Hackathon_Ready-brightgreen) ![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue) ![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B) ![LLM](https://img.shields.io/badge/LLM-Llama_3_%2B_Groq-black)

Traditional Business Intelligence (BI) tools are powerful but have an incredibly steep learning curve. Executives and non-technical stakeholders are often forced to rely on Data Teams for even the simplest dashboard modifications, creating massive operational bottlenecks.

This project democratizes data. By leveraging state-of-the-art Large Language Models (LLMs) and a custom data routing engine, we've built a system that allows **anyone to generate accurate, interactive visual dashboards simply by typing what they want to see.**

## ✨ Features (Hackathon Highlights)

*   **🗣️ Natural Language to SQL/Pandas:** Ask "Show me the top 5 product categories by revenue" and watch the dashboard build itself.
*   **🧠 Conversational Memory:** Chat with your data. Start with a broad chart, then simply say "Now filter this for Q3" and the AI will remember your previous context and update the dashboard intelligently. *(Hackathon Bonus points!)*
*   **📂 Data Agnostic (Bring Your Own CSV):** You aren't locked into a hardcoded dataset. Drag and drop any CSV file, and the AI will dynamically extract the schema and let you query your own data securely. *(Hackathon Bonus points!)*
*   **🛡️ Hallucination-Proof Architecture:** The LLM does not write raw SQL (which is prone to hallucinations and injection attacks). It writes strict JSON intents which our internal Data Engine executes safely against the dataframe.
*   **📥 Native Exports:** Download AI-filtered data as formatted CSVs or export generated charts directly as PNGs for your presentations.
*   **💎 Premium Glassmorphism UI:** A completely custom, dark-theme UI with responsive KPI metric cards, breaking out of generic dashboard aesthetics.

## 🏗️ Architecture Stack

This application is decoupled into an intelligent multi-agent pipeline:

1.  **Frontend (Streamlit + Plotly):** Handles the custom conversational UI and renders interactive D3/Plotly charts dynamically.
2.  **LLM Engine (Groq Llama 3 70B):** Translates user requests (plus dynamic schema RAG) into strict JSON visualization intents at >800 tokens per second.
3.  **Data Engine (Pandas):** Receives the JSON intent, validates it against the uploaded schema, and performs the grouping, filtering, and metric aggregations entirely locally (your data never leaves the server).
4.  **Insight Engine:** Re-analyzes the aggregated summary tables to generate a punchy, human-readable takeaway of the generated data.

```mermaid
graph LR
A[User Prompt] --> B(Streamlit Frontend)
B --> C{LLM Engine on Groq}
C -.->|Schema Context| B
C -->|Strict JSON Intent| D{Data Engine}
D -->|Aggregated Data| E[Plotly Renderer]
D -->|Aggregated Data| F[Insight Engine]
E --> G(Interactive Dashboard)
F --> G
```

## 🚀 Setup & Installation (Local Environment)

Follow these instructions to run the dashboard on your local machine.

### 1. Clone the repository
```bash
git clone <your-public-repo-url>
cd conversational-bi-dashboard
```

### 2. Install Dependencies
It is recommended to use a virtual environment (`venv`).
```bash
pip install -r requirements.txt
```

### 3. Environment Variables
You need a Groq API key to power the LLM inference.
1. Get a key from [Groq Console](https://console.groq.com/).
2. Copy the `.env.example` file and rename it to `.env`:
```bash
# On Windows
copy .env.example .env

# On Mac/Linux
cp .env.example .env
```
3. Open `.env` and paste your key: `GROQ_API_KEY=your-groq-api-key-here`

### 4. Run the Dashboard
```bash
streamlit run app.py
```
The application will launch in your browser at `http://localhost:8501`.

## 📈 Example Queries to Try
1. *"Show me total claims by policy type"*
2. *"Trend of claim amounts over time"*
3. *"Compare claims by status in a pie chart"*
4. *"Top 5 incidents with highest claim amount"*
5. **(Memory Example)** → After query #1, toggle memory and ask: *"Now filter this to only show claims over $5000"*
http://localhost:8501