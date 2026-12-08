# SupportPilot – AI-Powered Customer Support Ticket Agent

**SupportPilot** is an AI-powered customer support ticket classification and resolution agent designed to automate and streamline support workflows. Leveraging Natural Language Processing (NLP) and Machine Learning, it analyzes incoming tickets to automatically assign categories, detect priority levels, and recommend resolutions—reducing manual triage and accelerating response times.

## Key Features

* **Automated Ticket Classification:** Categorizes incoming tickets based on issue descriptions using trained NLP and Machine Learning models.

* **Priority Detection:** Assigns urgency levels (`Low`, `Medium`, `High`, `Critical`) to help support teams triage effectively.

* **AI-Powered Resolution Suggestions:** Recommends relevant, context-aware solutions to assist support agents.

* **End-to-End Ticket Management:** Supports creating, viewing, updating, and tracking tickets across lifecycle statuses (`Open`, `In Progress`, `Resolved`, `Closed`).

* **Model Persistence:** Uses `Joblib` to serialize and load trained models and text vectorizers without retraining on startup.

* **Interactive Web Interface:** Provides an accessible UI for ticket submission, triage, and status management.

## Tech Stack

* **Language:** Python

* **Machine Learning & NLP:** Scikit-learn, Pandas

* **Model Serialization:** Joblib

* **Web Framework:** Streamlit / Flask

* **Data Storage:** CSV / Relational Database

## Project Structure

```
SupportPilot/
├── app.py                         # Main Flask application & UI entry point
├── classifier.py                  # ML model training & evaluation script
├── preprocessing.py               # Text cleaning & NLP preprocessing pipeline
├── dataset.csv                    # Customer support ticket dataset
├── requirements.txt               # Project dependencies
├── README.md                      # Project documentation
├── templates/
│   ├── index.html                 # HTML File
│   └── resolution.html                 # HTML File
├── models/
│   └── ticket_classifier.pkl      # Serialized classification model
├── data/
│   ├── knowledge_base.json        # Troubleshooting knowledge base for RAG
│   └── training_data.json         # Structured training records
└── rag/
    ├── __init__.py
    ├── analyzer.py                # Query & ticket context analyzer
    ├── csv_handler.py             # CSV data ingestion & formatting
    ├── generator.py               # Resolution response generator
    ├── pipeline.py                # End-to-end RAG orchestration pipeline
    └── retriever.py               # Knowledge base document retriever

```

## Installation & Setup

1. **Clone the repository**

   ```
   git clone <repository-url>
   cd SupportPilot
   
   ```

2. **Create and activate a virtual environment**

   ```
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux / macOS
   source venv/bin/activate
   
   ```

3. **Install dependencies**

   ```
   pip install -r requirements.txt
   
   ```

4. **Run the application**

   * **Using Streamlit:**

     ```
     streamlit run app.py
     
     ```

   * **Using Flask:**

     ```
     python app.py
     
     ```

## How It Works

1. **Submission:** A user or support agent submits a ticket containing an issue description.

2. **Preprocessing:** `preprocessing.py` cleans, normalizes, and vectorizes the raw text using the saved vectorizer.

3. **Inference:** The loaded `Joblib` classifier predicts the ticket category and priority level.

4. **Resolution:** The system generates a recommended resolution based on the predicted category and issue context.

5. **Tracking:** The ticket, predictions, and status (`Open`) are stored in the database/CSV for agent review and closure.

## Model Persistence

SupportPilot uses **Joblib** to persist trained artifacts so the application can run inference immediately on startup.

**Saving Artifacts (`model.py`):**

```
import joblib

joblib.dump(model, "models/ticket_classifier.joblib")
joblib.dump(vectorizer, "models/vectorizer.joblib")

```

**Loading Artifacts (`app.py`):**

```
import joblib

model = joblib.load("models/ticket_classifier.joblib")
vectorizer = joblib.load("models/vectorizer.joblib")

```

## Testing Checklist

* **Model Serialization:** Verify `ticket_classifier.joblib` and `vectorizer.joblib` save, load, and produce identical predictions before and after serialization.

* **Classification & Priority:** Validate category and priority predictions across diverse support scenarios.

* **Resolution Relevance:** Confirm recommended resolutions align with submitted issue descriptions.

* **CRUD & Persistence:** Verify ticket creation, retrieval, and status transitions persist accurately.

* **Edge Cases:** Test empty inputs, special characters, and malformed payloads for graceful error handling.

## Future Enhancements

* \[ \] **LLM Integration:** Upgrade resolution generation using Large Language Models (LLMs) for dynamic, multi-turn responses.

* \[ \] **Sentiment Analysis:** Detect customer frustration to automatically boost ticket priority.

* \[ \] **Analytics Dashboard:** Real-time metrics for ticket volume, resolution time, and category distribution.

* \[ \] **Multilingual Support:** Classify and resolve tickets across multiple languages.

* \[ \] **CRM & Email Integrations:** Ingest tickets directly from email and sync with external CRM tools.

* \[ \] **Human-Agent Escalation:** Automated routing for complex or unresolved tickets.

## Project Context & Author

* **Milestone:** Milestone 2 – AI-Powered Customer Support Ticket Classification and Resolution Agent

* **Program:** Infosys Internship Project

---

* **Author:** **Ashwin Raghu**

**SupportPilot – Making Customer Support Smarter with AI!**
