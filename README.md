# SupportPilot – AI-Powered Customer Support Ticket Agent

**SupportPilot** is an AI-powered customer support ticket classification and resolution agent designed to streamline support workflows. Using Natural Language Processing (NLP) and Machine Learning, it analyzes incoming tickets to automatically assign categories, detect priority levels, and recommend resolutions—reducing manual triage and accelerating response times.

---

## Key Features

* **Automated Ticket Classification:** Categorizes incoming tickets based on issue descriptions using trained NLP models.
* **Priority Detection:** Assigns urgency levels (`Low`, `Medium`, `High`, `Critical`) to help teams triage effectively.
* **AI-Powered Resolution Suggestions:** Recommends context-aware solutions to assist support agents.
* **End-to-End Ticket Management:** Supports creating, viewing, updating, and tracking tickets across lifecycle statuses (`Open`, `In Progress`, `Resolved`, `Closed`).
* **Model Persistence:** Uses `Joblib` to serialize and load trained models and text vectorizers without retraining on startup.
* **Interactive Web Interface:** Provides an accessible UI for ticket submission, triage, and status management.

---

## Tech Stack

* **Language:** Python
* **Machine Learning & NLP:** Scikit-learn, Pandas
* **Model Serialization:** Joblib
* **Web Framework:** Streamlit / Flask *(keep whichever framework you implemented)*
* **Data Storage:** CSV / Relational Database

---

## Project Structure

```text
SupportPilot/
├── app.py                        # Main application & UI entry point
├── model.py                      # ML model training & evaluation script
├── preprocessing.py              # Text cleaning & NLP preprocessing pipeline
├── dataset.csv                   # Customer support ticket dataset
├── requirements.txt              # Project dependencies
├── README.md                     # Project documentation
└── models/
    ├── ticket_classifier.pkl  # Serialized classification model
    └── data        
