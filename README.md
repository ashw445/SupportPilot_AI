# SupportPilot – AI-Powered Customer Support Ticket Agent

**SupportPilot** is a Flask-based customer support ticket classification, triage, and resolution assistant designed to streamline incoming ticket handling.

The application classifies incoming tickets into categories, predicts issue severity and priority levels, generates RAG-backed resolutions from a knowledge base and training data, and supports CSV import/export alongside ticket lifecycle management.

---

## Key Features

* **Automated Ticket Classification:** Cleans ticket text (`title: description`) and classifies tickets using a serialized model (`models/ticket_classifier.pkl`), falling back to `Uncategorized` when confidence is below the threshold (`0.2` by default).
* **Severity & Priority Detection:** Evaluates keyword rules to assign severity (`Critical`, `High`, `Medium`, `Low`) and maps them to ticket priorities (`P1`, `P2`, `P3`, `P4`).
* **RAG Resolution Pipeline:** Uses `KnowledgeRetriever` and `RAGPipeline` (seeded with `data/knowledge_base.json` and `data/training_data.json`) to analyze tickets, retrieve relevant documents, and generate suggested resolutions.
* **Ticket & Knowledge Base Management:** Supports creating tickets, updating ticket statuses, deleting tickets, re-running RAG resolution per ticket, and tracking summary metrics and resolution windows (`24h`, `48h`, `7d`).
* **CSV Import & Export:** Supports bulk ticket creation via CSV upload, importing/exporting knowledge base articles as CSV, and exporting tickets (with optional RAG enrichment).
* **Interactive Web Interface:** Serves a Flask web UI (`templates/index.html`) backed by JSON and CSV endpoints.

---

## Tech Stack

* **Language:** Python
* **Web Framework:** Flask
* **Machine Learning & Data:** Scikit-learn, Pandas
* **Model Serialization:** Joblib
* **Data Storage:** SQLite (`tickets.db`) & JSON (`data/knowledge_base.json`, `data/training_data.json`)

---

## Installation

1. Clone the repository and navigate to the project directory:
   ```bash
   git clone <repository-url>
   cd SupportPilot
