# Chat with Your Database (RAG-Powered SQL Chatbot)

A **Retrieval-Augmented Generation (RAG)** powered chatbot that allows users to query databases using **natural language** and get accurate results via **automatically generated SQL queries**.

---

## 🚀 Features

* 💬 Natural language to SQL query generation
* 🔎 RAG-based schema and context retrieval
* 🧠 LLM-powered intelligent query understanding (Ollama – `gemma3`)
* 🧹 SQL query cleaning and validation
* 🗄️ MySQL database integration
* 📊 Results displayed as DataFrames or raw output
* ⚡ Streamlit-based interactive UI
* 🔌 Modular and extensible architecture (supports any dataset/domain)

---

## 🏗️ Architecture

```
User Input
   ↓
Retriever (RAG)
   ↓
Context (Schema / Metadata)
   ↓
LLM (SQL Generation)
   ↓
SQL Query Cleaning
   ↓
Database Execution
   ↓
Result Display (DataFrame / Raw Output)
```

---

## 🛠️ Tech Stack

* **Frontend**: Streamlit
* **LLM**: Ollama (`gemma3`)
* **Orchestration**: LangChain
* **Database**: MySQL
* **ORM / Connectivity**: SQLAlchemy, PyMySQL
* **RAG Layer**: Custom Retriever

---

## 📂 Datasets

* Uses publicly available datasets (e.g., Kaggle – medical datasets in this project)
* Designed to support **any structured dataset**

### Database Integration

* Data is **ingested into a MySQL database**
* Connected to the application using:

  * SQLAlchemy
  * PyMySQL

### 📑 Metadata Requirement (Critical for RAG)

Each dataset must include a **metadata file** that helps the retriever provide schema context to the LLM.

#### Example Metadata Schema:

```json
{
  "dataset_name": "heart_disease",
  "description": "Dataset used to predict heart disease risk based on clinical features such as age, cholesterol, blood pressure, and ECG results.",
  "use_cases": [
    "predict heart disease",
    "analyze cardiovascular risk",
    "study impact of cholesterol and blood pressure"
  ],
  "table_name": "heart_data",
  "columns": {
    "Age": "Age of patient in years",
    "Sex": "Gender (M/F)",
    "ChestPainType": "Type of chest pain (TA, ATA, NAP, ASY)",
    "RestingBP": "Resting blood pressure (mm Hg)",
    "Cholesterol": "Serum cholesterol (mg/dl)",
    "FastingBS": "Fasting blood sugar >120 mg/dl (1=true, 0=false)",
    "RestingECG": "ECG result (Normal, ST, LVH)",
    "MaxHR": "Maximum heart rate",
    "ExerciseAngina": "Exercise-induced angina (Y/N)",
    "Oldpeak": "ST depression",
    "ST_Slope": "Slope of ST segment",
    "HeartDisease": "Target variable (1=disease, 0=normal)"
  },
  "keywords": [
    "heart",
    "cardio",
    "disease",
    "cholesterol",
    "blood pressure",
    "ECG",
    "angina",
    "heart risk"
  ]
}
```

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/arpit1507/Chat-with-the-database.git
cd Chat-with-the-database
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Install Ollama (Optional but Recommended)

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama run gemma3:270m
```

---

## ▶️ Running the App

```bash
streamlit run app.py
```

Then open your browser at:

```
http://localhost:8501
```
---

## 📌 Use Cases

* Healthcare data analysis
* Business intelligence dashboards
* Data exploration without SQL knowledge
* Internal data tools for non-technical users

---

## 🔮 Future Work

* ✅ Add support for multiple databases (PostgreSQL, SQLite)
* 📈 Query result visualization (charts & graphs)
* 🧠 Fine-tuned LLM for better SQL accuracy
* 🔐 Role-based access control for secure querying
* 🗂️ Multi-table joins with improved reasoning
* 🌐 Deploy as a web app (Docker + Cloud)

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repo
2. Create a new branch (`feature/your-feature`)
3. Commit changes
4. Open a Pull Request

