
# Tata Play Subscriber Retention & Support Copilot

## Overview

The Tata Play Subscriber Retention & Support Copilot is a Python-based data analytics and AI-assisted project designed to analyze subscriber churn, identify customer segments, classify support tickets, retrieve relevant policy information, and generate retention recommendations.

The project includes four parts:

- **Part A:** Data cleaning, quality analysis, SQLite database creation, and SQL analysis.
- **Part B:** Machine learning-based subscriber churn prediction.
- **Part C:** Customer segmentation, recharge analysis, and retention prioritization.
- **Part D:** Support ticket classification, structured information extraction, policy retrieval, and retention briefs.

The project uses an offline mock LLM. No paid API or external LLM key is required.

## Reproduce

Run these commands from the project root directory using PowerShell.

1. Create a virtual environment:

   ```powershell
   python -m venv .venv
   ```

2. Activate the environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

4. Generate the raw datasets:

   ```powershell
   python generate_data.py
   ```

5. Inspect the raw datasets:

   ```powershell
   python inspect_data.py
   ```

6. Clean the datasets and create the SQLite database:

   ```powershell
   python clean_data.py
   ```

7. Run the SQL analysis:

   ```powershell
   python run_sql.py
   ```

8. Build the machine learning features:

   ```powershell
   python build_features.py
   ```

9. Train and evaluate churn prediction models:

   ```powershell
   python train_model.py
   ```

10. Perform customer segmentation and retention prioritization:

    ```powershell
    python build_segments.py
    ```

11. Classify support tickets:

    ```powershell
    python classify_tickets.py
    ```

12. Extract structured ticket information:

    ```powershell
    python extract_tickets.py
    ```

13. Retrieve relevant policy information and evaluate retrieval:

    ```powershell
    python build_rag.py
    ```

14. Generate subscriber retention briefs:

    ```powershell
    python copilot.py
    ```

## Part A

### Data Cleaning and SQL Analysis

- Generated synthetic subscriber, recharge, plan, and support ticket datasets.
- Inspected raw data for missing values, duplicates, and inconsistent values.
- Removed exact duplicate records and standardized selected categorical values.
- Preserved missing values without performing imputation.
- Stored cleaned subscriber, recharge, and plan data in CSV files.
- Created a SQLite database containing the cleaned tables.
- Implemented SQL queries to analyze subscriber counts, churn, city distribution, and recharge performance.

**Outputs:**

- `data/clean/subscribers.csv`
- `data/clean/recharges.csv`
- `data/clean/plans.csv`
- `data/tataplay.db`
- `sql/queries.sql`

## Part B

### Churn Prediction

- Built subscriber-level features using historical data available up to March 31, 2026.
- Excluded leakage-related columns from model training.
- Compared classification models using validation data.
- Used cross-validation and hyperparameter tuning for model selection.
- Selected a classification threshold based on the business cost of missed churn and unnecessary retention offers.
- Evaluated the selected model on the held-out test dataset.

**Test results:**

- Accuracy: 77.71%
- Precision: 48.95%
- Recall: 90.29%
- F1-score: 63.48%
- False Positives: 97
- False Negatives: 10
- Test Cost: INR 41,100

**Outputs:**

- `outputs/churn_model.joblib`
- `outputs/test_scores.csv`

## Part C

### Customer Segmentation and Retention Prioritization

- Applied StandardScaler to customer behavior features.
- Used K-Means clustering to identify subscriber segments.
- Compared clustering configurations and selected three customer segments.
- Analyzed relationships between tenure, viewing hours, and recharge amounts.
- Used Ridge and Lasso regression for recharge prediction analysis.
- Identified high-priority subscribers using churn risk and expected revenue at risk.
- Generated recommended retention actions.

**Identified segments:**

1. Loyal & Engaged
2. Growing Subscribers
3. Low Engagement

**Outputs:**

- `outputs/segments.csv`
- `outputs/retention_priority.csv`

## Part D

### Support Copilot and Policy Retrieval

- Classified support tickets into cancellation, billing, signal, and plan-change categories.
- Used an offline mock LLM through `llm_client.py`.
- Extracted structured ticket information using Pydantic validation.
- Implemented retry handling for rate limits and invalid extraction responses.
- Retrieved relevant policy text using lexical matching.
- Evaluated policy retrieval results.
- Generated subscriber retention briefs using churn risk, subscriber information, and retrieved policy context.
- Validated generated brief fields and policy source references.

**Outputs:**

- `outputs/ticket_classification.csv`
- `outputs/ticket_extractions.jsonl`
- `outputs/rag_eval.csv`
- `outputs/retention_briefs.jsonl`

## Limitations and Next Steps

- The datasets are synthetic and may not represent actual subscriber behavior.
- Churn predictions depend on the quality and coverage of available features.
- K-Means clustering is sensitive to feature selection and scaling.
- Policy retrieval currently uses lexical matching rather than a semantic embedding-based retrieval system.
- The offline mock LLM provides deterministic demonstration responses and is not a production LLM.
- Ticket extraction may require additional validation and error-handling improvements.
- Retention recommendations should be checked against complete offer eligibility, approval, and subscriber history before real-world use.
- Future improvements include semantic search, more comprehensive policy validation, real-world data integration, and deployment through a user-friendly dashboard.

