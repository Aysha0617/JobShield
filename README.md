# JobShield — Fake Job and Internship Offer Detector

**Live App:** https://jobshieldfakejob.streamlit.app/

JobShield is a BCA final-year Machine Learning and Natural Language Processing (NLP) web application developed at **PSGR Krishnammal College for Women** to help students and job seekers verify whether a job or internship offer is genuine or potentially fraudulent before sharing personal documents or paying money.

---

## Features

- **ML + Concept-Based Risk Engine (`0–100` Risk Score):** Combines calibrated supervised ML probabilities (`Calibrated LinearSVC` with `ColumnTransformer` over TF-IDF + 8 structured signals) with concept-based English/Tamil/Tanglish scam rules (payment demand, sensitive data, identity before interview, chat-only interview, bait/pressure, channel flags, and trust-signal discounts) into **Low Risk**, **Borderline**, and **High Risk** levels.
- **Single Offer & Batch Check Tabs:** Analyze a single `.pdf`, `.txt`, or pasted message, or switch to the **Batch Check** tab to upload a CSV (`text` column + optional `label` column), inspect Risk Scores and red flags, view accuracy/confusion matrix when labels exist, and download results.
- **One-Click Demo Samples:** Test immediately with **Genuine**, **Scam**, and **Tanglish Scam** examples.
- **Explainable Output:** Colour-coded risk meter, severity-tagged red-flag chips (`+weight`), highlighted suspicious words inside the offer text, top positive/negative ML terms, and risk-based **"What should I do?"** guidance.
- **Model Insights & Student Safety Guide:** Interactive comparison tables, confusion matrix, common Indian internship scam patterns, and direct reporting links (**cybercrime.gov.in** and helpline **1930**).
- **Cloud-Ready Deployment:** Relative `models/` paths, automatic runtime NLTK resource download with safe fallbacks, and dark navy/teal Streamlit theme.

---

## Screenshots

Save UI screenshots in `docs/screenshots/` to display them here:

| Analyze Offer (Risk Meter & Red Flags) | Model Insights & Confusion Matrix | Safety Guide & Scam Reporting |
| --- | --- | --- |
| ![Analyze Offer](docs/screenshots/analyze_offer.png) | ![Model Insights](docs/screenshots/model_insights.png) | ![Safety Guide](docs/screenshots/safety_guide.png) |

---

## Tech Stack

- **Python 3.12** — Core language
- **Pandas & NumPy** — Data loading, deduplication, and feature engineering
- **NLTK** — Text tokenization, stopword removal, WordNet lemmatization (with runtime auto-download and safe fallbacks)
- **Scikit-learn** — `ColumnTransformer` (`TfidfVectorizer` + `MaxAbsScaler`), `CalibratedClassifierCV(LinearSVC)`, `LogisticRegression`, `MultinomialNB`, `StratifiedKFold` CV
- **Streamlit** — Interactive dark-themed web interface
- **Joblib, OpenPyXL & pypdf** — Model serialization, Excel loading, and PDF offer extraction

---

## Model Evolution & Before vs. After Metrics

| Stage / Experiment | Evaluation Split | Threshold | Accuracy | Fake Precision | Fake Recall | Fake F1 | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original Baseline** *(with duplicates, 17,880 rows)* | Held-Out Test (`3,576` rows) | `0.50` | 0.9930 | 0.9684 | 0.8844 | 0.9245 | 0.9907 |
| **Deduplicated + Number-Preserving** *(15,442 rows)* | Held-Out Test (`3,089` rows) | `0.50` | 0.9877 | 0.9515 | 0.7481 | 0.8376 | 0.9769 |
| **Task 1 — `ColumnTransformer` + CV Threshold** *(15,442 rows)* | 5-Fold CV Mean (`12,353` train) | `0.32` | 0.9858 | 0.8540 | 0.8080 | 0.8295 | 0.9883 |
| **Task 1 — `ColumnTransformer` + CV Threshold** *(15,442 rows)* | Held-Out Test (`3,089` rows) | `0.32` | 0.9883 | 0.8862 | 0.8321 | 0.8583 | 0.9893 |
| **Task 2 — Merged (+300 Indian Samples)** *(15,742 rows)* | 5-Fold CV Mean (`12,593` train) | `0.37` | 0.9852 | 0.8561 | 0.8560 | 0.8555 | 0.9893 |
| **Task 2 — Merged (Final Model)** *(15,742 rows)* | Combined Test (`3,149` rows) | `0.37` | **0.9876** | **0.8861** | **0.8696** | **0.8777** | **0.9911** |
| **Task 2 — Subset: Original Postings** | Original Test (`3,089` rows) | `0.37` | 0.9874 | 0.8594 | 0.8397 | 0.8494 | 0.9892 |
| **Task 2 — Subset: Indian Samples** | Indian Test (`60` rows) | `0.37` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

See [docs/results_dedup_cv.md](docs/results_dedup_cv.md), [docs/evaluation_baseline.md](docs/evaluation_baseline.md), [docs/evaluation_report.md](docs/evaluation_report.md), [docs/error_analysis.md](docs/error_analysis.md), and [notebooks/eda.ipynb](notebooks/eda.ipynb) for detailed charts, evaluation tables, confusion matrices, and ROC curves.

### Unseen, Holdout & Fresh Evaluation (Before vs. After Concept Rules & Honest Risk Levels)

*Scam caught when Risk Level is **Borderline** (35–49 or ML Fake with score < 35) or **High Risk** (50+ or any Payment Demand / Sensitive Data flag).*

| Evaluation Suite | Stage | Rows | Accuracy | Fake Precision | Fake Recall | Fake F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `tests/unseen_messages.csv` *(all `seen=0`)* | Before (`docs/evaluation_baseline.md`) | 80 | 0.7625 | 1.0000 | 0.5250 | 0.6885 |
| `tests/unseen_messages.csv` *(all `seen=0`)* | **After (`docs/evaluation_report.md`)** | 80 | **0.9500** | **0.9286** | **0.9750** | **0.9512** |
| `tests/holdout_messages.csv` *(`seen=0`)* | Before (`docs/evaluation_baseline.md`) | 43 | 0.9535 | 1.0000 | 0.8824 | 0.9375 |
| `tests/holdout_messages.csv` *(`seen=0`)* | **After (`docs/evaluation_report.md`)** | 43 | **0.9767** | **0.9444** | **1.0000** | **0.9714** |
| `tests/fresh_messages.csv` *(all rows)* | Before (`docs/evaluation_baseline.md`) | 3 | 0.3333 | 0.0000 | 0.0000 | 0.0000 |
| `tests/fresh_messages.csv` *(all rows)* | **After (`docs/evaluation_report.md`)** | 3 | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| Original Postings Test *(kept model)* | Unchanged (`t=0.37`) | 3,089 | 0.9874 | 0.8594 | 0.8397 | 0.8494 |

*(Note: In Step 5, retraining on the expanded 2,000-row varied Indian dataset with `char_wb` (2–5) n-grams, 5 concept features, and 5-fold `GroupKFold` grouped by `scam_type + style` reached `0.9234` grouped CV Fake F1 for `Calibrated LinearSVC`, vs. `0.9141` Logistic Regression and `0.8990` Random Forest, but lowered Original Test Set Fake Recall from `0.8397` to `0.7786` (`0.7863` at `C=2.0`). Per our strict acceptance rule, the saved production model was kept at `Calibrated LinearSVC (Word + Structured)`, `t = 0.37`, paired with the generalized concept rules and honest Risk Levels. Multilingual `sentence-transformers` was skipped because PyTorch + transformer dependencies exceed Streamlit Community Cloud's lightweight deployment footprint.)*

---

## Project Structure

```text
jobshield/
├── .streamlit/
│   └── config.toml                # Dark navy & teal Streamlit theme + server config
├── data/
│   ├── raw/
│   │   ├── indian_scams.csv       # ~2,000 varied synthetic Indian scam & genuine samples (45% Tamil/Tanglish)
│   │   └── fake_job_postings.csv.xlsx  # (Local only, excluded by .gitignore)
│   └── processed/                 # (Local only, excluded by .gitignore)
├── docs/
│   ├── screenshots/               # App screenshot placeholders
│   ├── error_analysis.md          # Baseline & after holdout error analysis + Risk Score bands
│   ├── evaluation_baseline.md     # Baseline metrics on unseen, holdout, and fresh CSVs
│   ├── evaluation_report.md       # Final evaluation summary across unseen, holdout, and fresh CSVs
│   └── results_dedup_cv.md        # Before vs. after deduplication & CV report
├── models/
│   ├── jobshield_pipeline.joblib  # Saved ColumnTransformer + Calibrated LinearSVC pipeline
│   ├── metrics.json               # Final model CV, combined, subset, and unseen/holdout metrics
│   └── metrics_baseline.json      # Original baseline metrics backup
├── notebooks/
│   └── eda.ipynb                  # Exploratory data analysis & model evaluation notebook
├── scripts/
│   └── evaluate.py                # End-to-end evaluator for unseen/holdout/fresh CSV suites
├── src/
│   ├── __init__.py                # Package marker
│   ├── concepts.py                # Context-aware English/Tamil/Tanglish scam & trust concept rules
│   ├── preprocess.py              # Text cleaning, number/currency tokens, NLTK loaders, structured features
│   ├── train.py                   # Deduplication, dataset merge, CV threshold tuning, training
│   └── predict.py                 # Inference, concept red flags, 0-100 Risk Score, Borderline/High Risk tiers
├── tests/
│   ├── fresh_messages.csv         # Evaluation-only targeted weak-point messages
│   ├── holdout_messages.csv       # Evaluation-only holdout messages (never used for training/tuning/rules)
│   ├── unseen_messages.csv        # Evaluation-only 80 unseen messages across styles & Tamil/Tanglish
│   └── test_jobshield.py          # Automated unittest suite
├── app.py                         # Streamlit web application
├── requirements.txt               # Pinned Python dependencies
├── .gitignore                     # Excludes .venv/, large datasets, and local caches
└── README.md                      # Project documentation
```

---

## How to Run Locally (Windows PowerShell)

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Run the Streamlit web app

```powershell
python -m streamlit run app.py
```

*(Using `python -m streamlit` avoids Windows Smart App Control blocks on unsigned `.exe` wrappers inside `.venv\Scripts\`.)*

### 4. (Optional) Retrain the ML model & run tests

```powershell
python -m src.train
python -m unittest discover -s tests -v
```

*(Retraining requires the full `data/raw/` dataset files locally; inference in `app.py` reads only from `models/`. `tests/holdout_messages.csv`, `tests/fresh_messages.csv`, and `tests/unseen_messages.csv` are strictly for evaluation and are never used in training, threshold tuning, or rule design.)*

---

## Limitations

- **Self-Created Indian Samples:** `data/raw/indian_scams.csv` contains 2,000 **self-created** synthetic samples (`1,000` fake + `1,000` genuine, 45% Tamil/Tanglish) across varied styles, roles, and scam types. While expanded to reduce template repetition, synthetic samples are still cleaner than wild real-world messages and require ongoing evaluation on real student reports.
- **Heuristic Concept Weights:** The `0–100` Risk Score blends ML probability (`65%`) with concept-based rule scores (`35%`) plus trust-signal discounts (up to `-20`). Unusual scam phrasings outside these concepts or short genuine messages containing payment-like phrasing can occasionally trigger **Borderline** or false-positive **High Risk** alerts (observed in `5` out of `129` evaluation messages across the unseen, holdout, and fresh suites).
- **English-Heavy ML Backbone:** Over 98% of the `15,742` rows in the saved `Calibrated LinearSVC` model come from the original English-language dataset, because retraining on the expanded Tanglish set lowered Original Test Set Fake Recall below the `0.8397` acceptance gate. As a result, pure Tamil/Tanglish detection relies heavily on `src/concepts.py`.
- **Decision-Support Tool Only:** JobShield assists students in spotting suspicious patterns and does not replace verifying an offer directly through an employer's official domain, careers portal, or placement cell. Use **Borderline** results (*"verify before you trust"*) as a prompt to double-check official sources.
