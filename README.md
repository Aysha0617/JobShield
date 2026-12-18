# JobShield — Fake Job and Internship Offer Detector

**Live App:** https://jobshieldfakejob.streamlit.app/

JobShield is a BCA final-year Machine Learning and Natural Language Processing (NLP) web application developed at **PSGR Krishnammal College for Women** to help students and job seekers verify whether a job or internship offer is genuine or potentially fraudulent before sharing personal documents or paying money.

---

## Features

- **ML + Weighted Risk Engine (`0–100` Risk Score):** Combines calibrated supervised ML probabilities (`Calibrated LinearSVC` with `ColumnTransformer` over TF-IDF + 8 structured signals) with weighted rule-based scam indicators into **Low**, **Medium**, and **High** risk tiers.
- **PDF & TXT Offer Upload (`pypdf`):** Upload offer letters or job postings in `.pdf` or `.txt` format (with friendly error handling for empty, encrypted, or corrupted files) or paste text directly.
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

See [docs/results_dedup_cv.md](docs/results_dedup_cv.md) and [notebooks/eda.ipynb](notebooks/eda.ipynb) for detailed charts, confusion matrices, and ROC curves.

---

## Project Structure

```text
jobshield/
├── .streamlit/
│   └── config.toml                # Dark navy & teal Streamlit theme + server config
├── data/
│   ├── raw/
│   │   ├── indian_scams.csv       # 300 self-created Indian scam & genuine samples
│   │   └── fake_job_postings.csv.xlsx  # (Local only, excluded by .gitignore)
│   └── processed/                 # (Local only, excluded by .gitignore)
├── docs/
│   ├── screenshots/               # App screenshot placeholders
│   └── results_dedup_cv.md        # Before vs. after deduplication & CV report
├── models/
│   ├── jobshield_pipeline.joblib  # Saved ColumnTransformer + Calibrated LinearSVC pipeline
│   ├── metrics.json               # Final model CV, combined, and subset evaluation metrics
│   └── metrics_baseline.json      # Original baseline metrics backup
├── notebooks/
│   └── eda.ipynb                  # Exploratory data analysis & model evaluation notebook
├── src/
│   ├── __init__.py                # Package marker
│   ├── preprocess.py              # Text cleaning, number/currency tokens, NLTK loaders, structured features
│   ├── train.py                   # Deduplication, dataset merge, 5-fold CV threshold tuning, training
│   └── predict.py                 # Inference, weighted red flags, 0-100 Risk Score, top ML terms
├── tests/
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

*(Retraining requires the full `data/raw/` dataset files locally; inference in `app.py` reads only from `models/`.)*

---

## Limitations

- **Self-Created Indian Samples:** `data/raw/indian_scams.csv` contains 300 **self-created** synthetic samples (`150` fake + `150` genuine) designed around common Indian scam patterns (WhatsApp/Telegram recruiting, UPI fees, typing jobs, fake offer letters, Tamil/Tanglish messages). Because synthetic templates are cleaner and more uniform than wild messages, the `1.0000` test score on that 60-row split will not fully generalize to every unseen real-world scam.
- **Heuristic Red-Flag Weights:** The `0–100` Risk Score blends ML probability (`65%`) with manually assigned rule weights (`35%`) for patterns like upfront fees, OTP/bank requests, WhatsApp/Telegram contacts, free email domains, guaranteed jobs, unrealistic payouts, and shortened links. Novel scam phrasing outside these rules relies primarily on the ML classifier.
- **English-Heavy Training Data:** Over 98% of the `15,742` training rows come from the original English-language dataset, with relatively few Tamil/Tanglish or other regional Indian-language samples. Non-English or heavily mixed-script messages may receive lower ML confidence and depend more heavily on the rule-based red flags.
- **Decision-Support Tool Only:** JobShield assists students in spotting suspicious patterns and does not replace verifying an offer directly through an employer's official domain, careers portal, or placement cell.
