# JobShield — Fake Job and Internship Offer Detector

JobShield is a BCA final year machine learning project that helps students and job seekers detect potentially fake or fraudulent job and internship offers using Natural Language Processing (NLP) and supervised Machine Learning.

**Live App:** https://jobshieldfakejob.streamlit.app/

## Tech Stack

- **Python** — Core programming language
- **Pandas & NumPy** — Data loading, cleaning, and manipulation
- **NLTK** — Text preprocessing (tokenization, stopword removal, lemmatization)
- **Scikit-learn** — Feature extraction (TF-IDF) and classification models
- **Streamlit** — Interactive web interface for checking job/internship offers
- **Joblib** — Saving and loading trained models and vectorizers

## Project Structure

```text
jobshield/
├── data/
│   ├── raw/              # Original, untouched datasets (e.g., CSV files)
│   └── processed/        # Cleaned and prepared datasets ready for training
├── models/               # Saved trained ML models and vectorizers
├── notebooks/            # Jupyter notebooks for data exploration and experiments
├── src/
│   ├── __init__.py       # Marks src as a Python package
│   ├── preprocess.py     # Text cleaning and NLTK preprocessing logic
│   ├── train.py          # Model training, evaluation, and saving script
│   └── predict.py        # Loads saved model to classify new offer text
├── tests/
│   └── test_jobshield.py # Automated unit and integration tests
├── .streamlit/
│   └── config.toml       # Streamlit server and browser configuration
├── app.py                # Main Streamlit web application
├── requirements.txt      # Pinned Python libraries for deployment
├── .gitignore            # Excludes .venv and large datasets from Git
└── README.md             # Project documentation and setup guide
```

## Getting Started

### 1. Create and activate a virtual environment (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Train the ML model

```powershell
python -m src.train
```

### 4. Run the Streamlit app

```powershell
python -m streamlit run app.py
```

*(Note: Using `python -m streamlit` avoids Windows Smart App Control blocks on unsigned `.exe` wrappers in `.venv\Scripts\`.)*

### 5. Run tests

```powershell
python -m unittest discover -s tests -v
```

## Datasets

- **Original Dataset (`data/raw/fake_job_postings.csv.xlsx`):** 17,880 public job postings (`15,442` unique rows after deduplicating `title` + `description`).
- **Indian Job & Internship Samples (`data/raw/indian_scams.csv`):** 300 **self-created** synthetic samples (`150` fake + `150` genuine) added to cover Indian student and job-seeker contexts such as WhatsApp/Telegram recruiting, UPI registration fees, work-from-home typing scams, fake offer letters, security deposits, and Tamil/Tanglish scam messages, merged via a `source` column during training.

## Model Performance

Trained on 17,880 job postings (17,014 real / 866 fake; 80/20 stratified split):

- **Best Model:** `Calibrated LinearSVC (Balanced)`
- **Accuracy:** `99.30%`
- **Precision (Fake):** `96.84%`
- **Recall (Fake):** `88.44%`
- **F1-Score (Fake):** `92.45%`
- **ROC-AUC:** `0.9907`

## Deploying on Streamlit Community Cloud

1. Push this project to a GitHub repository (`app.py`, `src/`, `models/jobshield_pipeline.joblib`, `models/metrics.json`, `.streamlit/`, `requirements.txt`, and `.gitignore`; `.gitignore` automatically skips `.venv/` and large datasets).
2. Open Streamlit Community Cloud and create a new app connected to your GitHub repository.
3. Set **Main file path** to `app.py` and **Python version** to `3.12`.
4. Deploy — NLTK resources download automatically on first startup.

## Project Roadmap

- [x] Set up project folder structure, `requirements.txt`, and `README.md`
- [x] Add dataset to `data/raw/` and inspect its structure
- [x] Implement text preprocessing in `src/preprocess.py`
- [x] Train and evaluate the ML classifier in `src/train.py`
- [x] Build prediction logic in `src/predict.py`
- [x] Build the Streamlit UI in `app.py`
