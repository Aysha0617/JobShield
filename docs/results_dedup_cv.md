# JobShield — Deduplication, Number-Preserving Preprocessing & 5-Fold CV Results

## Dataset Summary

| Version | Total Rows | Real (`0`) | Fake (`1`) | Train Split | Test Split |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Before (with duplicates)** — `models/metrics_baseline.json` | 17,880 | 17,014 | 866 | 14,304 | 3,576 |
| **After (deduplicated)** — `models/metrics.json` (`2,438` duplicates removed) | 15,442 | 14,785 | 657 | 12,353 | 3,089 |

---

## Before vs. After Comparison (All 3 Models)

| Model | Evaluation Stage | Accuracy | Fake Precision | Fake Recall | Fake F1 | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Calibrated LinearSVC (Balanced)** *(Best)* | **Before (Test Set, with duplicates)** | 0.9930 | 0.9684 | 0.8844 | 0.9245 | 0.9907 |
| | **After (5-Fold CV Mean, deduplicated)** | 0.9856 | 0.9205 | 0.7263 | 0.8106 | 0.9792 |
| | **After (Test Set, deduplicated)** | 0.9877 | 0.9515 | 0.7481 | 0.8376 | 0.9769 |
| **Logistic Regression (Balanced)** | **Before (Test Set, with duplicates)** | 0.9869 | 0.8387 | 0.9017 | 0.8691 | 0.9906 |
| | **After (5-Fold CV Mean, deduplicated)** | 0.9799 | 0.7403 | 0.8289 | 0.7800 | 0.9786 |
| | **After (Test Set, deduplicated)** | 0.9803 | 0.7333 | 0.8397 | 0.7829 | 0.9785 |
| **Multinomial Naive Bayes** | **Before (Test Set, with duplicates)** | 0.9681 | 0.7398 | 0.5260 | 0.6149 | 0.9596 |
| | **After (5-Fold CV Mean, deduplicated)** | 0.9580 | 0.5197 | 0.2185 | 0.3046 | 0.9060 |
| | **After (Test Set, deduplicated)** | 0.9615 | 0.5857 | 0.3130 | 0.4080 | 0.9200 |

---

## Why Scores Dropped (in Simple Words)

- Earlier, **2,438 duplicate job postings** (including **209 duplicate fake postings**) were split across both the training and test sets, causing duplicate leakage where the model was tested on ads it had already seen.
- Removing exact and near duplicates before splitting ensures the model is only tested on brand-new, unseen job postings, which naturally lowers the score slightly.
- Even though the numbers look slightly lower, the new evaluation (plus 5-fold cross-validation) is much more honest and better reflects real-world performance.
