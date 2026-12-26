# JobShield Evaluation Report

Rule for evaluation: a scam (`label=1`) counts as caught when Risk Level is **Borderline** or **High Risk**, and a genuine offer (`label=0`) counts as correct when Risk Level is **Low Risk**.

## Summary Metrics

| Dataset | Subset | Rows | Accuracy | Fake Precision | Fake Recall | Fake F1 | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `new_messages.csv` | All rows | 2 | 0.5000 | 0.5000 | 1.0000 | 0.6667 | `[[0, 1], [0, 1]]` |
| `new_messages.csv` | `seen=0` only | 2 | 0.5000 | 0.5000 | 1.0000 | 0.6667 | `[[0, 1], [0, 1]]` |

## Still Wrong (1 messages)

- **`tests/new_messages.csv` :: `N2`** (`label=0, seen=0`): False alarm (FP): Risk=38 (>= 35); ML prob=0.3370, triggered flags=Payment demand or upfront fee/deposit request (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20).

## Full Per-Message Table

| File | ID | Label | Seen | Risk Score | ML Prob | Risk Level | Red Flags | Correct |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `new_messages.csv` | `N1` | 1 | 0 | 62 | 0.5486 | High Risk | Requests sensitive OTP, bank, Aadhaar/PAN, or passport data (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20); Requests personal identity details (ID copy, DOB, home address, or passport) before any interview (+25) | yes |
| `new_messages.csv` | `N2` | 0 | 0 | 38 | 0.3370 | High Risk | Payment demand or upfront fee/deposit request (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20) | no |
