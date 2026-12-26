# JobShield Baseline Error Analysis (`tests/holdout_messages.csv` & Original Test Set)

Evaluated **before** expanding Indian training data or adding context-aware rules, using the active model (`Calibrated LinearSVC (Word + Structured)`, `decision_threshold = 0.37`) and current `src/predict.py` rules.

---

## 1. Baseline Metrics Summary

| Evaluation Set | Rows | Mode | Accuracy | Fake Precision | Fake Recall | Fake F1 | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| **Original Test Set** | `3,089` | ML `is_fake` (`t=0.37`) | 0.9874 | 0.8594 | 0.8397 | 0.8494 | `[[2940, 18], [21, 110]]` |
| **Holdout — All Rows** | `46` | ML `is_fake` (`t=0.37`) | 0.8261 | 0.9167 | 0.6111 | 0.7333 | `[[27, 1], [7, 11]]` |
| **Holdout — All Rows** | `46` | Risk Score `>= 35` (Med/High) | 0.8913 | 1.0000 | 0.7222 | 0.8387 | `[[28, 0], [5, 13]]` |
| **Holdout — All Rows** | `46` | Risk Score `>= 65` (High) | 0.6522 | 1.0000 | 0.1111 | 0.2000 | `[[28, 0], [16, 2]]` |
| **Holdout — `seen=0` Only** | `43` | ML `is_fake` (`t=0.37`) | 0.8372 | 0.9167 | 0.6471 | 0.7586 | `[[25, 1], [6, 11]]` |
| **Holdout — `seen=0` Only** | `43` | Risk Score `>= 35` (Med/High) | 0.8837 | 1.0000 | 0.7059 | 0.8276 | `[[26, 0], [5, 12]]` |
| **Holdout — `seen=0` Only** | `43` | Risk Score `>= 65` (High) | 0.6512 | 1.0000 | 0.1176 | 0.2105 | `[[26, 0], [15, 2]]` |

---

## 2. False Positives & False Negatives Grouped by Cause

### A. Remote Job Words (False Positive)
- **`G8`** (`label=0, seen=0`) — **ML=1** (`prob=0.3731`), **Risk=24 (`Low Risk`)**, Flags: `[]`
  - *Why:* Legitimate remote React role mentioning `"Remote"`, `"Work from home"`, and `"laptop provided by the company"`, with empty optional fields, nudged ML probability slightly past `0.37`.

### B. Tanglish & Regional Vocabulary (False Negatives)
- **`TH1`** (`label=1, seen=0`) — **ML=0** (`prob=0.3572`), **Risk=37 (`Medium Risk`)**, Flags: WhatsApp/Telegram (`+20`), No interview/direct joining (`+20`)
  - *Why:* Tanglish phrasing (`"ID create panna Rs 600 PhonePe pannunga"`, `"daily 3000 rs sambalam"`) lowered ML probability just below `0.37`, and fee/daily payout regexes missed Tanglish words.
- **`TH2`** (`label=1, seen=0`) — **ML=0** (`prob=0.2804`), **Risk=37 (`Medium Risk`)**, Flags: OTP/Bank/ID (`+30`), WhatsApp/Telegram (`+20`), Short desc (`+5`)
  - *Why:* Heavy Tanglish (`"sambalam"`, `"kattanum"`, `"WhatsApp-la mattum pesalaam"`) lowered ML score.
- **`TH4`** (`label=1, seen=0`) — **ML=1** (`prob=0.3730`), **Risk=31 (`Low Risk`)**, Flags: Free email (`+15`), Short desc (`+5`)
  - *Why:* ML caught it, but `"Certificate ku Rs 2999 kattunga"` / `"UPI anuppuren"` did not match English fee regexes, leaving `risk_score` at `31`.
- **`TH5`** (`label=1, seen=0`) — **ML=0** (`prob=0.1443`), **Risk=15 (`Low Risk`)**, Flags: Shortened link (`+15`)
  - *Why:* Tanglish YouTube like/subscribe task scam (`"deposit panna"`, `"daily 8000 varai sambalam"`) missed by both English-heavy TF-IDF and regexes.

### C. Missing Keyword / Corporate-Sounding Scam Phrasing (False Negatives)
- **`S4`** (`label=1, seen=0`) — **ML=0** (`prob=0.1104`), **Risk=32 (`Low Risk`)**, Flags: OTP/Bank/ID (`+30`), WhatsApp/Telegram (`+20`), Chat-only interview (`+20`) (`red_flag_score=70`)
  - *Why:* Corporate words (`"reputed MNC"`, `"Customer Support Executive"`, `"background verification"`) drove `fake_prob` down to `0.1104`, pulling combined `risk_score` down to `32` despite `70` points of red flags.
- **`S6`** (`label=1, seen=0`) — **ML=0** (`prob=0.3692`), **Risk=29 (`Low Risk`)**, Flags: Free personal email (`+15`)
  - *Why:* `"Pay Rs 2,999 for training certificate and ID card"` missed fee regex (`training fee`/`kit fee`), and `prob=0.3692` missed threshold `0.37` by `0.0008`.
- **`S8`** (`label=1, seen=1`) — **ML=0** (`prob=0.2877`), **Risk=47 (`Medium Risk`)**, Flags: WhatsApp/Telegram (`+20`), Identity request (`+25`), Chat-only interview (`+20`), Unsolicited outreach (`+15`) (`red_flag_score=80`)
  - *Why:* Polite LinkedIn recruiter phrasing lowered ML score below `0.37`, though red flags pushed Risk Score to `47 (Medium Risk)`.
- **`H4`** (`label=1, seen=0`) — **ML=1** (`prob=0.4129`), **Risk=32 (`Low Risk`)**, Flags: Shortened link (`+15`)
  - *Why:* ML flagged it (`0.4129`), but `"deposit Rs 2,000"` and `"earn Rs 10,000 daily"` missed exact phrases in fee/daily-payout regexes, leaving Risk Score at `32`.
- **`H5`** (`label=1, seen=0`) — **ML=0** (`prob=0.3000`), **Risk=44 (`Medium Risk`)**, Flags: OTP/Bank/ID (`+30`), WhatsApp/Telegram (`+20`), No interview/direct joining (`+20`) (`red_flag_score=70`)
  - *Why:* `"Pay Rs 1,000 for uniform and ID card"` missed fee regex, and `"Customer Care job at an international bank"` pulled ML `fake_prob` to `0.3000` (Risk Score caught it at `44`).

### D. Rule False Alarms on Genuine Messages (`Context Not Understood`)
*(All stayed `Low Risk` overall, but fired false-alarm red-flag chips.)*
- **`TG1`** (`label=0, seen=0`) & **`GT1`** (`label=0, seen=1`) — Fired `WhatsApp/Telegram (+20)` (plus `Free email +15`) even though interview is at the office and WhatsApp is only for sharing details/location.
- **`TG3`** (`label=0, seen=0`) & **`GT3`** (`label=0, seen=1`) — Fired `Identity details (+25)` (`"date of birth"`, `"address"`) even though the message explicitly says to bring them *on the joining date* and *"do not send them now"*.
- **`TG4`** (`label=0, seen=0`) & **`GT4`** (`label=0, seen=0`) — Fired `WhatsApp/Telegram (+20)` when WhatsApp is only used to send the office location pin.
- **`TG5`** (`label=0, seen=0`) & **`GT5`** (`label=0, seen=0`) — Fired `Upfront fee/deposit (+30)` (`"refundable deposit"`) even though the deposit is payable to the *college hostel office*, not the company (`"do not need to pay anything to the company"`).

### E. Short Text Warnings on Genuine Short Messages
- **`G4`** (`label=0, seen=0`, `risk=3`), **`L3`** (`label=0, seen=0`, `risk=5`), **`TL4`** (`label=0, seen=0`, `risk=14`) — Fired `No company profile (+5)` because descriptions were under 200 characters (correctly kept `Low Risk`).

---

## 3. After Context-Aware Rules & Step 4 Gate Check

### Step 4 Retrain Gate Decision (`600`-row Indian dataset + `char_wb` n-grams)
When retrained on `16,042` rows (`15,442` original + `600` Indian) with `Calibrated LinearSVC (Word + Char_wb + Structured)` (`t = 0.51` via CV with original-source `Precision >= 85%` constraint):
- Holdout `Risk >= 35` reached **`1.0000` F1** (`28/28` real, `18/18` fake), and Holdout `ML` (`seen=0`) reached `0.9375` F1 (`Acc = 0.9535, P = 1.0000, R = 0.8824`).
- **However, on the Original Test Set (`3,089` rows):** Fake Precision was `0.8571` (`>= 85%`), while **Fake Recall dropped from `0.8397` (`110/131`) to `0.8244` (`108/131`)** (`0.8321` at `C=2.0`).
- Per the Step 4 acceptance rule (*keep the new model only if Fake Recall improves on the original test set while keeping Precision >= 85%*), we **kept the previous `Calibrated LinearSVC (Word + Structured)` (`t = 0.37`) model** together with the new **Step 3 context-aware red-flag rules**.

### Before vs. After Metrics Summary

| Evaluation Set | Stage | Mode | Accuracy | Fake Precision | Fake Recall | Fake F1 | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **Original Test Set (`3,089`)** | Before & After (Kept Model) | ML `is_fake` (`t=0.37`) | 0.9874 | 0.8594 | 0.8397 | 0.8494 | `[[2940, 18], [21, 110]]` |
| **Holdout — `seen=0` (`43`)** | Before | ML `is_fake` (`t=0.37`) | 0.8372 | 0.9167 | 0.6471 | 0.7586 | `[[25, 1], [6, 11]]` |
| **Holdout — `seen=0` (`43`)** | After | ML `is_fake` (`t=0.37`) | 0.8372 | 0.9167 | 0.6471 | 0.7586 | `[[25, 1], [6, 11]]` |
| **Holdout — `seen=0` (`43`)** | Before | `Risk >= 35` (Med/High) | 0.8837 | 1.0000 | 0.7059 | 0.8276 | `[[26, 0], [5, 12]]` |
| **Holdout — `seen=0` (`43`)** | **After (Context-Aware Rules)** | **`Risk >= 35` (Med/High)** | **0.9535** | **1.0000** | **0.8824** | **0.9375** | **`[[26, 0], [2, 15]]`** |
| **Holdout — All Rows (`46`)** | Before | `Risk >= 35` (Med/High) | 0.8913 | 1.0000 | 0.7222 | 0.8387 | `[[28, 0], [5, 13]]` |
| **Holdout — All Rows (`46`)** | **After (Context-Aware Rules)** | **`Risk >= 35` (Med/High)** | **0.9565** | **1.0000** | **0.8889** | **0.9412** | **`[[28, 0], [2, 16]]`** |

---

## 4. Risk Score Distribution & Band Check

| Split | Class | Min | Median | Mean | P90 | Max | Low (`0–34`) | Medium (`35–64`) | High (`65–100`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original Test (`3,089`)** | Real (`2,958`) | 0 | 2 | 2.2 | 4 | 59 | `2,949` (`99.7%`) | `9` (`0.3%`) | `0` (`0.0%`) |
| **Original Test (`3,089`)** | Fake (`131`) | 3 | 62 | 51.6 | 68 | 76 | `25` (`19.1%`) | `55` (`42.0%`) | `51` (`38.9%`) |
| **Holdout All (`46`)** | Real (`28`) | 1 | 8 | 8.4 | 14 | 24 | `28` (`100.0%`) | `0` (`0.0%`) | `0` (`0.0%`) |
| **Holdout All (`46`)** | Fake (`18`) | 25 | 48 | 50.3 | 66 | 87 | `2` (`11.1%`) | `14` (`77.8%`) | `2` (`11.1%`) |
| **Holdout `seen=0` (`43`)** | Real (`26`) | 1 | 8 | 8.5 | 14 | 24 | `26` (`100.0%`) | `0` (`0.0%`) | `0` (`0.0%`) |
| **Holdout `seen=0` (`43`)** | Fake (`17`) | 25 | 49 | 50.5 | 69 | 87 | `2` (`11.8%`) | `13` (`76.5%`) | `2` (`11.8%`) |

**Band assessment:** Existing bands (**Low `<35`**, **Medium `35–64`**, **High `>=65`**) separate real and fake offers cleanly—`100%` of holdout real jobs and `99.7%` of original test real jobs stay in Low Risk, and `0.0%` of real jobs enter High Risk (`max = 59` on original test real jobs). No band threshold change is recommended.

---

## 5. Messages Still Wrong After Step 3 & Step 4

- **Rule false alarms fixed:** `TG2..TG5` and `GT2..GT5` now trigger `0` red flags; `TG1`/`GT1` only trigger `Free personal email (+15)` (`risk=10/11 Low Risk`).
- **Still wrong by Risk Score (`>= 35`):**
  - **`S4`** (`label=1, seen=0`, `ML=0 prob=0.1104`, **`risk=32 Low Risk`**) — Triggers `OTP/bank (+30)`, `WhatsApp/Telegram (+20)`, `Chat-only interview (+20)` (`red_flag_score=70`), but `"reputed MNC"` corporate phrasing lowers ML probability to `0.1104`.
  - **`TH5`** (`label=1, seen=0`, `ML=0 prob=0.1443`, **`risk=25 Low Risk`**) — Triggers `Fee/deposit (+30)` and `Shortened link (+15)` (`red_flag_score=45`), but Tanglish YouTube task phrasing lowers ML probability to `0.1443`.
- **Still wrong by ML `is_fake` (`t=0.37`) alone (though caught by `Risk >= 35` unless noted):**
  - **`G8`** (`label=0, seen=0`, `ML=1 prob=0.3731`, `risk=24 Low Risk`) — Genuine remote React posting slightly above `0.37`.
  - **`S6`** (`label=1, seen=0`, `ML=0 prob=0.3692`, `risk=40 Medium Risk`), **`S8`** (`label=1, seen=1`, `ML=0 prob=0.2877`, `risk=47 Medium Risk`), **`H5`** (`label=1, seen=0`, `ML=0 prob=0.3000`, `risk=54 Medium Risk`), **`TH1`** (`label=1, seen=0`, `ML=0 prob=0.3572`, `risk=37 Medium Risk`), **`TH2`** (`label=1, seen=0`, `ML=0 prob=0.2804`, `risk=53 Medium Risk`).
