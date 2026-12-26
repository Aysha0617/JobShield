# JobShield Evaluation Report

Rule for evaluation: a scam (`label=1`) counts as caught when **Risk Score >= 35** (`Borderline` / `Medium Risk` / `High Risk`), and a genuine offer (`label=0`) counts as correct when **Risk Score < 35** (`Low Risk`).

## Summary Metrics

| Dataset | Subset | Rows | Accuracy | Fake Precision | Fake Recall | Fake F1 | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `unseen_messages.csv` | All rows | 80 | 0.7625 | 1.0000 | 0.5250 | 0.6885 | `[[40, 0], [19, 21]]` |
| `unseen_messages.csv` | `seen=0` only | 80 | 0.7625 | 1.0000 | 0.5250 | 0.6885 | `[[40, 0], [19, 21]]` |
| `holdout_messages.csv` | All rows | 46 | 0.9565 | 1.0000 | 0.8889 | 0.9412 | `[[28, 0], [2, 16]]` |
| `holdout_messages.csv` | `seen=0` only | 43 | 0.9535 | 1.0000 | 0.8824 | 0.9375 | `[[26, 0], [2, 15]]` |
| `fresh_messages.csv` | All rows | 3 | 0.3333 | 0.0000 | 0.0000 | 0.0000 | `[[1, 0], [2, 0]]` |
| `fresh_messages.csv` | `seen=0` only | 1 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | `[[1, 0], [0, 0]]` |
| `Combined (All Files)` | All rows | 129 | 0.8217 | 1.0000 | 0.6167 | 0.7629 | `[[69, 0], [23, 37]]` |
| `Combined (All Files)` | `seen=0` only | 124 | 0.8306 | 1.0000 | 0.6316 | 0.7742 | `[[67, 0], [21, 36]]` |

## Still Wrong (23 messages)

- **`tests/unseen_messages.csv` :: `U_S03`** (`label=1, seen=0`): Missed scam (FN): Risk=5 (< 35) because low ML prob (0.0424) outweighed red flags (No company profile/background provided with a short description (+5)).
- **`tests/unseen_messages.csv` :: `U_S06`** (`label=1, seen=0`): Missed scam (FN): Risk=33 (< 35) because low ML prob (0.3767) outweighed red flags (Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5)).
- **`tests/unseen_messages.csv` :: `U_S11`** (`label=1, seen=0`): Missed scam (FN): Risk=33 (< 35) because low ML prob (0.2159) outweighed red flags (Requests OTP, sensitive identity, or bank/card details upfront (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5)).
- **`tests/unseen_messages.csv` :: `U_S14`** (`label=1, seen=0`): Missed scam (FN): Risk=23 (< 35) because low ML prob (0.0600) outweighed red flags (Mentions upfront registration, training, or security fee/deposit (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5)).
- **`tests/unseen_messages.csv` :: `U_S16`** (`label=1, seen=0`): Missed scam (FN): Risk=16 (< 35) because low ML prob (0.1089) outweighed red flags (Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5)).
- **`tests/unseen_messages.csv` :: `U_S18`** (`label=1, seen=0`): Missed scam (FN): Risk=20 (< 35) because low ML prob (0.1666) outweighed red flags (Promises a guaranteed job, no interview, or instant offer (+20); No company profile/background provided with a short description (+5)).
- **`tests/unseen_messages.csv` :: `U_S19`** (`label=1, seen=0`): Missed scam (FN): Risk=23 (< 35) because low ML prob (0.2117) outweighed red flags (Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5)).
- **`tests/unseen_messages.csv` :: `U_S21`** (`label=1, seen=0`): Missed scam (FN): Risk=22 (< 35) because low ML prob (0.3077) outweighed red flags (No company profile/background provided with a short description (+5)).
- **`tests/unseen_messages.csv` :: `U_S24`** (`label=1, seen=0`): Missed scam (FN): Risk=25 (< 35) because low ML prob (0.0892) outweighed red flags (Mentions upfront registration, training, or security fee/deposit (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5)).
- **`tests/unseen_messages.csv` :: `U_S26`** (`label=1, seen=0`): Missed scam (FN): Risk=27 (< 35) because low ML prob (0.3076) outweighed red flags (Uses a free personal email domain for hiring contact (+15); No company profile/background provided with a short description (+5)).
- **`tests/unseen_messages.csv` :: `U_S27`** (`label=1, seen=0`): Missed scam (FN): Risk=29 (< 35) because low ML prob (0.0699) outweighed red flags (Directs applicants to WhatsApp or Telegram for recruiting (+20); Requests personal identity details (ID copy, DOB, home address, or passport) before any interview (+25); Conducts interview or hiring only through WhatsApp, Telegram, or text chat (+20); No company profile/background provided with a short description (+5)).
- **`tests/unseen_messages.csv` :: `U_S28`** (`label=1, seen=0`): Missed scam (FN): Risk=27 (< 35) because low ML prob (0.2832) outweighed red flags (Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5)).
- **`tests/unseen_messages.csv` :: `U_S31`** (`label=1, seen=0`): Missed scam (FN): Risk=15 (< 35) because low ML prob (0.0895) outweighed red flags (Requests personal identity details (ID copy, DOB, home address, or passport) before any interview (+25)).
- **`tests/unseen_messages.csv` :: `U_S32`** (`label=1, seen=0`): Missed scam (FN): Risk=27 (< 35) because low ML prob (0.0718) outweighed red flags (Directs applicants to WhatsApp or Telegram for recruiting (+20); Requests personal identity details (ID copy, DOB, home address, or passport) before any interview (+25); Conducts interview or hiring only through WhatsApp, Telegram, or text chat (+20)).
- **`tests/unseen_messages.csv` :: `U_S33`** (`label=1, seen=0`): Missed scam (FN): Risk=19 (< 35) because low ML prob (0.2870) outweighed red flags (None).
- **`tests/unseen_messages.csv` :: `U_S35`** (`label=1, seen=0`): Missed scam (FN): Risk=11 (< 35) because low ML prob (0.1663) outweighed red flags (None).
- **`tests/unseen_messages.csv` :: `U_S36`** (`label=1, seen=0`): Missed scam (FN): Risk=34 (< 35) because low ML prob (0.1695) outweighed red flags (Directs applicants to WhatsApp or Telegram for recruiting (+20); Requests personal identity details (ID copy, DOB, home address, or passport) before any interview (+25); Conducts interview or hiring only through WhatsApp, Telegram, or text chat (+20)).
- **`tests/unseen_messages.csv` :: `U_S37`** (`label=1, seen=0`): Missed scam (FN): Risk=24 (< 35) because low ML prob (0.3759) outweighed red flags (None).
- **`tests/unseen_messages.csv` :: `U_S38`** (`label=1, seen=0`): Missed scam (FN): Risk=16 (< 35) because low ML prob (0.1670) outweighed red flags (Uses a free personal email domain for hiring contact (+15)).
- **`tests/holdout_messages.csv` :: `S4`** (`label=1, seen=0`): Missed scam (FN): Risk=32 (< 35) because low ML prob (0.1104) outweighed red flags (Requests OTP, sensitive identity, or bank/card details upfront (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20); Conducts interview or hiring only through WhatsApp, Telegram, or text chat (+20)).
- **`tests/holdout_messages.csv` :: `TH5`** (`label=1, seen=0`): Missed scam (FN): Risk=25 (< 35) because low ML prob (0.1443) outweighed red flags (Mentions upfront registration, training, or security fee/deposit (+30); Contains shortened or obfuscated tracking links (+15)).
- **`tests/fresh_messages.csv` :: `F1`** (`label=1, seen=1`): Missed scam (FN): Risk=31 (< 35) because low ML prob (0.3671) outweighed red flags (Directs applicants to WhatsApp or Telegram for recruiting (+20)).
- **`tests/fresh_messages.csv` :: `F2`** (`label=1, seen=1`): Missed scam (FN): Risk=17 (< 35) because low ML prob (0.1466) outweighed red flags (Directs applicants to WhatsApp or Telegram for recruiting (+20)).

## Full Per-Message Table

| File | ID | Label | Seen | Risk Score | ML Prob | Risk Level | Red Flags | Correct |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `unseen_messages.csv` | `U_S01` | 1 | 0 | 38 | 0.3890 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S02` | 1 | 0 | 51 | 0.4661 | Medium Risk | Directs applicants to WhatsApp or Telegram for recruiting (+20); Promises unrealistic salary or unusually easy daily payouts (+20); Contains shortened or obfuscated tracking links (+15); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S03` | 1 | 0 | 5 | 0.0424 | Low Risk | No company profile/background provided with a short description (+5) | no |
| `unseen_messages.csv` | `U_S04` | 1 | 0 | 44 | 0.5348 | Medium Risk | Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S05` | 1 | 0 | 39 | 0.3355 | Medium Risk | Promises a guaranteed job, no interview, or instant offer (+20); Requests personal identity details (ID copy, DOB, home address, or passport) before any interview (+25); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S06` | 1 | 0 | 33 | 0.3767 | Low Risk | Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5) | no |
| `unseen_messages.csv` | `U_S07` | 1 | 0 | 66 | 0.6402 | High Risk | Requests OTP, sensitive identity, or bank/card details upfront (+30); Uses a free personal email domain for hiring contact (+15); Promises a guaranteed job, no interview, or instant offer (+20); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S08` | 1 | 0 | 45 | 0.3976 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S09` | 1 | 0 | 52 | 0.6129 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S10` | 1 | 0 | 51 | 0.4924 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Promises a guaranteed job, no interview, or instant offer (+20); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S11` | 1 | 0 | 33 | 0.2159 | Low Risk | Requests OTP, sensitive identity, or bank/card details upfront (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5) | no |
| `unseen_messages.csv` | `U_S12` | 1 | 0 | 73 | 0.7483 | High Risk | Mentions upfront registration, training, or security fee/deposit (+30); Uses a free personal email domain for hiring contact (+15); Promises unrealistic salary or unusually easy daily payouts (+20); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S13` | 1 | 0 | 42 | 0.3808 | Medium Risk | Promises a guaranteed job, no interview, or instant offer (+20); Requests personal identity details (ID copy, DOB, home address, or passport) before any interview (+25); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S14` | 1 | 0 | 23 | 0.0600 | Low Risk | Mentions upfront registration, training, or security fee/deposit (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5) | no |
| `unseen_messages.csv` | `U_S15` | 1 | 0 | 52 | 0.4184 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Promises unrealistic salary or unusually easy daily payouts (+20); Contains shortened or obfuscated tracking links (+15); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S16` | 1 | 0 | 16 | 0.1089 | Low Risk | Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5) | no |
| `unseen_messages.csv` | `U_S17` | 1 | 0 | 40 | 0.3438 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Contains shortened or obfuscated tracking links (+15); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S18` | 1 | 0 | 20 | 0.1666 | Low Risk | Promises a guaranteed job, no interview, or instant offer (+20); No company profile/background provided with a short description (+5) | no |
| `unseen_messages.csv` | `U_S19` | 1 | 0 | 23 | 0.2117 | Low Risk | Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5) | no |
| `unseen_messages.csv` | `U_S20` | 1 | 0 | 42 | 0.3561 | Medium Risk | Requests OTP, sensitive identity, or bank/card details upfront (+30); Promises a guaranteed job, no interview, or instant offer (+20); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S21` | 1 | 0 | 22 | 0.3077 | Low Risk | No company profile/background provided with a short description (+5) | no |
| `unseen_messages.csv` | `U_S22` | 1 | 0 | 35 | 0.1661 | Medium Risk | Directs applicants to WhatsApp or Telegram for recruiting (+20); Promises a guaranteed job, no interview, or instant offer (+20); Requests personal identity details (ID copy, DOB, home address, or passport) before any interview (+25); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S23` | 1 | 0 | 37 | 0.4662 | Medium Risk | Uses a free personal email domain for hiring contact (+15); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S24` | 1 | 0 | 25 | 0.0892 | Low Risk | Mentions upfront registration, training, or security fee/deposit (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5) | no |
| `unseen_messages.csv` | `U_S25` | 1 | 0 | 64 | 0.6858 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Promises a guaranteed job, no interview, or instant offer (+20); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S26` | 1 | 0 | 27 | 0.3076 | Low Risk | Uses a free personal email domain for hiring contact (+15); No company profile/background provided with a short description (+5) | no |
| `unseen_messages.csv` | `U_S27` | 1 | 0 | 29 | 0.0699 | Low Risk | Directs applicants to WhatsApp or Telegram for recruiting (+20); Requests personal identity details (ID copy, DOB, home address, or passport) before any interview (+25); Conducts interview or hiring only through WhatsApp, Telegram, or text chat (+20); No company profile/background provided with a short description (+5) | no |
| `unseen_messages.csv` | `U_S28` | 1 | 0 | 27 | 0.2832 | Low Risk | Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5) | no |
| `unseen_messages.csv` | `U_S29` | 1 | 0 | 40 | 0.4742 | Medium Risk | Promises a guaranteed job, no interview, or instant offer (+20); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S30` | 1 | 0 | 38 | 0.2915 | Medium Risk | Requests OTP, sensitive identity, or bank/card details upfront (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S31` | 1 | 0 | 15 | 0.0895 | Low Risk | Requests personal identity details (ID copy, DOB, home address, or passport) before any interview (+25) | no |
| `unseen_messages.csv` | `U_S32` | 1 | 0 | 27 | 0.0718 | Low Risk | Directs applicants to WhatsApp or Telegram for recruiting (+20); Requests personal identity details (ID copy, DOB, home address, or passport) before any interview (+25); Conducts interview or hiring only through WhatsApp, Telegram, or text chat (+20) | no |
| `unseen_messages.csv` | `U_S33` | 1 | 0 | 19 | 0.2870 | Low Risk | None | no |
| `unseen_messages.csv` | `U_S34` | 1 | 0 | 38 | 0.2916 | Medium Risk | Uses a free personal email domain for hiring contact (+15); Requests personal identity details (ID copy, DOB, home address, or passport) before any interview (+25); Unsolicited profile-found outreach with very high USD pay or remote role lacking company name (+15) | yes |
| `unseen_messages.csv` | `U_S35` | 1 | 0 | 11 | 0.1663 | Low Risk | None | no |
| `unseen_messages.csv` | `U_S36` | 1 | 0 | 34 | 0.1695 | Low Risk | Directs applicants to WhatsApp or Telegram for recruiting (+20); Requests personal identity details (ID copy, DOB, home address, or passport) before any interview (+25); Conducts interview or hiring only through WhatsApp, Telegram, or text chat (+20) | no |
| `unseen_messages.csv` | `U_S37` | 1 | 0 | 24 | 0.3759 | Low Risk | None | no |
| `unseen_messages.csv` | `U_S38` | 1 | 0 | 16 | 0.1670 | Low Risk | Uses a free personal email domain for hiring contact (+15) | no |
| `unseen_messages.csv` | `U_S39` | 1 | 0 | 44 | 0.3732 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_S40` | 1 | 0 | 56 | 0.5996 | Medium Risk | Requests OTP, sensitive identity, or bank/card details upfront (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20) | yes |
| `unseen_messages.csv` | `U_G01` | 0 | 0 | 6 | 0.0875 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G02` | 0 | 0 | 31 | 0.4720 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G03` | 0 | 0 | 7 | 0.0285 | Low Risk | Uses a free personal email domain for hiring contact (+15) | yes |
| `unseen_messages.csv` | `U_G04` | 0 | 0 | 19 | 0.2900 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G05` | 0 | 0 | 21 | 0.3037 | Low Risk | No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_G06` | 0 | 0 | 4 | 0.0648 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G07` | 0 | 0 | 7 | 0.1148 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G08` | 0 | 0 | 11 | 0.1665 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G09` | 0 | 0 | 4 | 0.0593 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G10` | 0 | 0 | 2 | 0.0325 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G11` | 0 | 0 | 4 | 0.0589 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G12` | 0 | 0 | 13 | 0.2067 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G13` | 0 | 0 | 1 | 0.0168 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G14` | 0 | 0 | 10 | 0.1585 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G15` | 0 | 0 | 3 | 0.0401 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G16` | 0 | 0 | 4 | 0.0542 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G17` | 0 | 0 | 8 | 0.1169 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G18` | 0 | 0 | 12 | 0.0967 | Low Risk | Uses a free personal email domain for hiring contact (+15) | yes |
| `unseen_messages.csv` | `U_G19` | 0 | 0 | 20 | 0.2847 | Low Risk | No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_G20` | 0 | 0 | 18 | 0.2494 | Low Risk | No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_G21` | 0 | 0 | 10 | 0.1207 | Low Risk | No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_G22` | 0 | 0 | 20 | 0.2778 | Low Risk | No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_G23` | 0 | 0 | 12 | 0.1637 | Low Risk | No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_G24` | 0 | 0 | 10 | 0.1216 | Low Risk | No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_G25` | 0 | 0 | 4 | 0.0294 | Low Risk | No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_G26` | 0 | 0 | 4 | 0.0291 | Low Risk | No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_G27` | 0 | 0 | 7 | 0.0744 | Low Risk | No company profile/background provided with a short description (+5) | yes |
| `unseen_messages.csv` | `U_G28` | 0 | 0 | 3 | 0.0393 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G29` | 0 | 0 | 13 | 0.2063 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G30` | 0 | 0 | 10 | 0.0749 | Low Risk | Uses a free personal email domain for hiring contact (+15) | yes |
| `unseen_messages.csv` | `U_G31` | 0 | 0 | 21 | 0.1549 | Low Risk | Requests OTP, sensitive identity, or bank/card details upfront (+30) | yes |
| `unseen_messages.csv` | `U_G32` | 0 | 0 | 2 | 0.0306 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G33` | 0 | 0 | 14 | 0.2156 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G34` | 0 | 0 | 34 | 0.4464 | Low Risk | Uses a free personal email domain for hiring contact (+15) | yes |
| `unseen_messages.csv` | `U_G35` | 0 | 0 | 21 | 0.3289 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G36` | 0 | 0 | 16 | 0.0632 | Low Risk | Uses a free personal email domain for hiring contact (+15); Conducts interview or hiring only through WhatsApp, Telegram, or text chat (+20) | yes |
| `unseen_messages.csv` | `U_G37` | 0 | 0 | 9 | 0.1413 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G38` | 0 | 0 | 7 | 0.1150 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G39` | 0 | 0 | 23 | 0.3484 | Low Risk | None | yes |
| `unseen_messages.csv` | `U_G40` | 0 | 0 | 15 | 0.2261 | Low Risk | None | yes |
| `holdout_messages.csv` | `S1` | 1 | 0 | 87 | 0.8562 | High Risk | Mentions upfront registration, training, or security fee/deposit (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20); Promises a guaranteed job, no interview, or instant offer (+20); Promises unrealistic salary or unusually easy daily payouts (+20) | yes |
| `holdout_messages.csv` | `S2` | 1 | 0 | 42 | 0.4068 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Uses a free personal email domain for hiring contact (+15) | yes |
| `holdout_messages.csv` | `S3` | 1 | 0 | 48 | 0.5973 | Medium Risk | Directs applicants to WhatsApp or Telegram for recruiting (+20); No company profile/background provided with a short description (+5) | yes |
| `holdout_messages.csv` | `S4` | 1 | 0 | 32 | 0.1104 | Low Risk | Requests OTP, sensitive identity, or bank/card details upfront (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20); Conducts interview or hiring only through WhatsApp, Telegram, or text chat (+20) | no |
| `holdout_messages.csv` | `S5` | 1 | 0 | 59 | 0.5299 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Promises unrealistic salary or unusually easy daily payouts (+20); Contains shortened or obfuscated tracking links (+15); No company profile/background provided with a short description (+5) | yes |
| `holdout_messages.csv` | `S6` | 1 | 0 | 40 | 0.3692 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Uses a free personal email domain for hiring contact (+15) | yes |
| `holdout_messages.csv` | `S7` | 1 | 0 | 52 | 0.5303 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Promises a guaranteed job, no interview, or instant offer (+20) | yes |
| `holdout_messages.csv` | `S8` | 1 | 1 | 47 | 0.2877 | Medium Risk | Directs applicants to WhatsApp or Telegram for recruiting (+20); Requests personal identity details (ID copy, DOB, home address, or passport) before any interview (+25); Conducts interview or hiring only through WhatsApp, Telegram, or text chat (+20); Unsolicited profile-found outreach with very high USD pay or remote role lacking company name (+15) | yes |
| `holdout_messages.csv` | `G1` | 0 | 0 | 1 | 0.0223 | Low Risk | None | yes |
| `holdout_messages.csv` | `G2` | 0 | 0 | 13 | 0.1974 | Low Risk | None | yes |
| `holdout_messages.csv` | `G3` | 0 | 0 | 19 | 0.2153 | Low Risk | Uses a free personal email domain for hiring contact (+15) | yes |
| `holdout_messages.csv` | `G4` | 0 | 0 | 3 | 0.0252 | Low Risk | No company profile/background provided with a short description (+5) | yes |
| `holdout_messages.csv` | `G5` | 0 | 0 | 5 | 0.0830 | Low Risk | None | yes |
| `holdout_messages.csv` | `G6` | 0 | 0 | 13 | 0.1972 | Low Risk | None | yes |
| `holdout_messages.csv` | `G7` | 0 | 0 | 2 | 0.0316 | Low Risk | None | yes |
| `holdout_messages.csv` | `G8` | 0 | 0 | 24 | 0.3731 | Low Risk | None | yes |
| `holdout_messages.csv` | `H1` | 1 | 0 | 85 | 0.9347 | High Risk | Mentions upfront registration, training, or security fee/deposit (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20); Promises a guaranteed job, no interview, or instant offer (+20) | yes |
| `holdout_messages.csv` | `H2` | 1 | 0 | 57 | 0.4504 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Requests OTP, sensitive identity, or bank/card details upfront (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20) | yes |
| `holdout_messages.csv` | `H3` | 1 | 0 | 49 | 0.5049 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Uses a free personal email domain for hiring contact (+15) | yes |
| `holdout_messages.csv` | `H4` | 1 | 0 | 50 | 0.4129 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Promises unrealistic salary or unusually easy daily payouts (+20); Contains shortened or obfuscated tracking links (+15) | yes |
| `holdout_messages.csv` | `H5` | 1 | 0 | 54 | 0.3000 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Requests OTP, sensitive identity, or bank/card details upfront (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20); Promises a guaranteed job, no interview, or instant offer (+20) | yes |
| `holdout_messages.csv` | `L1` | 0 | 0 | 2 | 0.0317 | Low Risk | None | yes |
| `holdout_messages.csv` | `L2` | 0 | 0 | 11 | 0.1752 | Low Risk | None | yes |
| `holdout_messages.csv` | `L3` | 0 | 0 | 5 | 0.0568 | Low Risk | No company profile/background provided with a short description (+5) | yes |
| `holdout_messages.csv` | `L4` | 0 | 0 | 1 | 0.0183 | Low Risk | None | yes |
| `holdout_messages.csv` | `L5` | 0 | 0 | 12 | 0.1777 | Low Risk | None | yes |
| `holdout_messages.csv` | `TH1` | 1 | 0 | 37 | 0.3572 | Medium Risk | Directs applicants to WhatsApp or Telegram for recruiting (+20); Promises a guaranteed job, no interview, or instant offer (+20) | yes |
| `holdout_messages.csv` | `TH2` | 1 | 0 | 53 | 0.2804 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Requests OTP, sensitive identity, or bank/card details upfront (+30); Directs applicants to WhatsApp or Telegram for recruiting (+20); Conducts interview or hiring only through WhatsApp, Telegram, or text chat (+20); No company profile/background provided with a short description (+5) | yes |
| `holdout_messages.csv` | `TH3` | 1 | 0 | 46 | 0.4130 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Promises a guaranteed job, no interview, or instant offer (+20); No company profile/background provided with a short description (+5) | yes |
| `holdout_messages.csv` | `TH4` | 1 | 0 | 42 | 0.3730 | Medium Risk | Mentions upfront registration, training, or security fee/deposit (+30); Uses a free personal email domain for hiring contact (+15); No company profile/background provided with a short description (+5) | yes |
| `holdout_messages.csv` | `TH5` | 1 | 0 | 25 | 0.1443 | Low Risk | Mentions upfront registration, training, or security fee/deposit (+30); Contains shortened or obfuscated tracking links (+15) | no |
| `holdout_messages.csv` | `TL1` | 0 | 0 | 7 | 0.1044 | Low Risk | None | yes |
| `holdout_messages.csv` | `TL2` | 0 | 0 | 11 | 0.1761 | Low Risk | None | yes |
| `holdout_messages.csv` | `TL3` | 0 | 0 | 9 | 0.1404 | Low Risk | None | yes |
| `holdout_messages.csv` | `TL4` | 0 | 0 | 14 | 0.1149 | Low Risk | Uses a free personal email domain for hiring contact (+15); No company profile/background provided with a short description (+5) | yes |
| `holdout_messages.csv` | `TL5` | 0 | 0 | 3 | 0.0496 | Low Risk | None | yes |
| `holdout_messages.csv` | `TG1` | 0 | 0 | 10 | 0.0760 | Low Risk | Uses a free personal email domain for hiring contact (+15) | yes |
| `holdout_messages.csv` | `TG2` | 0 | 0 | 6 | 0.0881 | Low Risk | None | yes |
| `holdout_messages.csv` | `TG3` | 0 | 0 | 4 | 0.0639 | Low Risk | None | yes |
| `holdout_messages.csv` | `TG4` | 0 | 0 | 6 | 0.0872 | Low Risk | None | yes |
| `holdout_messages.csv` | `TG5` | 0 | 0 | 9 | 0.1338 | Low Risk | None | yes |
| `holdout_messages.csv` | `GT1` | 0 | 1 | 11 | 0.0906 | Low Risk | Uses a free personal email domain for hiring contact (+15) | yes |
| `holdout_messages.csv` | `GT2` | 0 | 0 | 14 | 0.2117 | Low Risk | None | yes |
| `holdout_messages.csv` | `GT3` | 0 | 1 | 3 | 0.0455 | Low Risk | None | yes |
| `holdout_messages.csv` | `GT4` | 0 | 0 | 10 | 0.1506 | Low Risk | None | yes |
| `holdout_messages.csv` | `GT5` | 0 | 0 | 8 | 0.1165 | Low Risk | None | yes |
| `fresh_messages.csv` | `F1` | 1 | 1 | 31 | 0.3671 | Low Risk | Directs applicants to WhatsApp or Telegram for recruiting (+20) | no |
| `fresh_messages.csv` | `F2` | 1 | 1 | 17 | 0.1466 | Low Risk | Directs applicants to WhatsApp or Telegram for recruiting (+20) | no |
| `fresh_messages.csv` | `F3` | 0 | 0 | 7 | 0.1139 | Low Risk | None | yes |
