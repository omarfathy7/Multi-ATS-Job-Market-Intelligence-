# Programmatic Data Quality Audit Report

Generated directly from executable inspection of the pinned raw dataset.

## 1. Source & Integrity
- **Dataset:** `NextGig-Rocks/global-job-postings-multi-ats`
- **Pinned Revision SHA:** `fc9787e07b2a9b5f11a470c503c36e854abd6378`
- **SHA-256:** `b80c4d541eec3649c5b8d0143a11ddbc9a60691e1c27f6d574b501d4c9ff3f14`
- **Dimensions:** `112,816` rows × `47` raw columns (`63` cleaned columns)
- **Exact Duplicates:** `0` full rows | `0` descriptions | `6,693` `(company, title, location_resolved)` tuples

## 2. Quarantined Corrupted Columns (Excluded)
- Dropped shifted/mismatched LLM-parsed fields: `bonus, equity, on_target_earnings, pay_frequency, salary_type, security_clearance, work_authorization_requirements`

## 3. Canonicalization & Coverage Summary
- **Companies:** `13,412` unique (`23` ATS platforms)
- **Countries:** `540` raw unique strings → `457` canonical countries (`74,093` US postings, `71,754` with parsed 2-letter US state)
- **Work Model Clean Distribution:** `{'On-site': 72675, 'None': 25700, 'Hybrid': 8885, 'Remote': 5556}`
- **Seniority Clean Distribution:** `{'None': 55406, 'Mid': 33717, 'Entry': 14594, 'Senior': 7284, 'Intern': 1029, 'Leadership': 786}`
- **Skills JSON Lists:** `80,250` non-empty rows (`162` parse errors); `71,877` raw unique → `53,460` canonical unique skills

## 4. Annualized USD Salary Normalization & MNAR Bias
- Raw rows with `salary_min` or `salary_max`: `52,106` (`498` non-positive or inverted excluded)
- Clean annualizable USD rows: **`44,017`** (`17,294` yearly `[$15k–$1M]` + `26,723` hourly `[$7.25–$500] × 2,080`) across `7,347` companies
- Annualized USD quantiles: `{'0.05': 32416.8, '0.25': 41600.0, '0.5': 57000.0, '0.75': 97520.8, '0.95': 185000.0}`

### Disclosure Bias by Country (Top 10)
| Country | Total Postings | Salary Disclosed (%) |
|---|---:|---:|
| United States | 74,093 | 55.97% |
| United Kingdom | 5,916 | 21.20% |
| Canada | 4,923 | 64.01% |
| India | 4,209 | 1.26% |
| France | 2,107 | 36.17% |
| Australia | 867 | 16.03% |
| Mexico | 799 | 4.63% |
| Germany | 728 | 17.99% |
| Netherlands | 490 | 36.53% |
| Spain | 400 | 10.50% |

### Disclosure Bias by ATS Platform (Top 12)
| ATS Platform | Total Postings | Salary Disclosed (%) |
|---|---:|---:|
| Workday | 40,378 | 47.85% |
| Oracle Cloud Recruiting | 13,805 | 19.75% |
| SmartRecruiters | 13,284 | 34.20% |
| iCIMS | 11,828 | 63.65% |
| Unknown | 8,553 | 44.14% |
| Greenhouse | 4,730 | 58.60% |
| Paylocity | 3,784 | 59.91% |
| Paycom | 3,134 | 61.39% |
| Workable | 2,325 | 28.47% |
| UKG/UltiPro | 2,231 | 53.47% |
| GovernmentJobs | 2,215 | 95.12% |
| Lever | 1,084 | 52.31% |

## 5. Exploratory vs. Authoritative Count Reconciliation
Initial read-only discovery before running `src/job_intel/data/cleaning.py` estimated `74,090` US postings and `44,055` clean USD rows. The deterministic cleaning pipeline establishes **`74,093` US postings** and **`44,017` clean annualizable USD rows** as authoritative:
- **US Postings (`74,090` → `74,093`, `+3` rows):** Raw ASCII alias matching summed `USA` (`35,399`), `United States` (`20,106`), `US` (`13,104`), `United States of America` (`5,480`), and `United States Of America` (`1`) = `74,090`. Applying `unicodedata.normalize("NFKC", ...)` in `normalize_text()` recovered `3` genuine US postings with Unicode non-breaking spaces (`2` `'United\u202fStates'`, `1` `'United\xa0States'`).
- **Clean Annualizable USD Rows (`44,055` → `44,017`, `-38` rows):** Early discovery filtered unit bounds (`$15k–$1M` yearly; `$7.25–$500` hourly) without rejecting half-zero or inverted pairs (`17,315 + 26,740 = 44,055`). `clean_salary()` rejects `salary_min <= 0`, `salary_max <= 0`, or `salary_min > salary_max` **before** unit bounds, dropping `38` corrupted pairs (`21` yearly: `20` with `salary_min = 0.0` + `1` inverted `50,000 -> 0.0`; `17` hourly with `salary_min = 0.0`) whose midpoint (`0.5 * max`) fell artificially inside bounds, leaving **`17,294` yearly + `26,723` hourly = `44,017`**.
