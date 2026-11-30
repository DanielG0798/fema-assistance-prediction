# 3. Comprehensive Data Analysis

<!-- Owners: Anthony (complete EDA with visualizations), Daniel (preprocessing details, feature engineering documentation, final dataset characteristics). 3-4 pages. -->

<!-- ===== Anthony's part: 3.1-3.6 ===== -->
<!-- AI wording, Nov 23-26: 3.1-3.5 condensed from Milestone 1 Section 3 (which Anthony co-wrote); 3.6 written from Anthony's answers, and "Why income" rewritten from his draft. Simplified at his request and reviewed by him, Nov 26. Logged in docs/ai_usage/anthony.md. -->

The full analysis is in `notebooks/eda/01_initial_eda.ipynb`, and column definitions are in `docs/data_dictionary.md`. Milestone 1 covered this analysis in detail. This section sums it up, then checks each finding against what the trained models showed (Section 3.6).

### 3.1 Data source and scope

The data is FEMA's *Individuals and Households Program – Valid Registrations (v2)*, a public dataset, filtered to Hurricane Ian (DR-4673) in Lee County, FL. We downloaded it with `src/data/fetch_fema.py`. It has **194,482 rows and 100 columns**: one row per household's application, dated 2022-09-27 to 2023-01-12. FEMA says it is raw data that can contain human errors, and it holds valid registrations only.

### 3.2 Target

`ihpEligible` is True when FEMA gave the household housing aid, other-needs aid, or both. The two classes are almost even: 98,648 eligible (50.7%) and 95,834 not (49.3%) (Figure D.1). Our stratified split keeps that 50.7% in the training, validation, and test sets, so we didn't need to resample.

### 3.3 Feature tiers and leakage

Every column has one role, set in `src/utils/columns.py`:

- **Tier 1:** 26 columns known at registration. They become 25 model features: `appliedDate` turns into `daysSinceLandfall`, and `damagedCity` is dropped.
- **Tier 2:** Tier 1 plus 14 columns learned at inspection, 39 features in all.
- **Leakage:** 43 columns that are results of FEMA's decision. Never used.
- **ID or constant:** 15 columns with nothing to learn from.
- **Under review:** `utilitiesOut`, held out for now. It is blank on 2.7% of rows, and 99.9% of those were approved.

To find leakage, we measured how strongly each column is linked to the target (Cramér's V, Figure 3.1). Decision results score near 1 (`ihpAmount` 1.00, `onaEligible` 0.95, `ineligibleReason` 0.70). The best legitimate column scores only 0.46. We moved `currentLocation` to Tier 2 because some of its values, like "FEMA-provided unit", are themselves a result of aid.

![Figure 3.1: Link with eligibility (leakage check)](../../figures/leakage_association.png)
*Figure 3.1. Each column's link with eligibility (Cramér's V). Leakage columns sit at the top.*

### 3.4 Distributions and relationships with the target

Most applicants were 50 or older (57%), lived alone or with one other person, owned their home (64%), and applied online or by app (77%) (Figure D.2). Damage amounts are very lopsided: FEMA-verified real-property loss (`rpfvl`) is $0 for about 83% of applicants. ZIP code has about 560 different values.

Some features change the approval rate a lot (Figure 3.2):

| Feature | Approval rate |
|---|---|
| Not the primary residence | about 0.4% |
| Reported emergency needs vs. not | 66% vs. 34% |
| Homeowners insurance vs. none | 47% vs. 55% |
| Income under $15k vs. above $175k | 61% vs. 45% ($0 income: 42%) |
| Applied in week 1 vs. week 5 after landfall | 65% vs. 19% (Figure D.4) |
| Tier 2: inspection completed vs. not | 73% vs. 38% |

No single numeric feature is strongly linked to the target; the strongest correlation is about 0.36 (Figure D.5). Some pairs are near-copies of each other: inspection issued vs. completed (1.00), and verified home damage vs. flood damage amount (0.97) (Figure D.6).

![Figure 3.2: Eligibility by feature](../../figures/eligibility_by_feature.png)
*Figure 3.2. Eligibility rate within each category of key features.*

### 3.5 Missing values and data quality

Nineteen columns have blanks, and six usable ones are more than 10% blank (Figure D.7). Most blanks mean something; they are not random. `renterDamageLevel` is 96% blank because it only applies to renters. `foodNeed` and `shelterNeed` are almost always "yes" when filled in, so a blank means "not reported".

The quality checks found:

- 14 constant columns
- 407 exact duplicate rows (0.21%), kept because they are likely different households with the same answers
- 6,357 rows (3.3%) with a census block outside Lee County
- hand-typed city names
- one impossible flood depth (960 inches)

Section 3.7 explains how each was handled.

### 3.6 What the models confirmed

Milestone 1's analysis made predictions about which signals would matter. The trained models (Section 4) and the permutation importance in Section 5.2 let us check them.

| Milestone 1 finding | What the Milestone 2 model showed | Verdict |
|---|---|---|
| Emergency needs: 66% vs. 34% approval | Most important input in both tiers (AUC drop 0.148 Tier 1, 0.116 Tier 2) | Confirmed |
| Non-primary residences almost never approved | 2nd most important Tier 1 input (0.086) | Confirmed |
| Insurance lowers approval | 3rd most important Tier 1 input (0.055) | Confirmed |
| Approval falls with weeks since landfall | `daysSinceLandfall` is 5th in Tier 1 (0.039); scoring later applications lowers AUC by 0.034 (Section 5.5) | Confirmed, with a limitation |
| No single strong column; the model needs several together | Gradient boosting, which combines many inputs, was chosen; even the top input explains only part of the AUC | Confirmed |
| Income gap of 16 points | `grossIncome` barely matters to the model (AUC drop under 0.005) | **Not confirmed** |
| `currentLocation` partly reflects aid already given | 2nd most important Tier 2 input (0.065) | A risk to watch (Section 5.5) |

**Why income didn't hold up.** The income gap in the EDA is real. But higher-income households are also more likely to have insurance and to own their home, and the model already knows both. So income tells it almost nothing new: it is **redundant**. A column can look strong on its own and still be redundant next to others. Income still matters for fairness, though: Section 5.3 checks whether the model's mistakes differ by income group.

**What this means.** Most of the EDA's predictions held up. That suggests the model learned the same patterns a careful analyst would see, not flukes in the training data. The two exceptions point at real limits: columns that repeat each other (income), and columns that may carry part of FEMA's decision (`currentLocation`).

<!-- ===== Daniel's part (3.7 onward): preprocessing, feature engineering, final dataset ===== -->
<!-- DRAFT (AI first pass, Nov 29). Daniel rewrites this in his own words. Numbers come from src/features/prepare.py and notebooks/modeling/01_model_comparison.ipynb (logged in docs/ai_usage/daniel.md). -->

### 3.7 Data preprocessing

Preprocessing happens in two stages, and the line between them is deliberate:

1. **Fixed rules, applied to the whole table before the split.** These steps don't learn anything from the data (for example "turn True/False into 1/0"), so applying them to every row can't leak information. They live in `clean()` in `src/features/prepare.py`, and the modeling notebook carries an identical copy so it can run on its own.
2. **Steps that learn from the data, applied after the split.** Filling blanks, scaling, and encoding categories all compute something from the rows they see (a median, a mean, a list of categories). They sit inside each model's pipeline and are fitted on the training rows only (Section 4.2).

**Step 1: Keep only the allowed columns.** The raw file has 100 columns. Using the roles in `src/utils/columns.py` (Section 3.3), we keep the target plus 25 features for Tier 1 or 39 for Tier 2.

| Removed | Columns | Why |
|---|---|---|
| ID and constant columns | 15 (`id` plus 14 that never change) | Nothing to learn. Filtering to one storm in one county made columns like `disasterNumber` and `county` identical on every row |
| Leakage | 43 | Results of FEMA's decision (Section 3.3) |
| `utilitiesOut` | 1 | Under review: its blanks are 99.9% approved (Section 3.3) |
| `damagedCity` | 1 | Hand-typed with no checks: 358 different spellings. ZIP code and census block give the same location reliably |

**Step 2: Give every column the right type.**

| Column type | Tier 1 | Tier 2 | What we did |
|---|---|---|---|
| Target `ihpEligible` | 1 | 1 | True/False → 1/0 |
| Yes/no answers (`emergencyNeeds`, `primaryResidence`, `verifiedOccupancy`, ...) | 10 | 17 | True/False → 1/0. **A blank stays blank**; it is not turned into "No" |
| Unordered codes (income bracket, own/rent, home type, ZIP, census block, ...) | 7 | 10 | Kept as categories, with no order |
| Numbers (age group, household counts, days since landfall, dollar amounts, water level) | 8 | 12 | Kept as numbers; the ordered ranges and the date are converted as described in Section 3.8 |

Keeping blanks as blanks matters because, as Section 3.5 showed, a blank usually means something (for example, the question did not apply). Filling them with "No" would erase that.

`grossIncome` stays an **unordered** category on purpose. Its `"0"` group (no income reported) is approved 42% of the time, less than both the lowest bracket (61%) and the highest (45%), so it does not behave like "the smallest income".

**Two bugs we found and fixed.** Checking the cleaned table against the raw file caught two problems with how the CSV is read:

- **Household counts crashed the cleaning.** Columns with no `">5"` value were read as numbers instead of text, so the text-to-number lookup failed. We now convert them to text first.
- **Yes/no columns with blanks were silently skipped.** The CSV stores a blank as a missing number, not as an empty value, so the check "is every value True or False?" failed and those columns stayed as text. They were then treated as categories instead of 0/1 inputs. After the fix, all 17 yes/no columns convert correctly, and the straight-line models in particular scored clearly better.

**Step 3: Decide how to handle each data-quality issue.** Section 3.5 listed the issues the quality checks found. Our decisions:

| Issue (Section 3.5) | Decision | Why |
|---|---|---|
| 14 constant columns | Dropped (Step 1) | No information |
| 407 exact duplicate rows (0.21%) | Kept | Most are likely different households with the same answers, and 0.21% is too few to bias the models |
| 6,357 rows (3.3%) with a census block outside Lee County | Kept | They are real registrations that FEMA processed under this disaster. Their rare ZIP and census codes get low frequency counts in the pipeline, so the models can still tell them apart |
| Hand-typed city names | Column dropped (Step 1) | ZIP code and census block replace it |
| Impossible flood depth (960 inches) | Kept, softened | Water level is log-transformed in the pipeline, which pulls extreme values in. Tree models only use the order of values, so one extreme value doesn't affect them |
| Blanks in 19 columns | Kept as blanks | Filled inside the pipeline, with a "was missing" flag (Section 4.2) |

**Step 4: Split.** The cleaned table is split 60 / 20 / 20 into training, validation, and test rows, stratified on the target with a fixed seed (Section 4.1). Both tiers use the same rows.

**What we deliberately did not do.**

- **No filling or scaling before the split.** A median or mean computed on all rows would carry information from the test rows into training.
- **No resampling.** The classes are already 50.7% / 49.3%.
- **No removing outliers.** Large dollar losses are real (severe damage), and they are exactly the cases the model needs to see.
- **No feature selection beyond the column roles.** Every allowed feature is given to the models, and Section 5.2 shows which ones they rely on.

The cleaned tables can be rebuilt with `python -m src.features.prepare`, which writes both tiers to `data/processed/`.

### 3.8 Feature engineering

Most features go to the models as they are. The ones below were built or changed so that the models can use them. The first three are fixed rules in `clean()`. The rest are learned from the training rows inside the pipeline (Section 4.2).

*Table 3.1. Engineered features.*

| Feature | Built from | How | Why |
|---|---|---|---|
| `daysSinceLandfall` | `appliedDate` | Days between Ian's landfall (Sept 28, 2022) and the application date | Models can't use a timestamp, but they can use "how soon". Approval falls from 65% in week 1 to 19% by week 5 (Section 3.4) |
| `applicantAge` | Age group | `<19` → 0, `19-34` → 1, `35-49` → 2, `50-64` → 3, `65+` → 4 | Keeps the order ("older") in one column instead of five unrelated categories |
| Six household counts | `householdComposition`, `occupantsUnderTwo`, ... | `0`–`5` stay as numbers, `>5` → 6 | Keeps the order; `>5` becomes 6, the smallest value it could be |
| ZIP code and census block | `damagedZipCode`, `censusGeoid` | Each code is replaced by how many training rows share it (frequency encoding), then log-transformed and scaled | 560 ZIP codes and 3,038 census blocks would need thousands of mostly empty 0/1 columns. A count is one column, and it tells the model how many neighbors applied |
| Dollar amounts and water level | `rpfvl`, `ppfvl`, `floodDamageAmount`, `waterLevel` | `log(1 + x)`, then scaled | Most values are 0 and a few are very large (next table) |
| "Was missing" flags | Number and yes/no columns with blanks | A 0/1 column marking where the original was blank | A blank usually means something (Section 3.5), and the flag keeps that after the blank is filled |
| Category columns | Income bracket, own/rent, home type, ... | One 0/1 column per category (one-hot encoding), with blanks as their own "missing" category | Models need numbers; unordered codes shouldn't get a fake order |

**Days since landfall.** Applications run from day −1 to day 106, with a median of day 9, and 72.3% arrived within the first 14 days. The single day −1 application is most likely a time-zone effect, since the dates are stored in UTC. The feature ranks 5th in Tier 1 importance (Section 5.2).

**Why frequency encoding works here.** The largest ZIP code has 9,837 training applicants, while hundreds of codes appear only a few times. A high count marks a hard-hit area where many people applied. A very low count often marks an address outside the main Lee County areas (Section 3.5). The counts are computed from the **training rows only**, and a code that never appears in training gets a count of 0, so the validation and test rows never influence them.

**Why the log transform.** The four amounts are 0 for 81% to 88% of applicants and have a few very large values. That long tail would dominate the models that use distances or weights (KNN, SVM, logistic regression, the neural network). Taking `log(1 + x)` keeps 0 at 0 and pulls the extremes in:

| Column | Share that are 0 | Median when above 0 | Maximum | Skewness before → after |
|---|---|---|---|---|
| `rpfvl` (verified home loss) | 83.2% | $12,375 | $214,565 | 7.6 → 1.9 |
| `ppfvl` (verified personal-property loss) | 80.9% | $3,749 | $13,895 | 2.3 → 1.7 |
| `floodDamageAmount` | 86.6% | $16,827 | $218,144 | 7.8 → 2.2 |
| `waterLevel` (inches) | 88.3% | 19 | 960 | 9.9 → 3.0 |

Tree models (decision tree, random forest, gradient boosting) only use the order of values, so for them the transform changes nothing.

**Missing-value flags.** The pipeline adds a flag for every number or yes/no column that has blanks in the training rows:

- **Tier 1 (5 flags):** `primaryResidence`, `homeDamage`, `emergencyNeeds`, `foodNeed`, `shelterNeed`.
- **Tier 2 (6 flags):** the same five plus `habitabilityRepairsRequired`.

Category columns don't need a flag, because their blanks become a "missing" category: `ownRent` and `selfAssessmentInformation`, plus `highWaterLocation` and `renterDamageLevel` in Tier 2.

**Ideas we did not build.**

- **Cleaning the city names:** not needed, because ZIP code and census block give the location reliably.
- **Ordering income:** rejected, because the `"0"` group breaks the order (Section 3.7).
- **Hand-made combinations** (for example "owner **and** uninsured"): not needed. The tree models build such combinations themselves, and the straight-line models, which can't, were never close to the best (Section 4.5).

### 3.9 Final dataset characteristics

After preprocessing, every registration is still in the data: **194,482 rows, one per registration**. Steps 1–3 in Section 3.7 removed columns, not rows.

*Table 3.2. The final modeling data.*

| | Tier 1 (registration) | Tier 2 (after inspection) |
|---|---|---|
| Features | 25 | 39 |
| Yes/no | 10 | 17 |
| Unordered categories (incl. ZIP and census block) | 7 | 10 |
| Numbers | 8 | 12 |
| Features with blanks | 7 | 10 |
| Share of all feature values that are blank | 6.1% | 10.5% |
| Model columns after the pipeline | 57 | 98 |

**Where the model columns come from.**

| Part of the pipeline | Tier 1 | Tier 2 |
|---|---|---|
| Numbers and yes/no answers, scaled | 18 | 25 |
| "Was missing" flags | 5 | 6 |
| Dollar amounts and water level, log-transformed | 0 | 4 |
| ZIP code and census block, frequency-encoded | 2 | 2 |
| Category 0/1 columns (one-hot) | 32 | 61 |
| **Total** | **57** | **98** |

**Split.** The three pieces have the same eligible share, so each one is a fair sample of the whole:

| Piece | Rows | Eligible |
|---|---|---|
| Training | 116,688 (60%) | 50.7% |
| Validation | 38,897 (20%) | 50.7% |
| Test | 38,897 (20%) | 50.7% |

**Blanks in the final features.** The columns with the most blanks are the ones that only apply to some applicants:

| Column | Tier | Blank |
|---|---|---|
| `renterDamageLevel` | 2 | 96.2% |
| `highWaterLocation` | 2 | 88.3% |
| `shelterNeed` | 1 | 82.0% |
| `habitabilityRepairsRequired` | 2 | 72.6% |
| `foodNeed` | 1 | 52.1% |
| `selfAssessmentInformation` | 1 | 14.8% |
| `homeDamage` | 1 | 3.9% |
| `ownRent`, `primaryResidence` | 1 | 0.3% each |

**Who is in the data.** The applicants match the profile in Section 3.4:

- 56.7% are 50 or older (age group 3 or 4).
- 67.7% live alone or with one other person.
- The median application came 9 days after landfall.

**Where the data lives.** `python -m src.features.prepare` writes both tiers to `data/processed/ihp_dr4673_lee_application.parquet` and `ihp_dr4673_lee_inspection.parquet`. These files are not in the repository, because they are rebuilt from the raw download. The modeling notebook builds the same tables itself from the CSV, so it does not need them.
