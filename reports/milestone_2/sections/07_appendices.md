# 7. Technical Appendices

<!-- Owner: Nandor (assembly). Outline: code, additional visualizations, detailed model outputs, data dictionary. -->
<!-- DRAFT (AI first pass, Nov 15; Appendix D numbered Nov 29). Items marked [CONFIRM] depend on what Daniel finishes. -->
<!-- The appendices do not count toward the 15-25 page limit. -->

## Appendix A. Code

The complete code is in the Jupyter notebooks below. Each one runs from top to bottom with Restart & Run All and is submitted as both `.ipynb` and PDF.

| Notebook | What it does | Owner |
|---|---|---|
| `notebooks/eda/01_initial_eda.ipynb` | Exploratory data analysis, column roles, leakage evidence | Anthony |
| `notebooks/preprocessing/01_data_cleaning.ipynb` [CONFIRM] | Cleaning and feature engineering | Daniel |
| `notebooks/modeling/01_model_comparison.ipynb` | Ten algorithms, tuning, comparison, final test | Daniel |
| `notebooks/evaluation/01_model_evaluation.ipynb` | Metrics, permutation importance, temporal check, `currentLocation` leakage check | Anthony |
| `notebooks/evaluation/02_fairness_business.ipynb` | Fairness by age and income, business value | Nandor |

How to reproduce the results: install the packages in `requirements.txt`, place `ihp_dr4673_lee.csv` in `data/raw/`, and run the notebooks in the order above. Every split and model uses the random seed 42.

## Appendix B. Data dictionary

The full data dictionary is `docs/data_dictionary.md`. It lists all 100 columns with their type, share of missing values, FEMA's description, and the role we gave each one (target, Tier 1 feature, Tier 2 feature, leakage, or ID/constant).

## Appendix C. Detailed model outputs

- Full grid-search tables for every model and both tiers (from the modeling notebook) [CONFIRM: which tables Daniel wants shown]
- Fairness tables for every age and income group, both tiers (from the fairness notebook)
- Triage table: share of applications in each confidence pile and how often the model is right (from the fairness notebook)

## Appendix D. Additional figures

Figures that support the report but did not fit in the main text. D.1 to D.7 are the Milestone 1 exploratory figures cited in Section 3 (same numbering as the Milestone 1 report). D.8 onward are Milestone 2 figures.

<!-- Figures already shown in the main text are not repeated here: leakage_association (3.1), eligibility_by_feature (3.2), m2_eval_roc_curves (5.1), m2_eval_permutation_importance (5.2), m2_fair_error_rate_by_group (5.3), m2_fair_error_type_by_group (5.4), m2_fair_false_positives_by_reason (5.5), m2_eval_applications_by_week (5.6 after assembly). -->

![Figure D.1: Target balance](../../figures/target_balance.png)
*Figure D.1. Class balance of `ihpEligible`: 50.7% eligible, 49.3% not eligible.*

![Figure D.2: Applicant profile](../../figures/applicant_profile.png)
*Figure D.2. Age, household size, ownership, and registration method.*

![Figure D.3: Eligibility by ZIP](../../figures/eligibility_by_zip.png)
*Figure D.3. Eligibility across the 22 largest ZIP codes.*

![Figure D.4: Eligibility by week](../../figures/eligibility_by_week.png)
*Figure D.4. Eligibility by week of application after landfall.*

![Figure D.5: Correlation with target](../../figures/correlation_with_target.png)
*Figure D.5. Correlation of each numeric feature with the target.*

![Figure D.6: Correlation matrix](../../figures/correlation_matrix.png)
*Figure D.6. Feature-to-feature correlations.*

![Figure D.7: Missing values](../../figures/missing_values.png)
*Figure D.7. Share of missing values per column.*

![Figure D.8: Cut-off trade-off](../../figures/m2_fair_threshold_tradeoff.png)
*Figure D.8. Missed-eligible rate and wrongly-eligible rate as the decision cut-off moves, for both tiers (Section 5.4).*

![Figure D.9: Unfinished applications by group](../../figures/m2_fair_unfinished_by_group.png)
*Figure D.9. Share of applications that were never finished (did not respond, withdrew, or still owed documents), by age and income group (Section 5.4).*

<!-- [CONFIRM with Daniel] D.10 onward: any m2_model_*.png figures from the modeling notebook that Section 4 does not show in the main text (for example train_vs_val_auc, decision_tree_tier1). The files are not committed yet. -->

<!-- Every figure that cites validation numbers gets re-exported after the test run; file names stay the same, so nothing here changes. -->

## Appendix E. AI usage log

The team's combined log is `docs/AI_USAGE.md`. It records, by date, what the AI tools did and what each team member wrote, changed, or checked.

## References

FEMA. *OpenFEMA Dataset: Individuals and Households Program - Valid Registrations v2.* https://www.fema.gov/openfema-data-page/individuals-and-households-program-valid-registrations-v2

FEMA. *Serious Needs Assistance* (fact sheet). https://www.fema.gov/fact-sheet/serious-needs-assistance-0

[CONFIRM: add any source Daniel or Anthony cite in Sections 3-5]
