# 2. Enhanced Business Understanding

<!-- Owner: Nandor. Outline: refined problem definition; updated success criteria; lessons learned about the domain. 1-2 pages. -->
<!-- DRAFT (AI first pass, Nov 15). Nandor rewrites this in his own words. -->
<!-- Numbers marked [VAL] come from the validation set in notebooks/modeling/01_model_comparison.ipynb and must be replaced with test-set numbers after the model freeze. -->
<!-- Nov 29: the [TODO] items are resolved (Question 3, the explainability row, the Tier 1 wording). Only [VAL] numbers remain. -->

## 2.1 Refined problem definition

In Milestone 1, we asked whether FEMA would award Individuals and Households Program (IHP) aid to an applicant, based on what we know about them. After building the models, we split that question into three more exact ones.

**Question 1: at registration (Tier 1).** Using only the 25 answers a household gives when it registers, how likely is it to receive an award? FEMA could use this version to sort the queue when an application arrives.

**Question 2: after the inspection (Tier 2).** Using those answers plus the 14 fields filled in later, such as the inspection results, how likely is it to receive an award? This version is more accurate, but comes later and is less useful for sorting.

**Question 3: who is in the "not awarded" group.** About half of the applicants did not receive aid, but they do not form one group. Some were turned down on the merits, for example because insurance covered the loss or the damage did not qualify. Others did not finish the process because they did not send documents or respond to FEMA. Our data records both outcomes as “not eligible”. A model trained on everyone therefore predicts “will this household end up with an award,” which partly reflects who completes the paperwork. We keep all applicants in the model because FEMA cannot know at registration who will finish. Section 5.4 shows how this mix affects the model’s mistakes, and Section 6 lists a separate “completed the process” model as future work.


<!-- If Daniel did build the completed-only model, replace the last two sentences with its results. -->

The purpose has not changed: the model supports a caseworker’s decision. It never denies aid on its own; a person makes every final decision.

## 2.2 Updated success criteria

The Milestone 1 targets came from early, untuned models that had not yet been re-run on the verified data. We described them as goals, not promises. The table shows each target alongside the results from the tuned models.

| Objective | Milestone 1 target | Result | Met? |
|---|---|---|---|
| Predict an award at registration (Tier 1) | ROC-AUC of 0.90 or higher, F1 of 0.91 or higher | ROC-AUC 0.880, F1 0.824 [VAL] | No |
| Predict an award after inspection (Tier 2) | ROC-AUC of 0.94 or higher | ROC-AUC 0.938 [VAL] | Almost |
| Beat the simple approaches | Clearly beat majority-class guessing and logistic regression | Tier 1 accuracy 81.0% against 50.7% for guessing; ROC-AUC 0.880 against 0.820 for logistic regression [VAL] | Yes |
| Be fair to every group | No age or income group has an error rate more than 5 percentage points above the overall rate | Tier 1: largest gap 4.7 points (ages 19-34). Tier 2: ages 19-34 are 5.1 points above; all income groups are within the limit [VAL] | Tier 1 yes, Tier 2 missed by 0.1 point |
| Be explainable | The main drivers match FEMA's own eligibility rules | The top drivers are emergency needs, primary residence, and insurance (Section 5.2), all part of FEMA's eligibility rules | Yes |

Two of these need an honest explanation.

**The Tier 1 target was too high.** The original 0.90 came from a baseline run before we verified the data and feature lists. Using the verified data, we tuned ten different algorithms with 5-fold cross-validation. The best four finished within 0.016 of each other, between 0.864 and 0.880. When very different methods stop at the same place, the limit is in the information available at registration, not the choice of algorithm. We therefore restate the Tier 1 criterion as follows: clearly beat the reference models and state plainly how accurate triage at registration can be.

**Accuracy is not the only measure that matters.** The best Tier 1 model finds 87.4% of applicants who were awarded aid, but it also predicts “award” for about a quarter of those who were not (specificity 74.4%) [VAL]. These two mistakes do not have the same cost for a triage tool. Section 5 covers the cost of each.

## 2.3 Lessons learned about the domain

**Much of the dataset is the answer, not the question.** 43 of the 100 columns record the result of FEMA’s decision, such as award amounts and the reason for ineligibility. Using any of these columns would give a perfect score on paper but a useless model in practice. Sorting columns by when their values become known was our most important step.

**When the information arrives matters as much as what it is.** An inspection was issued for 36% of applicants, and 73% of those applicants received an award, compared with 38% of applicants without an inspection. The inspection fields raise the best ROC-AUC from 0.880 to 0.938 [VAL], but FEMA only has them later. The business choice is between an earlier, rougher signal and a later, sharper one.

**"Not eligible" does not mean "did not qualify".** The label mixes several outcomes. Among applicants without an award, 30% had insurance, 19% had no eligible damage or needs, 13% did not respond or withdrew, and 35% were never referred to the program. A household that stopped answering letters is counted the same way as one whose claim was rejected. This is why we included Question 3, and it is the main caution for anyone using the model’s output.

**The process follows rules, and the models show it.** Decision-tree models did best, while straight-line models all stopped near 0.82 on Tier 1. That fits a program where the outcome depends on combinations of conditions, such as a primary residence together with an emergency need. The model learns some of FEMA’s own screening rules, including the flat $700 Serious Needs Assistance payment that is approved soon after registration.

**One storm, one county.** Every row is Hurricane Ian in Lee County. Nothing here shows that the same model would work for a different disaster, a different state, or a year with different program rules.
