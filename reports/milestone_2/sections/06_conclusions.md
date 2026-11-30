# 6. Conclusions and Recommendations

<!-- Owner: Nandor. Outline: key findings summary; practical recommendations; future work; project reflection and lessons learned. 2-3 pages. -->
<!-- DRAFT (AI first pass, Nov 29), written from Sections 2-5 and the notebooks. Nandor rewords it in his own words. -->
<!-- [VAL] = validation-set number. Replace with the test-set number after the test run, then delete the tag. -->
<!-- 6.4: the lessons are drawn from what happened in this project. Each member should check the team points and may add one of their own. -->

## 6.1 Key findings

**A useful model, with a clear ceiling.** Gradient boosting was the best of ten algorithms on both tiers, with a ROC-AUC of 0.880 at registration (Tier 1) and 0.938 after inspection (Tier 2) [VAL]. It is far better than the simple approaches: it reaches 81.0% accuracy, compared with 50.7% for always guessing “eligible”, and 0.880 ROC-AUC, compared with 0.820 for logistic regression [VAL]. The top four models finished within 0.016 of each other on Tier 1, so the limit is the information on the application form, not the choice of algorithm.

**We missed two of our own targets, and we know why.** The model falls short of the Milestone 1 targets for Tier 1 (0.90 ROC-AUC and 0.91 F1) and is just under the Tier 2 target of 0.94 [VAL]. Those targets came from early baselines run before we verified the data (Section 2.2). The models also do a little worse on later applications: when trained on the first two weeks and scored on later weeks, Tier 1 drops from 0.883 to 0.849 (Section 5.5). A realistic expectation for live use at registration is about 0.85.

**The mistakes lean one way.** At Tier 1, the model misses 12.6% of households that received aid but predicts aid for 25.6% of those that did not [VAL]. After inspection, these rates fall to 4.5% and 21.6% [VAL]. The more harmful mistake, missing a household that needed help, is the rarer one.

**Fair by our measure at registration, just short after inspection.** At Tier 1, no age or income group is more than 5 points above the overall error rate; the largest gap is 4.7 points for ages 19–34 [VAL]. At Tier 2, the same group is 5.1 points above, so Tier 2 misses the target by 0.1 point [VAL]. Error rates fall as age and income rise, and the gap comes almost entirely from predicting aid for households that did not receive it, rather than missing households that did (Section 5.3).

**"Not eligible" is not one group.** The label mixes households FEMA turned down with households that never finished the process. About one in five of the model’s Tier 1 false positives (19.7%) are unfinished applications [VAL]. Some of the model’s “mistakes” are households that looked eligible and then dropped out.

**The data mattered more than the model.** 43 of the 100 columns record the result of FEMA’s decision, and finding and removing them mattered more than any modeling choice: with them, any model would look perfect on paper and be useless in practice. The model that remains learns mostly from FEMA’s own rules, such as emergency needs, primary residence, and insurance (Section 5.2).

## 6.2 Practical recommendations

**1. Use the model to sort the queue, never to decide.** A caseworker makes every final decision, and the model only changes the order in which applications are reviewed.

**2. Use three piles instead of one yes/no cut-off.** With cut-offs at 20% and 80%, the registration model puts about 55% of applications into a “likely eligible” or “likely not eligible” pile, where it is right about 9 times out of 10 [VAL]. The other 45% are uncertain, so caseworkers should look there first (Section 5.4).

**3. Treat "likely not eligible" as a prompt, not a rejection.** Tell the household what is usually missing, such as proof of occupancy or an insurance decision, so it can still complete its application.

**4. Follow up on households that look eligible but stop responding.** Unfinished applications make up about one in five Tier 1 false positives. They are most common among applicants who report no income (18.1% unfinished) and applicants aged 19–34 (10.7%) [VAL]. A reminder call or a follow-up on missing documents is a cheap way to help some of them finish.

**5. Use each tier when it is available.** Use the registration model (Tier 1) on the day an application arrives, and switch to the inspection model (Tier 2) once the inspection is back. Before Tier 2 is used in practice, remove the `currentLocation` values that only exist after aid is given (Section 5.5).

**6. Choose the cut-off on purpose.** If FEMA cares most about not missing households, lowering the cut-off at Tier 1 from 50% to 40% finds about 600 more eligible households and leads to about 700 more extra reviews, out of 38,897 applications [VAL].

**7. Recheck fairness every time the model is retrained.** Ages 19–34 sit right at the 5-point limit, and the under-19 group is too small to judge. The error rate by group should be part of every update, not a one-time check.

## 6.3 Future work

- **Test on another disaster or county.** Everything here comes from one hurricane in one county, so the next step is to test the model on a different storm before trusting it elsewhere.
- **Model "finished the process" and "qualified" as two separate steps.** One model would predict who completes the application, and a second would predict who qualifies among those who complete it. This would separate the two groups that “not eligible” mixes today.
- **Predict the reason for ineligibility, not only yes or no.** A model that predicts “likely missing insurance decision” is more useful to a caseworker than one that predicts “likely not eligible”.
- **Retrain as applications arrive.** Section 5.5 shows the model does worse on later applicants. Retraining every week on the newest applications could close part of that gap.
- **Add outside data.** Flood-zone maps or storm-surge depth by address could add information the application form lacks.
- **Try fairness-aware methods.** For example, use a separate cut-off for each age group, and measure the accuracy cost.

## 6.4 Project reflection and lessons learned

**Decide when each column becomes known before building anything.** Sorting the 100 columns into “known at registration”, “known after inspection”, and “result of the decision” was the most important step in the project, and every later result depends on it.

**Set targets after the baseline is verified.** Our Milestone 1 targets came from numbers we had not yet checked on verified data. Next time, we would either set targets after re-running the baseline or clearly state that they are provisional.

**One accuracy number hides what matters.** Accuracy alone did not show which kind of mistake the model makes or for whom, but splitting the errors by type and by group (Sections 5.3 and 5.4) changed how we read the results.

**Shared settings made teamwork possible.** Using one random seed and one train/validation/test split across all notebooks meant three people could analyze the same applicants and get the same model. When the data file or library versions differed between computers, results differed slightly (by 0.003 ROC-AUC), so the team should also share one data file and one environment.

**Splitting the work by section kept us from overwriting each other.** Each member owned separate notebooks and report sections, and shared files had clear “only this person edits here” markers. The weak point was the order of work: the final test-set run came last, so every section that depended on it had to wait. Next time we would freeze the model and run the test set earlier, before writing the results.
