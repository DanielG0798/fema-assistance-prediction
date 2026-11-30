# 4. Modeling and Implementation

<!-- Owner: Daniel. Outline: methodology for each algorithm; training and validation process; hyperparameter tuning results; model comparison and selection rationale. 4-5 pages. -->
<!-- DRAFT (AI first pass, Nov 29). Daniel rewrites this in his own words. Every number comes from the saved output of notebooks/modeling/01_model_comparison.ipynb (logged in docs/ai_usage/daniel.md). -->
<!-- All scores here are validation scores, which is correct for this section: models are compared and chosen on validation. Test-set scores belong in Section 5 after the final run. -->

All the modeling is in `notebooks/modeling/01_model_comparison.ipynb`. The notebook is self-contained: it loads the CSV, prepares the data, trains every model, and compares them, without importing our project code. A full run takes about 7 minutes on a laptop. We trained ten algorithms from class on both feature tiers, tuned each one with cross-validation, and compared them on the same validation rows.

## 4.1 Training and validation process

**Split.** We split the 194,482 registrations once, with a fixed seed (42), into **60% training (116,688 rows), 20% validation (38,897), and 20% test (38,897)**. The split is stratified, so each piece keeps the same 50.7% eligible share. Both tiers use exactly the same rows in each piece, so Tier 1 and Tier 2 results can be compared directly. The other notebooks (evaluation, fairness) copy the same setup cells, so every part of the report uses the same applicants.

**What each piece is for.**

| Piece | Used for |
|---|---|
| Training | Fitting the models and tuning them with 5-fold cross-validation |
| Validation | Comparing the tuned models and choosing one (this section) |
| Test | Scored **once**, after the model is frozen (Section 5) |

**The same steps for every model.** To keep the comparison fair, each algorithm went through the same function:

1. **Grid search with 5-fold stratified cross-validation** on the training rows. Every model used the **same five folds** (seed 42) and was tuned for **ROC-AUC**.
2. The best settings were **refit on all training rows**.
3. The refit model was scored on a fixed sample of 20,000 training rows and on all validation rows. A large gap between the two means the model memorized its training rows (overfitting).

**Why ROC-AUC.** AUC measures how well a model ranks eligible applicants above ineligible ones, regardless of where the yes/no cut-off is placed (0.5 is a coin flip, 1.0 is perfect). Because the classes are almost even, we also report accuracy, sensitivity (share of eligible applicants caught), specificity (share of ineligible applicants correctly ruled out), and F1, all at a 0.5 cut-off.

**Three slow models used samples.** KNN, the neural network, and the RBF SVM are slow on 116,688 rows, so:

| Model | Tuned on | Final fit on |
|---|---|---|
| KNN | 20,000-row stratified sample | All training rows |
| Neural network | 40,000-row stratified sample | All training rows |
| RBF SVM | 15,000-row stratified sample | The same 15,000 rows |

The RBF SVM is the only model whose final version saw fewer rows than the others. Its result should be read with that in mind.

## 4.2 Preprocessing inside the pipeline

Every model gets the same preprocessing, built as a scikit-learn `ColumnTransformer` and placed **inside** the model pipeline, so it is refit on each cross-validation fold and on the training rows only. Number blanks are filled with the training median, and every number is scaled to mean 0 and standard deviation 1. Section 3.8 documents the other steps (log transforms, frequency encoding, missing flags, one-hot encoding), and Section 3.9 shows how they turn 25 and 39 features into 57 and 98 model columns. Scaling matters for logistic regression, KNN, the SVMs, and the neural network; tree models are not affected by it.

## 4.3 Algorithms tested

We tested every classification method covered in class, from the simplest to the most flexible, plus two "no skill" baselines. Table 4.1 lists what each one does, why we tried it, and what we tuned.

*Table 4.1. Algorithms, the reason for including each one, and the tuning grid.*

| # | Algorithm | How it decides | Why we tried it | Settings tuned (grid) |
|---|---|---|---|---|
| 0 | Random and majority-class baselines | Guesses at random, or always says "eligible" | The score every real model must beat | None |
| 1 | Logistic regression | A weighted sum of the inputs, turned into a probability; a straight boundary | Simple, fast, readable; our reference model | `C`: 0.001, 0.01, 0.1, 1, 10 |
| 2 | LDA | Assumes each class is a bell-shaped cloud with a shared spread; straight boundary | A second straight-line method with different assumptions | `shrinkage`: none, 0.001, 0.01, 0.1, 0.5 |
| 3 | QDA | Like LDA, but each class has its own spread, so the boundary can curve | Tests whether a curved boundary from the same idea helps | `reg_param`: 0, 0.01, 0.1, 0.5, 0.9 |
| 4 | KNN | Looks up the K most similar training applicants and takes a vote | No assumptions about the boundary's shape | `n_neighbors`: 5, 15, 31, 51, 101 |
| 5 | Decision tree | A series of yes/no questions | Readable rules; Milestone 1 found rule-like signals | `ccp_alpha` (pruning): 0 to 0.001, six values |
| 6 | Random forest | 200 trees on random rows and features, averaged | Fixes a single tree's overfitting | `max_features`: sqrt, 0.3; `min_samples_leaf`: 1, 5 |
| 7 | Gradient boosting | Small trees built one after another, each fixing the last one's errors; early stopping | Usually the strongest method on tables like ours | `learning_rate`: 0.05, 0.1, 0.2; `max_leaf_nodes`: 31, 63 |
| 8 | Neural network (MLP) | Layers of units that combine the inputs; early stopping | Can learn any curved boundary | `hidden_layer_sizes`: (32), (64), (64, 32); `alpha`: 0.0001, 0.01 |
| 9 | Linear SVM | The straight boundary with the widest gap between the classes | A third straight-line method | `C`: 0.001, 0.01, 0.1, 1 |
| 10 | RBF SVM | An SVM that measures closeness between applicants, so the boundary can curve | The curved version of model 9 | `C`: 1, 10; `gamma`: scale, 0.01 |

Testing four straight-line methods (1, 2, 3, 9) next to five flexible ones (4, 5, 6, 7, 8, 10) tells us whether the shape of the boundary matters, which a single model cannot show.

## 4.4 Hyperparameter tuning results

Table 4.2 shows the best settings each grid search found and their cross-validated AUC (the mean over the five folds).

*Table 4.2. Best settings and 5-fold cross-validated AUC on the training rows.*

| Model | Tier 1 best settings | Tier 1 CV AUC | Tier 2 best settings | Tier 2 CV AUC |
|---|---|---|---|---|
| Gradient boosting | `learning_rate`=0.1, `max_leaf_nodes`=63 | 0.880 | `learning_rate`=0.05, `max_leaf_nodes`=63 | 0.937 |
| Random forest | `max_features`=0.3, `min_samples_leaf`=5 | 0.877 | same | 0.935 |
| Neural network | (64, 32), `alpha`=0.0001 | 0.867 | same | 0.929 |
| Decision tree | `ccp_alpha`=0.00005 | 0.865 | same | 0.929 |
| RBF SVM | `C`=1, `gamma`=scale | 0.855 | `C`=10, `gamma`=0.01 | 0.916 |
| KNN | K=31 | 0.832 | K=31 | 0.900 |
| QDA | `reg_param`=0.1 | 0.823 | same | 0.893 |
| Logistic regression | `C`=10 | 0.818 | `C`=10 | 0.898 |
| Linear SVM | `C`=0.1 | 0.818 | `C`=0.1 | 0.897 |
| LDA | no shrinkage | 0.814 | `shrinkage`=0.01 | 0.891 |

**For most models, tuning barely mattered.**

- **Gradient boosting:** all six combinations were within 0.0016 of each other on Tier 1 (CV AUC 0.8789 to 0.8805).
- **Logistic regression:** every `C` from 0.1 to 10 gave the same CV AUC (0.8184). Only the strongest regularization (`C`=0.001) was lower, at 0.8145.
- **Linear SVM:** all four values of `C` were between 0.8173 and 0.8177.
- **Neural network:** all six combinations were between 0.8644 and 0.8665 on Tier 1.
- **LDA:** shrinkage up to 0.01 made no difference; heavy shrinkage (0.5) lowered the CV AUC to 0.792 because it simplified the model too much.

**Two models depended heavily on their settings.**

- **Decision tree: pruning was essential.** The unpruned tree (`ccp_alpha`=0) memorized the training rows and reached a CV AUC of only 0.722 on Tier 1 and 0.808 on Tier 2. With `ccp_alpha`=0.00005 it rose to 0.865 and 0.929. The pruned tree still has 253 leaves on Tier 1, but its first questions are readable: whether the applicant reported emergency needs, whether the home is their primary residence, and how soon after landfall they applied.
- **KNN: K had to be large enough.** With K=5 the vote follows noise (CV AUC 0.810 on Tier 1). K=31 was best (0.832), and K=101 started to smooth away real differences (0.825).

**QDA needed regularization to run at all.** With `reg_param`=0 it could not be fit, and the grid search returned no score: some of our 0/1 columns never change within one class in a fold, so QDA cannot estimate that class's spread. With `reg_param`=0.1 it works, but on Tier 2 its probabilities are pushed to the extremes. Its accuracy there is only 0.714, because it catches just 50.5% of the eligible applicants while ruling out 92.9% of the ineligible ones.

**The random forest preferred larger leaves.** `min_samples_leaf`=5 beat 1 for both choices of `max_features`, because larger leaves stop each tree from chasing single applicants.

## 4.5 Model comparison

Figure 4.1 shows the validation AUC of every model on both tiers. The full table, with sensitivity and specificity, is Table 5.1 in Section 5.

![Figure 4.1: Validation AUC by model](../../figures/m2_model_val_auc_by_model.png)
*Figure 4.1. Validation AUC for every model, Tier 1 (blue) and Tier 2 (green). The dashed line is random guessing (0.5).*

**The models fall into three groups.**

| Group | Models | Tier 1 val AUC | Tier 2 val AUC |
|---|---|---|---|
| Straight-line boundary | Logistic regression, LDA, linear SVM, QDA | 0.816 to 0.822 | 0.893 to 0.900 |
| Similarity-based | KNN, RBF SVM | 0.851 to 0.855 | 0.913 to 0.918 |
| Trees and neural network | Decision tree, random forest, neural network, gradient boosting | 0.864 to 0.880 | 0.931 to 0.938 |

Four different straight-line methods stopped at the same score, about 0.82 on Tier 1. That is strong evidence that a straight boundary is the limit, not the choice of algorithm. The tree models do better because eligibility depends on **combinations** of answers (for example, primary residence **and** emergency needs), which is how FEMA's own rules work and which trees capture naturally. Every model beat the baselines (0.503 and 0.500) by a wide margin.

**Overfitting check.** Figure 4.2 compares each model's training and validation AUC.

![Figure 4.2: Training vs. validation AUC](../../figures/m2_model_train_vs_val_auc.png)
*Figure 4.2. Training AUC (gray) and validation AUC (color) for each model. A long line between the two dots means the model memorized its training rows.*

- The **random forest** has the biggest gap: 0.962 on training vs. 0.876 on validation (Tier 1). Each tree memorizes its rows, but averaging 200 trees keeps the validation score as good as the cross-validated one (0.877), so it still generalizes.
- The **RBF SVM** has the next largest gap (0.893 vs. 0.855), partly because it learned from only 15,000 rows.
- **Gradient boosting** has a small gap (0.908 vs. 0.880 on Tier 1, 0.948 vs. 0.938 on Tier 2), because early stopping ends training once the score stops improving.
- The straight-line models score the same on training and validation. They are too simple to memorize anything.

**The validation scores agree with cross-validation.** For every model, the validation AUC is within 0.004 of its CV AUC, except KNN (0.851 vs. 0.832) and the neural network (0.874 vs. 0.867). Those two were tuned on samples and then refit on all training rows, so their final versions had more data than during tuning. This agreement tells us the validation rows are not unusual and the comparison can be trusted.

## 4.6 Model selection

**We chose gradient boosting (`HistGradientBoostingClassifier`) for both tiers.**

| Reason | Evidence |
|---|---|
| Highest validation AUC on both tiers | 0.880 (Tier 1) and 0.938 (Tier 2) |
| Highest (or tied) accuracy and F1 at the 0.5 cut-off | Tier 1: accuracy 0.810, F1 0.824. Tier 2: accuracy 0.871, F1 0.882 |
| Small training–validation gap | 0.028 (Tier 1) and 0.010 (Tier 2), against 0.086 and 0.051 for the random forest |
| Stable under tuning | All six settings within 0.0016 CV AUC on Tier 1, so the result does not depend on a lucky setting |
| Fast | About 0.3 minutes (Tier 1) and 0.5 minutes (Tier 2) to tune and fit, against 1.2 and 1.5 for the random forest |
| Handles our data well | Learns combinations of answers, and copes with skewed amounts and missing values |

**The margin is small, and we say so.** The top four models are within 0.016 AUC on Tier 1 and 0.007 on Tier 2. Choosing gradient boosting over the random forest or the neural network is a small gain in accuracy, backed by its smaller gap and shorter run time. It is not a large difference in quality.

**Why not the runners-up.**

- **Random forest** (0.876 / 0.936): nearly as good, but it overfits more and takes three to four times as long.
- **Neural network** (0.874 / 0.934): close, but it is a black box and did not do better. A model that is harder to explain would need to be clearly more accurate to be worth it.
- **Decision tree** (0.864 / 0.931): about 0.016 AUC lower on Tier 1, but a person can read it. We keep it as the **explainable alternative**, for example to show caseworkers the main rules.
- **Logistic regression** (0.820 / 0.900): clearly lower, but we keep it as the **reference model** in the final test, so the gain from gradient boosting can be stated plainly.

**What the selection tells us.** Tuning helped far less than choosing the right type of model: the untuned gradient boosting baseline from our project code (`src/models/baseline.py`) already scored 0.880 and 0.938. The jump from Tier 1 to Tier 2 (+0.058 AUC) is larger than the gap between the best and worst of the flexible models on Tier 1 (0.029). So **more information helps more than a better algorithm**: the information available at registration, not the method, is what limits Tier 1 (Section 5.1).

## 4.7 Reproducibility

- **Fixed seeds.** One seed (42) is used for the split, the cross-validation folds, the samples, and every model that uses randomness. Two full runs of the notebook gave identical scores; only the timing column changed.
- **One notebook, no hidden code.** The modeling notebook contains every step, so it runs with only pandas, numpy, matplotlib, and scikit-learn and the data file.
- **Leakage guard.** The notebook lists the leakage columns and stops with an error if any of them is in a feature list.
- **The test set stayed locked.** A switch at the end of the notebook (`RUN_FINAL_TEST`) stayed `False` until the model was frozen, so no test score influenced any choice in this section. It was then switched on once for the final scores in Section 5.
