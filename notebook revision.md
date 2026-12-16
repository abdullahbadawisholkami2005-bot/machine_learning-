# Notebook Revision — Discussion Guide

This guide follows the notebook from source data through deployment. For each part, use the same discussion pattern: **why it was used, what resulted, how to interpret it, its benefit, and its limitation**.

## Run configuration at a glance

- The source Parquet contains **2,280,090 rows and 49 columns**.
- To keep training practical on a memory-limited machine, this run uses a deterministic, stratified **300,000-row subset**.
- The subset contains **266,744 benign rows and 33,256 attack rows**.
- It is sorted by `Stime` and split chronologically: **210,000 train / 45,000 validation / 45,000 test**. `Stime` orders the rows but is not a model feature.
- The established feature schema is unchanged: **41 features (37 numeric and 4 categorical)**.
- The six model checkpoints and the final version 2 model bundle are saved under `artifacts/`. The completed run took about **236 seconds**, with sampled peak RAM around **2.1 GiB**.

## 1. Source data and run setup

**Why we used it:** Inspect the source size and schema first, and use a repeatable subset so training and evaluation fit the available memory.

**Result:** The raw source has 2,280,090 rows and 49 columns. The actual run uses 300,000 stratified rows, then sorts them by event time for the chronological split.

**How to interpret it:** The reported model metrics describe this sampled run, not a model trained on every source row. The sample retains both labels, but its chronological partitions still represent different time periods.

**Benefit:** The sample makes the run reproducible and much less demanding than full-data training while keeping a final untouched test period.

**Limitation:** A sample can miss rare attack patterns. Results on this subset do not establish performance on all source records or on live network traffic.

## 2. Cleaning and data-quality audits

**Why we used it:** Normalize categories and identify invalid values, missingness, repeated rows, and suspicious flow measurements before modeling.

**Result:** `proto`, `service`, and `state` are normalized; invalid negative or infinite measurements are treated as missing. Duplicate and feature-vector hashes are kept as audit evidence. The notebook retains duplicate rows rather than assuming repeats are erroneous. In this run’s subset, the consistency checks found no flagged rows. `attack_cat` is absent for benign records, so its missingness is expected and it is not a model input.

**How to interpret it:** An audit count is evidence about the data, not an instruction to delete a row. A repeated flow may be valid, and unusual magnitudes may be attack behavior rather than bad data.

**Benefit:** The process makes data-quality decisions visible and avoids silently removing potentially informative attack examples.

**Limitation:** Automated checks only cover the rules implemented in the notebook. Passing them does not prove that every record is correct or representative.

## 3. Exploratory data analysis (EDA)

**Why we used it:** Understand class balance, feature distributions, category frequencies, associations, and possible multicollinearity before choosing models.

**Result:** The 300,000-row run has 33,256 attacks and 266,744 benign rows. In a 100,000-row EDA sample, the largest absolute Spearman associations with the binary label were `ct_state_ttl` (**0.928**) and `sttl` (**0.749**). In the 20,000-row VIF sample, `Dpkts` (**18.46**) and `dbytes` (**16.95**) were the largest listed VIF values. Distribution and category plots use fixed samples to keep memory bounded.

**How to interpret it:** These are associations, not causal explanations. Strong label association can help prediction, but can also reflect how this benchmark was collected. Higher VIF suggests overlapping information among predictors.

**Benefit:** EDA helps explain class imbalance and informs suitable metrics, transformations, and caution around correlated features.

**Limitation:** Sampled plots and diagnostics are approximate; neither correlation nor VIF establishes causation or guarantees that features generalize to another dataset.

## 4. Candidate feature engineering

**Why we used it:** Check whether simple flow aggregates could add useful information, such as total bytes, total packets, and mean bytes per packet.

**Result:** These candidates were generated and reviewed, but **not added** to the model inputs. The existing 41-feature schema remains unchanged.

**How to interpret it:** The current model results and app are based on the original feature set, not these derived candidates.

**Benefit:** Preserving the schema keeps the trained pipelines, app inputs, and comparisons consistent.

**Limitation:** The new aggregates were not evaluated in a controlled model comparison, so they may contain useful signal that this run does not capture.

## 5. Chronological split and preprocessing

**Why we used it:** A time-ordered split checks whether patterns learned from earlier flows work on later flows. Preprocessing must learn only from training data to prevent validation/test information leaking into fitting.

**Result:** The split is 210,000 train rows, 45,000 validation rows, and 45,000 test rows. All models use the same 41-feature schema. Each model fits its own preprocessing once on its training rows only; anomaly-detector preprocessing is fit using benign training rows only. Validation and test scores are calculated in batches of at most 50,000 rows.

**How to interpret it:** Training fits model and preprocessing parameters; validation chooses models, thresholds, and the decision rule; test estimates final performance after those choices are fixed.

**Benefit:** The chronological holdout is easier on memory than full-data cross-validation and makes test data unavailable during selection.

**Limitation:** The subset is stratified before it is sorted and split, so it is still a sampled benchmark. There is no cross-validation cell; a single holdout may not capture all possible time periods.

## 6. Model training

All six models use the same feature schema and training-only preprocessing approach. Anomaly detectors learn from benign training rows; supervised models learn from labeled training rows. Checkpoints allow completed models to be reused, and training data and fitted models are released between model cells.

### Isolation Forest

**Why we used it:** It is an unsupervised detector that identifies points isolated quickly by random partitions, trained here on benign flows only.

**Result:** It used all **195,029 benign training rows**.

**How to interpret it:** A flow that is easier to isolate from the benign reference population receives a more anomalous score; the score is not an attack probability.

**Benefit:** It can flag unusual patterns without requiring attack labels during fitting.

**Limitation:** Unusual does not necessarily mean malicious, and the model can miss attacks that resemble benign traffic.

### IncrementalPCA reconstruction detector

**Why we used it:** PCA provides a compact representation of benign traffic; reconstruction error can indicate a flow that does not fit that representation.

**Result:** The notebook uses **IncrementalPCA with 64 components**, partial-fit in chunks of 50,000, over all **195,029 benign training rows**.

**How to interpret it:** A higher reconstruction error means the flow is less well represented by the learned benign subspace. This error is a ranking score, not a probability.

**Benefit:** Incremental fitting uses all benign training rows without holding a full transformed matrix in memory.

**Limitation:** Linear components may not represent complex traffic patterns, and unusual benign behavior can also have high reconstruction error.

### Local Outlier Factor (LOF)

**Why we used it:** LOF compares local neighborhood density, which can find points that are unusual relative to nearby benign examples.

**Result:** It used a **50,000-row benign training sample**.

**How to interpret it:** A flow with substantially lower local density than its neighbors is treated as more anomalous.

**Benefit:** It captures local structure that a global model can overlook.

**Limitation:** LOF is more expensive to score; its sample may miss benign subgroups, and results depend on neighborhood structure.

### HistGradientBoostingClassifier

**Why we used it:** A supervised gradient-boosted tree model can learn nonlinear feature interactions from labeled benign and attack rows.

**Result:** It used **all 210,000 training rows**, with balanced class weights supported by the installed scikit-learn.

**How to interpret it:** Its output is a supervised attack score exposed as a probability-like value. The value is not guaranteed to be calibrated.

**Benefit:** It performed strongly on this validation set while using all rows in the selected training split.

**Limitation:** It depends on representative labeled attacks; benchmark performance may not transfer to unseen environments.

### Logistic Regression using SGD

**Why we used it:** Logistic regression gives a simple linear supervised baseline. SGD makes fitting on all training rows more memory-light.

**Result:** It uses `SGDClassifier(loss="log_loss", class_weight="balanced")`, **all 210,000 training rows**, 50,000-row shuffled chunks, and three passes.

**How to interpret it:** It learns a linear decision boundary in the preprocessed feature space and returns a probability-like score.

**Benefit:** It trains quickly with bounded working memory and provides a useful comparison against nonlinear models.

**Limitation:** A linear boundary may not capture complex relationships; its scores are not automatically calibrated probabilities.

### Random Forest

**Why we used it:** A forest of decision trees can model nonlinear patterns and interactions as another supervised benchmark.

**Result:** It used a stratified **200,000-row sample**, with 100 trees, maximum depth 20, minimum leaf size 5, balanced-subsample class weights, and two jobs.

**How to interpret it:** Its aggregate tree votes provide a supervised attack score.

**Benefit:** It can capture nonlinear relationships while depth and leaf limits constrain model size.

**Limitation:** It cannot be trained in chunks like SGD, so it uses a capped sample; it may require more memory and training time than the linear model.

## 7. Validation comparison and model selection

**Why we used it:** Select models using validation data rather than test results. Average precision (AP) is the primary ranking metric because the classes are imbalanced; ROC-AUC and thresholded F1 provide additional views.

**Result:** The six-model validation comparison is:

| Model | Type | Training rows | AP | ROC-AUC | F1 |
|---|---|---:|---:|---:|---:|
| HistGradientBoostingClassifier | Supervised | 210,000 | 0.9969 | 0.9993 | 0.9656 |
| Random Forest | Supervised | 200,000 | 0.9957 | 0.9990 | 0.9593 |
| Logistic Regression (SGD) | Supervised | 210,000 | 0.8175 | 0.9818 | 0.9355 |
| PCA reconstruction error (IncrementalPCA) | Anomaly | 195,029 | 0.7782 | 0.9723 | 0.8836 |
| Isolation Forest | Anomaly | 195,029 | 0.5349 | 0.9068 | 0.6801 |
| Local Outlier Factor (LOF) | Anomaly | 50,000 | 0.5041 | 0.8088 | 0.5550 |

**How to interpret it:** The best supervised model by validation AP is HistGradientBoostingClassifier; the best anomaly detector by validation AP is PCA reconstruction error. The F1 values use validation-selected thresholds and are not directly comparable to AP, which measures ranking across thresholds.

**Benefit:** Selection is explicit and uses validation, while keeping anomaly and supervised model comparisons separate.

**Limitation:** The results are specific to this split and subset. Validation results can be optimistic because this same split is used to choose models and thresholds.

## 8. Thresholds, rules, and how the models work together

**Why we used it:** AP ranks scores but does not choose an operating point. Each selected model therefore gets its own best-F1 threshold on validation, and four rule combinations are compared on validation only.

**Result:** The selected models and thresholds are:

- Supervised: **HistGradientBoostingClassifier**, threshold **0.91057**.
- Anomaly: **PCA reconstruction error**, threshold **1.3449 × 10⁻⁸**.

Validation rule results:

| Rule | Precision | Recall | F1 | False-positive rate |
|---|---:|---:|---:|---:|
| Supervised-only | 0.9640 | 0.9672 | **0.9656** | 0.0079 |
| Anomaly-only | 0.8612 | 0.9072 | 0.8836 | 0.0322 |
| OR | 0.8602 | **0.9823** | 0.9172 | 0.0351 |
| AND | **0.9752** | 0.8921 | 0.9318 | **0.0050** |

The chosen rule is **supervised-only**, because it had the highest validation F1. The OR rule catches more attacks but produces more false positives; AND has the highest precision and lowest false-positive rate but misses more attacks.

**How to interpret it:** For each flow, the app calculates both the HGB supervised score and the PCA anomaly score and compares each with its own threshold. The reason is based on which models fire:

- Only supervised fires: **Known-attack pattern**
- Only anomaly fires: **Unusual vs benign**
- Both fire: **Both**
- Neither fires: **Typical**

The final label follows the selected rule. Since the selected rule is supervised-only, the final label is **“Anomalous - review”** when the HGB score reaches its threshold, otherwise **“Typical.”** Thus both model scores and the reason are shown, but an anomaly-only alert does not change the final label under this selected rule.

**Benefit:** Comparing OR and AND makes the precision/recall trade-off visible instead of assuming that combining models must improve performance.

**Limitation:** The rule is selected to maximize validation F1, not to meet a specified operational cost for missed attacks versus false alarms. The choice is specific to this validation split.

## 9. Final test evaluation

**Why we used it:** Evaluate the already-fixed selected models, thresholds, and rule on the later chronological test split. Test results are not used to revise any choice.

**Result:** The selected rule and model-alone test results are:

| Test evaluation | Precision | Recall | F1 | False-positive rate | AP | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Selected rule: supervised-only | 0.9840 | 0.9703 | **0.9771** | 0.0046 | — | — |
| HistGradientBoosting alone | 0.9840 | 0.9703 | **0.9771** | — | 0.9987 | 0.9996 |
| PCA reconstruction error alone | 0.8763 | 0.9281 | 0.9015 | — | 0.8384 | 0.9698 |

**How to interpret it:** The selected rule matches the supervised model alone because it is supervised-only. PCA has useful anomaly ranking performance, but its standalone F1 is lower at its validation-selected threshold.

**Benefit:** The test score is a more honest final check because the notebook evaluates it after fixing the selection decisions.

**Limitation:** One test period and a sampled benchmark are not enough to guarantee performance on future networks. Do not compare or tune repeatedly against test results.

## 10. Explainability and diagnostics

**Why we used it:** Permutation importance and SHAP provide ways to inspect which inputs affect the selected anomaly detector’s score.

**Result:** The leading validation permutation-importance features for PCA reconstruction error include `swin`, `tcprtt`, `synack`, `Dpkts`, `Dload`, and `Sload`.

**How to interpret it:** Permutation importance measures how much the validation AP changes when a feature is disrupted. SHAP shows feature contributions for selected examples. These explanations are for the **anomaly score**, not for the HGB supervised output or the final selected-rule decision.

**Benefit:** Explanations help discuss which flow characteristics influence the detector and inspect individual examples.

**Limitation:** Importance and SHAP are not causal explanations. Correlated features can share or distort importance, and the PCA explanation does not explain the final supervised-only decision.

## 11. Model bundle, app, and demo files

**Why we used it:** Save the selected model pipelines and all required decision metadata together so the Streamlit app can reproduce notebook behavior.

**Result:** The version 2 bundle includes both selected pipelines, both thresholds, the selected rule, the feature schema, benign prototype, and evaluation/importance metadata. The 500-row demo input and its separate answer file were regenerated and schema-validated. The upload validation reported no errors; it warned about unfamiliar categories (which the encoder ignores) and missing feature values (which the saved imputer handles).

**How to interpret it:** The app displays both scores, both thresholds, model names, the selected rule, a reason label, and the final label. Scores are uncalibrated; **“Typical” does not guarantee safety**.

**Benefit:** The bundle keeps training-time preprocessing and selection decisions consistent with app-time scoring.

**Limitation:** The demo is a small example, and the model is only as representative as its training data. Unknown categories and imputed values should be treated as warnings, not proof that an input is safe.

## Short answers for discussion

- **Why use both model types?** The supervised model learns labeled attack patterns; the anomaly detector learns what benign traffic looks like and can surface unusual flows even when its score is not an attack probability.
- **How do they work together here?** Both are scored and used to form a four-way reason. Validation compared supervised-only, anomaly-only, OR, and AND. The selected rule was supervised-only, so the anomaly result informs the displayed reason but does not independently trigger the final alert.
- **Why not report accuracy alone?** Benign and attack counts differ, so accuracy can hide poor detection of the minority attack class. AP, precision, recall, F1, and false-positive rate show more of the trade-off.
- **What is the main benefit?** The run compares six models with bounded memory, separates validation-based choices from one-time test evaluation, and packages reproducible scoring for the app.
- **What is the main limitation?** This is a sampled, dataset-specific evaluation; model scores and thresholds do not guarantee safety or generalization to real traffic.
