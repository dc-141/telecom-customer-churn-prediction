# Customer Churn Prediction

Course project for the IIM Lucknow programme. The project predicts whether a customer will churn and adds plain-English retention guidance for each scored customer.

## Project structure

```text
customer-churn-prediction/
├── data/                         # Place the CSV here (not committed)
├── notebooks/
│   └── customer_churn_prediction.ipynb
├── artifacts/                    # Created by the notebook
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset

The notebook expects `data/customer_churn_1M.csv`. The supplied file contains one million customers, 31 input columns, and the binary target `churn`. The customer identifier is retained for reporting but excluded from modeling. `signup_date` is converted into useful calendar features and then excluded as a raw timestamp.

The project dataset is the [Kaggle Customer Churn Prediction Dataset](https://www.kaggle.com/datasets/isandeep06/customer-churn-prediction-dataset-1m/data).

## Run instructions

1. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
   pip install -r requirements.txt
   ```

2. Copy the CSV to `data/customer_churn_1M.csv`, or update `DATA_PATH` in the first code cell.
3. Launch Jupyter and run the three notebooks in order:

   ```bash
   jupyter lab
   ```

   - `notebooks/01_train_models.ipynb`
   - `notebooks/02_test_models.ipynb`
   - `notebooks/03_evaluate_models.ipynb`

The notebooks are intentionally separated into a train/test/evaluate workflow:

1. `01_train_models.ipynb` loads and audits the data, performs EDA and feature engineering, creates the deterministic train/validation/test partitions, trains the retained models, and saves `artifacts/model_bundle.joblib`.
2. `02_test_models.ipynb` loads the saved bundle, recreates the deterministic partitions, generates held-out validation/test predictions, and saves `artifacts/validation_predictions.csv` and `artifacts/test_predictions.csv`. It does not retrain models or calculate final metrics.
3. `03_evaluate_models.ipynb` loads the prediction CSVs and calculates model metrics, validation-selected thresholds, calibration, lift, permutation feature importance, customer scores, LLM/fallback guidance, and final takeaways without retraining. It writes the evaluation, scoring, and guidance artifacts.

The original combined notebook remains available at `notebooks/customer_churn_prediction.ipynb` as a reference, but the three numbered notebooks are the recommended project workflow.

The notebook profiles the complete one-million-row source for EDA, then builds a 500,000-row modeling frame by sampling 385,000 non-churners and 115,000 churners, giving the modeling frame a 23% churn rate. Because the source has only about 9.92% churn, churners are oversampled with replacement. A customer-group split prevents duplicated customer IDs from crossing the train/test boundary. This rebalanced modeling frame is a modeling experiment and should not be confused with the original population prevalence.

## Methodology

### EDA

The notebook checks shape, data types, missingness, duplicate IDs, target balance, numerical distributions, categorical churn rates, and relationships between churn and contract, tenure, charges, complaints, service calls, and satisfaction. It also checks for target leakage and high-cardinality identifiers before modeling.

### Features

Included features cover customer profile, account tenure, contract and payment behavior, service adoption, satisfaction, complaints, service calls, late payments, usage, interaction recency, and credit score. `customer_id` is never used as a predictor. `signup_date` is transformed into signup year/month/weekday and `days_since_signup` relative to the latest observed signup date.

The notebook also uses these additional engineered features:

- `charge_efficiency`: total charges divided by expected charges from monthly charges multiplied by tenure; this highlights unusually low or high realized billing relative to account age.
- `month_to_month_early`: flag for customers on a month-to-month contract with tenure of 12 months or less.
- `tenure_group`: categorical tenure bands of 0–6, 7–12, 13–24, 25–48, and 49–72 months.
- `age_group`: categorical age bands of 18–25, 26–35, 36–50, 51–65, and 66+.

Because this CSV is a customer snapshot rather than an event-level history table, the notebook cannot calculate true recent-versus-historical trends, unresolved-ticket age, contract renewal events, or service downgrade events. It adds transparent proxies instead:

- `usage_per_tenure_month`
- `charge_change_proxy`
- `service_call_intensity`
- `complaint_intensity`
- `unresolved_complaint_proxy`
- `months_to_contract_end_proxy`
- `estimated_annual_value`
- `interaction_frequency_proxy`

These are explicitly labeled proxies and should be replaced with real time-windowed features when event-level login, billing, ticket, and service-history data become available.

The current notebook run loads `data/synthetic_behavioral_features.csv` and left-joins it to the source data by `customer_id` before feature selection. This produces a second, synthetic-enrichment experiment without changing the original source CSV or its `churn` target. Set `USE_SYNTHETIC_BEHAVIORAL_FEATURES = False` in the notebook configuration to reproduce the original-feature run. Any metric change from this experiment must be treated as exploratory because the added behavioral values are simulated rather than observed.

These features are created before the train/test split, but their imputers, encoders, and scaling are fitted only on training data through the modeling pipeline. This prevents preprocessing leakage while allowing the models to capture non-linear lifecycle effects.

### Models

The notebook trains and compares these classifiers:

1. **Logistic Regression** – a transparent, strong baseline that produces calibrated-ish probabilities and interpretable directionality.
2. **Random Forest** – captures non-linear effects and feature interactions with relatively little preprocessing.
3. **Histogram Gradient Boosting** – a powerful boosting model for non-linear patterns; it uses a dense one-hot encoded matrix in this notebook.
4. **Decision Tree (tuned)** – a human-readable non-linear model. It uses `class_weight='balanced'` and randomized cross-validated search over criterion, splitter, depth, minimum split size, minimum leaf size, and maximum features. The search uses a stratified 100,000-row subset of the training data to control runtime, then refits the best configuration.

### Notebook execution parts

The notebook is organized into three explicit execution parts:

1. **Part 1 — Train models:** prepares the features, fits the core and tuned models, and reports tuned hyperparameters.
2. **Part 2 — Test models:** generates held-out predictions and churn probabilities on the test partition without calculating metrics.
3. **Part 3 — Evaluate models:** calculates ROC-AUC, PR-AUC, accuracy, precision, recall, F1, confusion matrices, validation-selected thresholds, calibration, lift, and permutation importance.

This separation makes it easier to rerun evaluation or inspect test predictions after training, while restarting the kernel and running Part 1 still retrains the models.


The preprocessing pipeline imputes missing numeric values with the median, imputes categorical values with the most frequent category, scales numeric inputs for logistic regression, and one-hot encodes categorical inputs. The same fitted preprocessing logic is used for train and test data to prevent leakage.

### Evaluation and model selection

The stratified hold-out test set is evaluated with ROC-AUC, PR-AUC, accuracy, precision, recall, F1, and the confusion matrix. ROC-AUC and PR-AUC are the primary selection metrics because churn models should rank risk well and performance can be sensitive to class imbalance. The final selection also considers recall at the default threshold and interpretability/operational cost. The notebook prints a recommendation based on the measured results rather than hard-coding a winner.

#### Latest measured results

After adding the engineered features and rebalancing the modeling frame, the notebook was rerun with 500,000 modeling rows at 23% churn and an 80/20 customer-group hold-out split:

| Model | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6896 | 0.4020 | 0.6313 | 0.3434 | 0.6484 | 0.4490 |
| Histogram Gradient Boosting | 0.6889 | 0.4007 | 0.7735 | 0.5827 | 0.0780 | 0.1376 |
| Random Forest | 0.6757 | 0.3867 | 0.7716 | 0.5907 | 0.0458 | 0.0850 |
| Decision Tree (tuned) | 0.6690 | 0.3619 | 0.5751 | 0.3149 | 0.7098 | 0.4363 |

Logistic Regression is the current recommended model by ROC-AUC, PR-AUC, and F1. The final production choice should consider calibration, threshold performance, interpretability, and operating cost.

#### Impact of adding synthetic behavioral features

The previous retained-model run used the original customer snapshot plus engineered features. The current run additionally joins 19 synthetic behavioral fields. The comparison is:

| Model | ROC-AUC before | ROC-AUC after | Change | PR-AUC before | PR-AUC after | Change |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6896 | 0.6896 | +0.0000 | 0.4021 | 0.4020 | -0.0002 |
| Histogram Gradient Boosting | 0.6894 | 0.6889 | -0.0005 | 0.4017 | 0.4007 | -0.0010 |
| Random Forest | 0.6765 | 0.6757 | -0.0008 | 0.3886 | 0.3867 | -0.0018 |
| Decision Tree (tuned) | 0.6700 | 0.6690 | -0.0010 | 0.3665 | 0.3619 | -0.0046 |

The synthetic features did not improve ranking performance. Logistic Regression was essentially unchanged, while the tree models declined slightly. This is expected because the synthetic fields are generated from existing snapshot variables rather than adding genuinely new customer history. The synthetic table is useful for pipeline and experimentation demonstrations, but real event-level history is needed for a trustworthy behavioral lift.

#### Impact of the additional features and rebalanced modeling frame

The earlier 250,000-row experiment used the original approximately 9.92% churn prevalence. The current experiment changes two things at once: it adds engineered features and constructs a 500,000-row modeling frame with 23% churn using controlled oversampling. Therefore, the old and new metric tables are not a pure feature-only A/B test and should not be interpreted as a causal improvement from feature engineering alone.

The rebalanced frame substantially raises PR-AUC values because PR-AUC depends on positive-class prevalence. The new PR-AUC baseline is approximately 0.23, not the original 0.099. The main purpose of the rebalancing is to make minority-class learning and threshold analysis more visible; it is not a guarantee of higher accuracy. In fact, accuracy is lower than the earlier 90% figures because a 23% churn frame makes majority-class prediction less dominant and the models are evaluated on a more balanced decision problem.

The correct production validation should report performance on an untouched test set with the real-world approximately 9.92% churn prevalence. The 23% experiment is useful for course-project modeling and threshold exploration, but business deployment should also include a natural-prevalence hold-out evaluation.

The current test split is still the 23% rebalanced frame; this is explicitly documented so the metrics are not mistaken for natural-population estimates. A final production experiment should train on the rebalanced training partition but evaluate on a separately held-out natural-prevalence test partition.

### Why accuracy is not the primary metric

In the untouched source, about 9.92% of customers churn and 90.08% do not churn. In the current modeling frame, churn is intentionally increased to 23%. Both are imbalanced, although the majority-class baseline is approximately 90.08% in the source and 77% in the rebalanced frame. A model that predicts every customer as non-churn would achieve those baseline accuracies while finding zero churners. That would look good numerically but would be useless for a retention team.

For this reason, accuracy is reported for completeness but is not used as the main selection criterion. The project prioritizes whether the model ranks likely churners ahead of unlikely churners and whether it can identify the minority churn class.

### Why ROC-AUC is useful

ROC-AUC measures how well the model separates churners from non-churners across all possible probability thresholds. It can be interpreted as the probability that a randomly selected churner receives a higher risk score than a randomly selected non-churner.

- `0.50` means performance is approximately random.
- Higher values mean better ranking separation.
- It does not depend on choosing one arbitrary threshold such as 0.50.

ROC-AUC is appropriate here because the business will usually rank customers by churn risk and then decide how many customers the retention team can contact. In this project, Logistic Regression had the highest ROC-AUC and was selected on that basis.

### Why PR-AUC is also important

Precision-Recall AUC focuses on the positive class: customers who churn. It is often more informative than ROC-AUC when the positive class is rare. It answers the practical question: as the business contacts more high-risk customers, how well does the model maintain precision and recall for actual churners?

PR-AUC should be interpreted against the positive-class prevalence baseline: approximately 0.099 for the untouched source and approximately 0.23 for the current rebalanced modeling frame. The retained models achieved PR-AUC values around 0.367–0.402, above the rebalanced baseline but still leaving room for improvement.

### Precision, recall, and F1 for retention

- **Recall**: Of all customers who actually churned, the percentage identified by the model. Higher recall means fewer missed churners, which is valuable when missed churn is expensive.
- **Precision**: Of all customers flagged as likely to churn, the percentage who actually churned. Higher precision means less wasted outreach.
- **F1-score**: The harmonic mean of precision and recall. It is useful when both false positives and false negatives matter.
- **Confusion matrix**: Shows true negatives, false positives, false negatives, and true positives so the business can understand the actual types of mistakes.

There is a business trade-off: increasing recall usually requires contacting more customers and may reduce precision. The default 0.50 threshold is only a demonstration threshold. A production threshold should be chosen using customer lifetime value, outreach cost, retention-offer cost, and the cost of missing a likely churner.

### Model-selection conclusion

The notebook selects the model using ROC-AUC, with PR-AUC as a supporting ranking metric and recall/interpretability as operational checks. This is more appropriate than selecting the highest accuracy because the dataset is imbalanced. The final decision remains subject to a threshold and cost analysis with the business team; model scores are prioritization signals, not certainty or causal explanations.

### Threshold analysis

The notebook evaluates decision thresholds from `0.05` through `0.50` for every model. This separates two decisions that are often confused:

1. **Model quality:** how well the model ranks churners, measured primarily with ROC-AUC and PR-AUC.
2. **Operating policy:** how many customers are flagged, measured with precision, recall, F1, and outreach volume at a chosen threshold.

In this run, the selected demonstration threshold for Logistic Regression is `0.30`, selected using validation-set F1. On the rebalanced test partition it gives precision `0.2603`, recall `0.9415`, and F1 `0.4079`. In production, this threshold should be selected on a validation set or through cross-validation, then frozen before final test evaluation. The business may instead choose a threshold based on a fixed outreach capacity, such as contacting the top 15% highest-risk customers. Threshold results are saved to `artifacts/threshold_metrics.csv`.

### Calibration and lift analysis

The notebook saves `calibration_metrics.csv`, `calibration_curve.png`, and `lift_by_decile.csv`. In the current run, the best model’s Brier score was approximately `0.2201`. The highest-risk decile had an observed churn rate of approximately `49.1%`, versus approximately `23.2%` across the test frame, giving about `2.12x` lift. Lift is often more useful to a retention team than accuracy because it describes how concentrated churn is among the prioritized customers.

### LLM enrichment

After prediction, the notebook adds:

- `churn_explanation`: a plain-English explanation using the customer inputs and predicted risk;
- `recommended_next_action`: a practical retention action;
- `llm_status`: whether the value came from the OpenAI API or the deterministic fallback.

If `OPENAI_API_KEY` is present, the notebook calls the OpenAI Responses API for a hard-coded maximum of **100 customers** (`LLM_MAX_ROWS = 100`) to control token usage and cost. All remaining customers use the deterministic fallback. If no key is present, it still produces auditable, rule-based explanations so the project runs end-to-end without credentials. Never send personally identifiable information to an external model; this dataset contains a synthetic customer ID only.

### LLM provider/model selection

The configuration cell exposes one provider and model choice for the 100-customer guidance batch:

```python
GUIDANCE_PROVIDER = "openai"       # "openai", "anthropic", or "none"
GUIDANCE_MODEL = "gpt-4o-mini"
```

Available example choices in the notebook are:

- OpenAI: `gpt-4o-mini`, `gpt-4o`, `gpt-4.1-mini`
- Claude: `claude-3-5-haiku-latest`, `claude-3-5-sonnet-latest`, `claude-3-opus-latest`

Set `OPENAI_API_KEY` for OpenAI or `ANTHROPIC_API_KEY` for Claude. Provider model names can change over time; update the model list/configuration to match the models enabled for your account. If the selected provider key is missing or a request fails, the row uses the deterministic fallback and is marked in `llm_status`.

## Outputs

The notebook writes these files to `artifacts/`:

- `model_bundle.joblib`
- `validation_predictions.csv`
- `test_predictions.csv`
- `test_features.csv`
- `scoring_customers_input.csv`
- `model_metrics.csv`
- `threshold_metrics.csv`
- `calibration_metrics.csv`
- `lift_by_decile.csv`
- `feature_importance.csv`
- `scored_customers.csv`
- `scored_customers_with_llm_guidance.csv`
- `model_comparison.png`
- `churn_distribution.png`

## Business interpretation

The model is a prioritization system, not proof that a customer will churn or that a particular intervention caused retention. The business should choose an operating threshold using the cost of outreach, expected customer value, and the cost of missed churn. All retention actions should be reviewed for fairness and compliance before production use.

### Why an LLM is not used for primary churn prediction

The primary churn prediction remains a supervised tabular ML task. The structured models are trained against the known `churn` label, evaluated reproducibly on a hold-out test set, and produce probabilities that can be thresholded and monitored. An LLM is not used as the primary churn classifier because it would be more expensive at scale, less deterministic, harder to calibrate, sensitive to prompt/model-version changes, and not directly optimized for this binary labeled dataset. LLMs are used after prediction for concise explanations and recommended next actions, with a hard maximum of 100 API-guided customers and a deterministic fallback for the rest.
