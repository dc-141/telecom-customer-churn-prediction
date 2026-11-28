"""Create the three-stage notebook workflow from the maintained project notebook."""

from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks" / "customer_churn_prediction.ipynb"
OUT = ROOT / "notebooks"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(True)}


def notebook(title, cells):
    return {
        "cells": [md(f"# {title}\n\nGenerated from the shared project workflow. Run notebooks in numeric order.")] + cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.x"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    source = json.loads(SOURCE.read_text())
    cells = source["cells"]

    # Shared setup/data/feature cells from the maintained notebook.
    setup = cells[1]
    audit_heading, audit_code = cells[2], cells[3]
    eda_heading, eda_code = cells[4], cells[5]
    prep_heading, prep_code = cells[6], cells[7]
    train_heading, train_code = cells[8], cells[9]

    save_bundle = code("""# Persist trained pipelines and metadata for the test notebook.
import joblib
MODEL_BUNDLE_PATH = ARTIFACT_DIR / 'model_bundle.joblib'
joblib.dump({
    'pipelines': pipelines,
    'feature_columns': X.columns.tolist(),
    'numeric_features': numeric_features,
    'categorical_features': categorical_features,
}, MODEL_BUNDLE_PATH)
print(f'Saved trained model bundle to {MODEL_BUNDLE_PATH}')
""")

    test_code = code("""# Load the trained model bundle and generate held-out predictions.
import joblib
MODEL_BUNDLE_PATH = ARTIFACT_DIR / 'model_bundle.joblib'
if not MODEL_BUNDLE_PATH.exists():
    raise FileNotFoundError('Run 01_train_models.ipynb first so model_bundle.joblib exists.')
bundle = joblib.load(MODEL_BUNDLE_PATH)
pipelines = bundle['pipelines']

def make_prediction_frame(X_part, y_part, ids, split_name):
    result = pd.DataFrame({'customer_id': ids.to_numpy(), 'actual_churn': y_part.to_numpy(), 'split': split_name})
    for name, pipe in pipelines.items():
        safe = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        result[f'probability__{safe}'] = pipe.predict_proba(X_part)[:, 1]
        result[f'default_prediction__{safe}'] = pipe.predict(X_part)
    return result

validation_predictions = make_prediction_frame(X_val, y_val, model_df.iloc[val_idx]['customer_id'], 'validation')
test_predictions = make_prediction_frame(X_test, y_test, model_df.iloc[test_idx]['customer_id'], 'test')
validation_predictions.to_csv(ARTIFACT_DIR / 'validation_predictions.csv', index=False)
test_predictions.to_csv(ARTIFACT_DIR / 'test_predictions.csv', index=False)
test_features = X_test.copy()
test_features.insert(0, 'customer_id', model_df.iloc[test_idx]['customer_id'].to_numpy())
test_features.to_csv(ARTIFACT_DIR / 'test_features.csv', index=False)
model_df.to_csv(ARTIFACT_DIR / 'scoring_customers_input.csv', index=False)
print(f'Saved validation predictions: {len(validation_predictions):,} rows')
print(f'Saved test predictions: {len(test_predictions):,} rows')
""")

    eval_code = code("""# Evaluate predictions without retraining any model.
from pathlib import Path
import pandas as pd
PROJECT_ROOT = Path.cwd().resolve().parent if Path.cwd().name == 'notebooks' else Path.cwd().resolve()
ARTIFACT_DIR = PROJECT_ROOT / 'artifacts'
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, classification_report, brier_score_loss
from sklearn.calibration import calibration_curve

validation_predictions = pd.read_csv(ARTIFACT_DIR / 'validation_predictions.csv')
test_predictions = pd.read_csv(ARTIFACT_DIR / 'test_predictions.csv')
probability_columns = [c for c in test_predictions.columns if c.startswith('probability__')]
models_to_evaluate = [c.replace('probability__', '') for c in probability_columns]
metrics = []
thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
threshold_rows = []

for safe in models_to_evaluate:
    prob_col = f'probability__{safe}'
    y_val = validation_predictions['actual_churn']
    y_test = test_predictions['actual_churn']
    val_prob = validation_predictions[prob_col]
    test_prob = test_predictions[prob_col]
    default_pred = (test_prob >= 0.50).astype(int)
    metrics.append({'model': safe, 'roc_auc': roc_auc_score(y_test, test_prob), 'pr_auc': average_precision_score(y_test, test_prob), 'accuracy': accuracy_score(y_test, default_pred), 'precision': precision_score(y_test, default_pred, zero_division=0), 'recall': recall_score(y_test, default_pred, zero_division=0), 'f1': f1_score(y_test, default_pred, zero_division=0)})
    for threshold in thresholds:
        val_pred = (val_prob >= threshold).astype(int)
        threshold_rows.append({'model': safe, 'threshold': threshold, 'precision': precision_score(y_val, val_pred, zero_division=0), 'recall': recall_score(y_val, val_pred, zero_division=0), 'f1': f1_score(y_val, val_pred, zero_division=0), 'accuracy': accuracy_score(y_val, val_pred), 'dataset': 'validation'})

metrics_df = pd.DataFrame(metrics).sort_values(['roc_auc', 'pr_auc'], ascending=False).reset_index(drop=True)
best_name = metrics_df.iloc[0]['model']
threshold_df = pd.DataFrame(threshold_rows)
best_threshold = threshold_df[threshold_df['model'] == best_name].sort_values(['f1', 'recall'], ascending=False).iloc[0]['threshold']
best_test_prob = test_predictions[f'probability__{best_name}']
best_test_pred = (best_test_prob >= best_threshold).astype(int)
selected_test_metrics = pd.DataFrame([{'model': best_name, 'threshold': best_threshold, 'dataset': 'test', 'precision': precision_score(y_test, best_test_pred, zero_division=0), 'recall': recall_score(y_test, best_test_pred, zero_division=0), 'f1': f1_score(y_test, best_test_pred, zero_division=0), 'accuracy': accuracy_score(y_test, best_test_pred)}])
threshold_df = pd.concat([threshold_df, selected_test_metrics], ignore_index=True)
metrics_df.to_csv(ARTIFACT_DIR / 'model_metrics.csv', index=False)
threshold_df.to_csv(ARTIFACT_DIR / 'threshold_metrics.csv', index=False)
display(metrics_df.round(4))
display(selected_test_metrics.round(4))
print(f'Best model by ROC-AUC: {best_name}; validation-selected threshold: {best_threshold:.2f}')

prob_true, prob_pred = calibration_curve(y_test, best_test_prob, n_bins=10, strategy='quantile')
calibration_df = pd.DataFrame({'mean_predicted_probability': prob_pred, 'observed_churn_rate': prob_true})
calibration_df['brier_score'] = brier_score_loss(y_test, best_test_prob)
calibration_df.to_csv(ARTIFACT_DIR / 'calibration_metrics.csv', index=False)

lift_frame = pd.DataFrame({'probability': best_test_prob, 'actual_churn': y_test.to_numpy()})
lift_frame['risk_decile'] = pd.qcut(lift_frame['probability'], q=10, labels=False, duplicates='drop') + 1
lift_df = lift_frame.groupby('risk_decile', observed=True).agg(customers=('actual_churn','size'), churners=('actual_churn','sum'), observed_churn_rate=('actual_churn','mean'), mean_predicted_probability=('probability','mean')).reset_index().sort_values('risk_decile', ascending=False)
lift_df['lift_vs_test_average'] = lift_df['observed_churn_rate'] / y_test.mean()
lift_df.to_csv(ARTIFACT_DIR / 'lift_by_decile.csv', index=False)
""")

    eval_extra = code("""# Feature importance, customer scoring, LLM guidance, and final takeaways.
import os, json
import joblib
from sklearn.inspection import permutation_importance

bundle = joblib.load(ARTIFACT_DIR / 'model_bundle.joblib')
pipelines = bundle['pipelines']
pipeline_by_safe_name = {name.lower().replace(' ', '_').replace('(', '').replace(')', ''): name for name in pipelines}
best_pipeline = pipelines[pipeline_by_safe_name[best_name]]

test_features = pd.read_csv(ARTIFACT_DIR / 'test_features.csv')
test_X = test_features.drop(columns=['customer_id'])
perm = permutation_importance(best_pipeline, test_X, y_test, scoring='roc_auc', n_repeats=3, random_state=42, n_jobs=-1)
importance_df = pd.DataFrame({'feature': test_X.columns, 'importance_mean': perm.importances_mean, 'importance_std': perm.importances_std}).sort_values('importance_mean', ascending=False)
importance_df.to_csv(ARTIFACT_DIR / 'feature_importance.csv', index=False)
display(importance_df.head(20).round(4))

score_df = pd.read_csv(ARTIFACT_DIR / 'scoring_customers_input.csv', low_memory=False)
score_X = score_df.drop(columns=['churn', 'customer_id', 'signup_date'])
score_df['churn_probability'] = best_pipeline.predict_proba(score_X)[:, 1]
score_df['predicted_churn'] = (score_df['churn_probability'] >= best_threshold).astype(int)
score_df['risk_band'] = pd.cut(score_df['churn_probability'], bins=[-0.01, 0.30, 0.60, 1.0], labels=['Low', 'Medium', 'High'])
score_df.to_csv(ARTIFACT_DIR / 'scored_customers.csv', index=False)

LLM_MAX_ROWS = 100
GUIDANCE_PROVIDER = os.getenv('GUIDANCE_PROVIDER', 'none').lower()
GUIDANCE_MODEL = os.getenv('GUIDANCE_MODEL', 'gpt-4o-mini')

def deterministic_guidance(row):
    signals = []
    if row.get('contract') == 'month_to_month': signals.append('a month-to-month contract')
    if row.get('tenure', 0) <= 6: signals.append('short tenure')
    if row.get('num_complaints', 0) >= 2: signals.append('recent complaints')
    if row.get('num_service_calls', 0) >= 3: signals.append('multiple service calls')
    if row.get('late_payments', 0) >= 1: signals.append('late payments')
    if row.get('customer_satisfaction', 10) <= 5: signals.append('low satisfaction')
    signal_text = ', '.join(signals[:3]) if signals else 'the overall customer profile and engagement pattern'
    action = 'Assign a retention specialist to review the account and offer a tailored service check-in.'
    if row.get('contract') == 'month_to_month': action = 'Offer a transparent annual-contract benefit and confirm service needs before proposing it.'
    if row.get('num_complaints', 0) >= 2 or row.get('customer_satisfaction', 10) <= 5: action = 'Escalate service recovery, resolve open issues, and schedule a follow-up after resolution.'
    return f"Predicted churn risk is {row['churn_probability']:.0%}, driven mainly by {signal_text}.", action, 'deterministic_fallback'

def llm_guidance(row):
    if GUIDANCE_PROVIDER == 'none': return deterministic_guidance(row)
    try:
        fields = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items() if k not in ['customer_id', 'signup_date', 'churn']}
        system_prompt = '''You are a senior CRM analytics and customer-retention analyst.
Use only supplied fields. Treat probability as a prioritization signal, not certainty. Mention at most two observed signals. Recommend one respectful action. Do not infer protected traits. Return only JSON with exactly {"explanation": string, "next_action": string}; each value must be one sentence under 35 words.'''
        user_prompt = 'Customer record (synthetic/non-PII fields):\\n' + json.dumps(fields, default=str, sort_keys=True)
        if GUIDANCE_PROVIDER == 'openai' and os.getenv('OPENAI_API_KEY'):
            from openai import OpenAI
            response = OpenAI().responses.create(model=GUIDANCE_MODEL, instructions=system_prompt, input=user_prompt, max_output_tokens=180)
            output_text, status = response.output_text, f'openai:{GUIDANCE_MODEL}'
        elif GUIDANCE_PROVIDER == 'anthropic' and os.getenv('ANTHROPIC_API_KEY'):
            from anthropic import Anthropic
            response = Anthropic().messages.create(model=GUIDANCE_MODEL, system=system_prompt, messages=[{'role': 'user', 'content': user_prompt}], max_tokens=180)
            output_text, status = response.content[0].text, f'anthropic:{GUIDANCE_MODEL}'
        else:
            return deterministic_guidance(row)
        parsed = json.loads(output_text)
        return parsed['explanation'], parsed['next_action'], status
    except Exception:
        return deterministic_guidance(row)

guidance = []
for i, (_, row) in enumerate(score_df.iterrows()):
    guidance.append(llm_guidance(row) if i < LLM_MAX_ROWS else deterministic_guidance(row))
score_df[['churn_explanation', 'recommended_next_action', 'llm_status']] = pd.DataFrame(guidance, index=score_df.index)
score_df.to_csv(ARTIFACT_DIR / 'scored_customers_with_llm_guidance.csv', index=False)
print(f'Scored {len(score_df):,} customers with {LLM_MAX_ROWS} maximum LLM-guidance rows.')
print(f'Final selected model: {best_name}; threshold: {best_threshold:.2f}')
""")

    train_explanation = md("""## How to read this notebook

This notebook is the **training stage**. It reads the source data, audits quality, creates modeling features, creates a controlled 500,000-row sample with approximately 23% churn, splits customers into train/validation/test groups, fits preprocessing and models, and saves the trained pipelines.

The code cells are deliberately separated from these explanations. In general, imports make libraries available; `Path` builds portable file paths; configuration constants make the experiment reproducible; pandas loads and transforms tables; and scikit-learn pipelines keep preprocessing attached to each model.

Important design choices:

- The target is `churn`. It is separated from the predictors so the model cannot use the answer as an input.
- Synthetic behavioral columns are merged by `customer_id`. They are demonstrations of useful feature shapes, not real observed history.
- The 500,000-row modeling sample is constructed with 23% churn to make the experiment representative of the requested business scenario.
- A group split is used by `customer_id`, so repeated rows for one customer cannot leak across train, validation, and test.
- Imputation, one-hot encoding, and scaling are fitted inside each training pipeline. Therefore validation and test rows are transformed using training-fitted rules only.
- The models output probabilities. The final churn decision threshold is selected later on validation data; the test set is reserved for the final unbiased estimate.
""")
    audit_explanation = md("""### Data audit and EDA: what the next cells do

The audit cells inspect row/column counts, data types, missing values, duplicate IDs, target values, and basic distributions. The EDA charts help answer: what does the population look like, how common is churn, and which categories or numeric variables differ by churn status?

These checks are diagnostic, not model training. They help identify invalid values, imbalance, leakage risks, and promising business questions before fitting models.
""")
    prep_explanation = md("""### Feature engineering and splitting: what the next cells do

Feature engineering converts raw fields into model-ready signals. Date parts such as signup year/month and lifecycle measures such as days since signup make time effects usable by a model. Ratios, groups, and behavioral proxies provide nonlinear lifecycle context.

The code then samples the requested population and uses `train_test_split`-style group logic with fixed `random_state=42`. The split proportions are approximately 60% train, 20% validation, and 20% test. `stratify`-like balancing preserves the churn proportion where possible.

`ColumnTransformer` applies numeric imputation/scaling to numeric columns and most-frequent imputation plus one-hot encoding to categorical columns. `class_weight` gives positive churn cases more influence during fitting; it does not change the test data.
""")
    train_explanation_2 = md("""### Model training: what the next cells do

Four complementary models are trained: balanced Logistic Regression for an interpretable linear baseline, balanced Random Forest for nonlinear interactions, Histogram Gradient Boosting for sequential tree-based learning, and a tuned Decision Tree for a readable rule structure.

Each model is wrapped in a pipeline. Calling `fit(X_train, y_train)` first learns preprocessing from training data and then learns model parameters. `predict_proba(X)` returns the estimated probability of churn; `predict(X)` applies the model's default 0.50 cutoff. The tuned tree uses randomized cross-validation, with ROC-AUC as the selection score, to search depth, leaf size, split size, and feature sampling.

The bundle saved at the end contains the fitted pipelines and feature metadata. This makes the test and evaluation notebooks reusable without retraining.
""")
    test_explanation = md("""## How to read this notebook

This notebook is the **testing/scoring stage**. It rebuilds the same feature table and deterministic customer split used during training, loads `model_bundle.joblib`, and generates predictions without calling `.fit()`.

`predict_proba(X)[:, 1]` selects the probability of class 1, which is the churn probability. Both probabilities and default 0.50 predictions are saved for validation and test rows. The test features are also saved for permutation importance, while the full modeling table becomes the input for customer-level scoring.

Keeping this stage separate makes the workflow auditable: training creates the model, testing produces held-out predictions, and evaluation decides how good those predictions are.
""")
    eval_explanation = md("""## How to read this notebook

This notebook is the **evaluation and decision stage**. It does not retrain models. It reads prediction files produced by the testing notebook, calculates ranking and classification metrics, selects a threshold on validation data, evaluates that choice once on the test data, and produces operational outputs.

Metric interpretation:

- ROC-AUC measures how well the model ranks churners above non-churners across all cutoffs.
- PR-AUC focuses on the positive churn class and is especially informative when churn is not the majority class.
- Precision answers “of contacted customers, how many churned?”; recall answers “of churners, how many did we find?”; F1 balances both.
- Accuracy is included for completeness but is not the primary objective because a model can look accurate by predicting the majority class.

Thresholds from 0.05 through 0.50 are compared on validation data. The current rule chooses the threshold with the best validation F1, breaking ties toward recall. This avoids tuning on the final test set. In a real business deployment, the rule can instead target an outreach capacity, minimum recall, or minimum precision.
""")
    importance_explanation = md("""### Feature importance, scoring, and guidance

Permutation importance measures how much ROC-AUC falls when one input column is randomly shuffled. A larger positive mean means the selected model relied more on that feature in this test sample; it is not proof of causation.

Customer scoring applies the already-fitted best pipeline to each customer, writes a churn probability, applies the validation-selected threshold, and assigns a low/medium/high risk band. The LLM is not used to predict churn: the predictive model makes the probability and classification. The optional LLM only converts the already-calculated result and supplied fields into plain-English explanation and a suggested next action.

`LLM_MAX_ROWS = 100` is a hard safety limit. Rows after the first 100 always use the deterministic fallback, and the fallback is also used when no provider, API key, package, or valid JSON response is available.
""")

    train_cells = [md("## Part 1 — Train models"), train_explanation, setup, audit_heading, audit_explanation, audit_code, eda_heading, eda_code, prep_heading, prep_explanation, prep_code, train_heading, train_explanation_2, train_code, save_bundle]
    test_cells = [md("## Part 2 — Test models"), test_explanation, setup, audit_heading, audit_code, prep_heading, prep_code, test_code]
    eval_cells = [md("## Part 3 — Evaluate models"), eval_explanation, eval_code, md("## Feature importance and customer guidance"), importance_explanation, eval_extra, md("## Final takeaways\n\nThe selected model is a prioritization system, not proof of churn or causal evidence. Review threshold economics, synthetic-feature limitations, fairness, and the need for real event-history data before production use.")]

    (OUT / '01_train_models.ipynb').write_text(json.dumps(notebook('Customer Churn — Train Models', train_cells), indent=1))
    (OUT / '02_test_models.ipynb').write_text(json.dumps(notebook('Customer Churn — Test Models', test_cells), indent=1))
    (OUT / '03_evaluate_models.ipynb').write_text(json.dumps(notebook('Customer Churn — Evaluate Models', eval_cells), indent=1))
    print('Created 01_train_models.ipynb, 02_test_models.ipynb, and 03_evaluate_models.ipynb')


if __name__ == '__main__':
    main()
