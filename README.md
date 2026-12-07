# AEGIS-MRM v2.0
Independent synthetic AI decision-risk benchmark. Not affiliated with a bank, client, TikTok or security vendor. No real customer data, actual videos, proprietary outputs or production access.

## Run
Python 3.11+; `pip install -r requirements.txt`; `python src/run.py`; `python -m unittest discover -s tests`; `python src/report.py`. The checked-in CSVs and model binaries are generated outputs. Load joblib files only from trusted sources. To reproduce, train from source instead.

## Method
75,000 development records (fraud 50k, DLP 10k, recommendation 15k) and 15,000 independently seeded shifted records. Ordered 60/20/20 splits emulate prospective evaluation; timestamps/customer identities are not simulated, so this is not a genuine temporal or customer-disjoint validation. Labels sampled from noisy logistic functions of latent features, then missingness applied. Labels are never inference features. This favours logistic regression by construction and cannot establish real-world predictive utility. Synthetic subgroup labels are random and do not represent protected traits. No actual text, video, sensitive information or policy annotations.

Two models per domain fit on training only. Select by validation average precision (AP, reported as pr_auc, not trapezoidal PR area). Choose threshold on validation using illustrative costs and constraints (recall >=65%, alert rate <=25%). If infeasible, output minimum-cost diagnostic threshold only; never approve it. Holdout is not used for selection. Fixed rules are illustrative, not tuned operational baselines; nonselected classifiers evaluated at 0.5, so compare AP rather than threshold metrics. Costs are arbitrary units, not currency or observed losses. The recommendation classifier predicts synthetic risk indicators; it is not a ranking model or content moderation system.

## Outputs
`data/`: input records and dictionary. `reports/`: metrics, validation grid, subgroup rates, calibration, 200-resample percentile intervals, drift, feature importance, feature-missing stress, data quality and 60 error case sensitivity checks. `models/`: three selected fitted classifiers. `governance/`: proposed model inventory, controls, committee decision and review workflow. `dashboard.html`: static report. Sensitivity checks replace one feature with training median; they are not causal explanations, actual appeals or human adjudications. Permutation importance is global; no SHAP claims. Bootstrap intervals are conditional on fixed models and threshold, not full training uncertainty. Stress labels generated from changed mechanisms; PSI compares score distributions only. No fairness certification, regulatory compliance assertion, deployment or independent second-line sign-off.

## Decision
All three models remain NOT APPROVED for production. DLP misses validation constraints; fraud misses recall on holdout; recommendation exceeds alert capacity on holdout. Stress testing further increases alert burden. Improve data realism, use authorised independently labelled outcomes, assess severe-risk costs and validate policy controls before considering rollout.
