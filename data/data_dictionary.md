# Data dictionary
All fields artificial, no actual identities or source systems.
- case_id: unique generated identifier; event_order: synthetic ordering within each batch; split: train/validation/holdout/shift; audit_group: random A/B diagnostic cohort; label: sampled binary risk outcome.
- fraud: amount_ratio (transaction vs typical amount proxy), velocity (recent count), new_device/new_beneficiary/geo_anomaly/auth_failure (binary), tenure_months (integer).
- DLP: sensitivity (ordinal 0–3), external_destination/unmanaged_device/permission_mismatch/encrypted (binary), file_volume (count proxy), prior_alerts (count).
- recommendation: policy_signal (ordinal 0–3), report_rate (continuous proxy, not a literal probability), context_ambiguity/repeat_signal/language_uncertainty/educational_context (binary), source_quality (ordinal 0–2).
- Missing values introduced randomly; shift batch deliberately changes feature distributions and label mechanism. Features are hypothetical observables, not verified platform signals. Labels are not human annotations.
