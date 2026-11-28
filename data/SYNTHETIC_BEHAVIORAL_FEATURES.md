# Synthetic behavioral feature enrichment

`synthetic_behavioral_features.csv` is a separate, synthetic enrichment table keyed by `customer_id`. It is designed to feel consistent with the supplied customer snapshot and to support future experimentation with event-style features.

The generator uses the existing customer attributes such as tenure, charges, usage, complaints, service calls, satisfaction, late payments, contract, and interaction recency. It deliberately does **not** read or use the `churn` column, so the generated fields do not directly leak the target.

The columns include recent and historical usage proxies, usage and charge changes, recent service calls and complaint recency, unresolved complaint flags, login recency, contract renewal proximity, payment failures, service upgrades/downgrades, estimated customer lifetime value, and interaction-frequency trends.

These values are synthetic and must not be presented as real observed customer behavior. True trends require event-level source data such as billing history, login events, support tickets, and service-change records. Join this table to the original dataset only for a clearly labeled synthetic-feature experiment.
