# First sweep, June 2026 (spec §9)

> **Do not draw conclusions from these averages.** They use the former metrics (conviction
> only, vote ignored) and cannot be recomputed: the raw debates were not kept. Half of the
> debates (S2) asked a question whose votes cannot be interpreted. Config C used synthetic
> notes wrongly attributed to real institutions. Two debates per configuration.

| Config | Description | Runs | Converged | Avg rounds | Avg IC | Avg polarization | Avg entropy | Avg communities |
|---|---|---|---|---|---|---|---|---|
| A | Homogeneous (same model) | 2 | 100% | 1.5 | +0.20±0.20 | 0.43±0.16 | 1.26 | 2.0 |
| B | Heterogeneous | 2 | 50% | 2.5 | +0.08±0.08 | 0.65±0.11 | 1.81 | 3.5 |
| C | Heterogeneous + RAG | 2 | 50% | 2.5 | -0.28±0.24 | 0.68±0.12 | 1.92 | 5.0 |
