# E15: own-hospital results on standard views only (post-hoc, exploratory)

Model legacy_convnext_s42, FPDB test set, per 100 scans, 95% patient-cluster CIs. The external sets contain standard views only, so 'standard views' is the like-for-like comparison.

| set | images | correct | declined | wrong anatomy |
|---|---|---|---|---|
| all images | 5,271 | 93.9 [93.2, 94.5] | 2.3 [1.9, 2.7] | 3.8 [3.3, 4.4] |
| standard views | 3,593 | 96.5 [95.8, 97.1] | 3.3 [2.8, 4.0] | 0.2 [0.1, 0.3] |
| external body parts | 2,948 | 95.9 [95.2, 96.6] | 3.9 [3.2, 4.6] | 0.2 [0.0, 0.3] |
