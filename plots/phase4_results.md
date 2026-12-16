# Phase 4 results: features instead of a table

3 seed(s) per setting. Win rates are greedy, over every start of the security cycle.

![speed](phase4_speed.png)

| | Q-table | Linear (14 features) |
| --- | --- | --- |
| Grand Gallery: nights to 90% wins | 41,000 | 50 |
| Grand Museum: nights to 90% wins | never (12M entries, 3,000 nights) | 500 |
| Brain size | 93k to 12M numbers | 14 numbers |

![transfer](phase4_transfer.png)

| Trained on | GRAND GALLERY | ATRIUM | LIBRARY | GRAND MUSEUM |
| --- | --- | --- | --- | --- |
| GRAND GALLERY | 100% | 96% | 100% | 93% |
| ATRIUM | 100% | 100% | 100% | 100% |
| LIBRARY | 100% | 91% | 100% | 68% |
| GRAND MUSEUM | 100% | 100% | 100% | 100% |
| ALL FOUR | 100% | 100% | 100% | 100% |

## Ablation (Grand Museum)

| Brain | Greedy win | Caught | Timeout | Jewels / night | Steps |
| --- | --- | --- | --- | --- | --- |
| full brain | 100% | 0% | 0% | 1.07 | 81 |
| no lookahead ('doomed' off) | 35% | 65% | 0% | 0.74 | 50 |
| no 'fatal' feature | 0% | 100% | 0% | 0.47 | 31 |
| no compass | 0% | 0% | 100% | 0.00 | 250 |

![weights](phase4_weights.png)

| Feature | Weight |
| --- | --- |
| fatal | -15.36 |
| doomed | -9.14 |
| bias | +7.50 |
| grab_gold | +2.49 |
| escape | +2.29 |
| grab_jewel | +1.63 |
| lit_soon | -1.14 |
| progress | +0.84 |
| distance | +0.42 |
| guard_close | -0.41 |
| jewel_progress | +0.41 |
| progress_gold | +0.31 |
| near_light | -0.30 |
| wait | +0.05 |