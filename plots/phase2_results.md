# Phase 2 results

3 seeds per variant. Greedy = no exploration, every guard start.

## rules: Which update rule learns fastest?

![rules](phase2_rules.png)

| Variant | Nights to 90% greedy wins | Final greedy win | Final greedy steps |
| --- | --- | --- | --- |
| Q-learning | 29,667 | 100% | 70.2 |
| SARSA | 27,667 | 100% | 91.5 |
| Expected SARSA | 27,333 | 100% | 65.8 |

## cliff: Exploring forever (eps = 0.1): who plays it safe?

![cliff](phase2_cliff.png)

| Variant | Win rate while exploring (last 10k) | Greedy win | Greedy steps | Close calls per night |
| --- | --- | --- | --- | --- |
| Q-learning | 41.3% | 100% | 69.5 | 8.2 |
| SARSA | 81.7% | 100% | 77.5 | 0.0 |

## dyna: Does planning (Dyna-Q) speed things up?

![dyna](phase2_dyna.png)

| Variant | Nights to 90% greedy wins | Final greedy win | Final greedy steps |
| --- | --- | --- | --- |
| n = 0 (plain Q) | 19,667 | 100% | 75.2 |
| n = 5 | 13,667 | 100% | 62.8 |
| n = 20 | 12,667 | 100% | 52.5 |

## rewards: How should we pay the thief?

![rewards](phase2_rewards.png)

| Variant | Nights to 90% greedy wins | Final greedy win | Final greedy steps |
| --- | --- | --- | --- |
| +2 for the gold (default) | 29,667 | 100% | 70.2 |
| escape reward only | never | 0% | 147.7 |
| distance compass | never | 0% | 150.0 |
| optimistic start (Q0 = 5) | never | 0% | 150.0 |

## step: How much should each step cost?

![step](phase2_step.png)

| Variant | Nights to 90% greedy wins | Final greedy win | Final greedy steps |
| --- | --- | --- | --- |
| free (0) | never | 0% | 148.4 |
| 0.01 (default) | 29,667 | 100% | 70.2 |
| 0.1 | 31,333 | 100% | 67.5 |
