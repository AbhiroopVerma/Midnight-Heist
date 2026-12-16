# Phase 3 results: the arms race

Map: THE PENTHOUSE. Two tabular Q-learners, zero-sum, taking turns.

![arms race](phase3_arms_race.png)

![matrix](phase3_matrix.png)

| Mode | Swing per half-round | Thief vs all PAST guards | Fresh thief vs final guard | Fresh thief vs guard mixture | Fresh guard vs final thief (catch rate) |
| --- | --- | --- | --- | --- | --- |
| naive | 75% | 20% | 74% | 54% | 100% |
| league | 29% | 56% | 96% | 58% | 100% |

- *Swing*: how far the win rate jumps each time one side trains. Big swing = cycling.
- *Thief vs all past guards*: thief generation k against guard generations 1..k-1. Does it remember old tricks, or only beat the guard it just trained on?
- *Fresh X vs final Y*: train a brand-new brain against a frozen opponent. High = that opponent was easy to exploit.
- *Guard mixture*: each night the guard is a random generation from the whole history (the 'average strategy' that fictitious play / CFR actually converge on).