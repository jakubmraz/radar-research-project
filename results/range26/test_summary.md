# Held-out test sessions

Sessions: range26_s01. Clip accuracy (%), mean ± std over 5 training seeds. Models trained on all three wall sessions.

## range26_s01

| Training data | All | still | wave | sit_stand | walk |
|---|---|---|---|---|---|
| Real only | **25 ± 0** | 80 ± 40 | 20 ± 40 | 0 ± 0 | 0 ± 0 |
| + distance synthetic | **26 ± 2** | 85 ± 30 | 0 ± 0 | 20 ± 40 | 0 ± 0 |

| Training data | 3.1 m | 3.5 m | walk (free) |
|---|---|---|---|
| Real only | 33 ± 0 | 33 ± 0 | 0 ± 0 |
| + distance synthetic | 33 ± 0 | 37 ± 7 | 0 ± 0 |

Confusion, real only (rows true, columns predicted, summed over seeds):

| | still | wave | sit_stand | walk |
|---|---|---|---|---|
| still | 16 | 4 | 0 | 0 |
| wave | 16 | 4 | 0 | 0 |
| sit_stand | 16 | 4 | 0 | 0 |
| walk | 15 | 4 | 1 | 0 |

Confusion, + distance synthetic (rows true, columns predicted, summed over seeds):

| | still | wave | sit_stand | walk |
|---|---|---|---|---|
| still | 17 | 0 | 3 | 0 |
| wave | 17 | 0 | 3 | 0 |
| sit_stand | 16 | 0 | 4 | 0 |
| walk | 13 | 1 | 6 | 0 |

