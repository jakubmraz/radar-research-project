# Held-out test sessions

Sessions: test_s01. Clip accuracy (%), mean ± std over 5 training seeds. Models trained on all three wall sessions.

## test_s01

| Training data | All | still | wave | sit_stand | walk |
|---|---|---|---|---|---|
| Real only | **89 ± 19** | 76 ± 38 | 100 ± 0 | 96 ± 8 | 86 ± 28 |
| + distance synthetic | **94 ± 5** | 94 ± 5 | 82 ± 17 | 100 ± 0 | 100 ± 0 |

| Training data | 0.85 m | 1.1 m | 1.25 m | 1.4 m | 1.65 m | walk (free) |
|---|---|---|---|---|---|---|
| Real only | 93 ± 13 | 93 ± 13 | 93 ± 13 | 87 ± 12 | 87 ± 27 | 86 ± 28 |
| + distance synthetic | 97 ± 7 | 83 ± 11 | 93 ± 13 | 90 ± 8 | 97 ± 7 | 100 ± 0 |

Confusion, real only (rows true, columns predicted, summed over seeds):

| | still | wave | sit_stand | walk |
|---|---|---|---|---|
| still | 38 | 12 | 0 | 0 |
| wave | 0 | 50 | 0 | 0 |
| sit_stand | 0 | 2 | 48 | 0 |
| walk | 0 | 7 | 0 | 43 |

Confusion, + distance synthetic (rows true, columns predicted, summed over seeds):

| | still | wave | sit_stand | walk |
|---|---|---|---|---|
| still | 47 | 2 | 1 | 0 |
| wave | 1 | 41 | 8 | 0 |
| sit_stand | 0 | 0 | 50 | 0 |
| walk | 0 | 0 | 0 | 50 |

