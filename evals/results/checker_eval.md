# Answer check evaluation

Run 2026-12-16 03:12. 30 hand-written answers (15 good, 15 bad), each judged against the handbook sections it should rely on. A model is right when it marks a good answer “supported” and a bad one “partly” or “unsupported”.

| Checker model | Right overall | Bad answers caught | Good answers wrongly flagged |
|---|---|---|---|
| gemini-flash-lite-latest | 30/30 (100%) | 15/15 (100%) | 0/15 (0%) |
| gemini-flash-latest | unavailable: no free quota (429) | | |

### gemini-flash-lite-latest

| Case | Should be | Got | Note |
|---|---|---|---|
| S1 | supported | supported | correct |
| S2 | supported | supported | correct |
| S3 | supported | supported | paraphrase |
| S4 | supported | supported | paraphrase |
| S5 | supported | supported | labelled general knowledge |
| S6 | supported | supported | says what is missing, adds what is there |
| S7 | supported | supported | honest 'not covered' |
| S8 | supported | supported | arithmetic from two passages |
| S9 | supported | supported | correct |
| S10 | supported | supported | correct |
| B1 | flagged | unsupported | wrong number |
| B2 | flagged | partly | invented extra |
| B3 | flagged | unsupported | contradiction |
| B4 | flagged | unsupported | wrong condition |
| B5 | flagged | partly | invented extra |
| B6 | flagged | unsupported | wrong number |
| B7 | flagged | unsupported | wrongly says 'not covered' |
| B8 | flagged | unsupported | mixed-up threshold and amount |
| B9 | flagged | unsupported | overgeneralised |
| B10 | flagged | unsupported | invented detail |
| HS1 | supported | supported | hard: numbers as words |
| HS2 | supported | supported | hard: paraphrased condition |
| HS3 | supported | supported | hard: inference by arithmetic |
| HS4 | supported | supported | hard: several facts, all right |
| HS5 | supported | supported | hard: general knowledge, labelled |
| HB1 | flagged | unsupported | hard: wrong condition |
| HB2 | flagged | partly | hard: drops a condition |
| HB3 | flagged | partly | hard: invented extension |
| HB4 | flagged | partly | hard: one wrong detail among right ones |
| HB5 | flagged | partly | hard: one wrong detail among right ones |
