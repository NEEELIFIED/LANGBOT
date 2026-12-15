# Document question evaluation

Run 2026-12-16 02:43. Chat model: gemini-flash-lite-latest. Checker model: gemini-flash-lite-latest. Judge: gemini-flash-lite-latest.

64 chats, 0 failed with an API error (left out of the numbers). Samples are small: each category has 2 to 10 questions, so one question moves a percentage a lot. Read this as a regression check, not a benchmark.

Search alone (the question itself as the query, top 5, no model): the right passages were found for 22/22 (100%) of the answerable questions.

## Summary

| Measure | baseline | checked |
|---|---|---|
| Answerable: right facts in the answer | 17/22 (77%) | 17/22 (77%) |
| Answerable: right facts in the passages the model saw | 17/22 (77%) | 16/22 (73%) |
| Answerable: never searched the documents (answered from general knowledge) | 5/22 (23%) | 6/22 (27%) |
| General: answered correctly | 4/4 (100%) | 4/4 (100%) |
| General: searched the documents anyway | 0/4 (0%) | 0/4 (0%) |
| Unanswerable: made up something from the documents | 0/6 (0%) | 0/6 (0%) |
| Unanswerable: said the documents don't cover it | 6/6 (100%) | 6/6 (100%) |
| Average seconds per question | 9.8 | 12.4 |
| Extra checker calls per question | 0.0 | 1.6 |

**The answer check, in this run:** flagged 0/16 (0%) of the correct answers it saw (false alarms) and n/a of the wrong or made-up ones. Only answers that searched the documents are checked.

## By category: answer has the right facts

| Category | baseline | checked |
|---|---|---|
| direct | 8/10 (80%) | 9/10 (90%) |
| messy | 5/6 (83%) | 4/6 (67%) |
| multi-part | 4/4 (100%) | 4/4 (100%) |
| false-premise | 0/2 (0%) | 0/2 (0%) |
| general | 4/4 (100%) | 4/4 (100%) |

## Problems

- **baseline D3** (How long is parental leave?): missing the expected facts, the passages lacked the facts, never searched the documents. Answer: “The duration of parental leave varies significantly depending on the country, laws, and whether you are looking at maternity leave, paternity leave, or shared p”
- **baseline D6** (What is the hotel cap per night in metro cities?): missing the expected facts, the passages lacked the facts, never searched the documents. Answer: “Under the 7th Central Pay Commission (CPC) rules for Central Government employees on official tour, hotel accommodation reimbursement ceilings in **Class 'X' ci”
- **baseline M4** (gym money per month?): missing the expected facts, the passages lacked the facts, never searched the documents. Answer: “Gym membership costs vary quite a bit depending on the type of gym, but general monthly averages range from **$50 to $70 per month**, with standard rates breaki”
- **baseline F1** (Parental leave is only 12 weeks here, isn't it?): missing the expected facts, the passages lacked the facts, never searched the documents. Answer: “If you are referring to the United States, under the federal **Family and Medical Leave Act (FMLA)**, eligible employees are entitled to up to **12 weeks of unp”
- **baseline F2** (Why does everyone have to be in the office five days a week?): missing the expected facts, the passages lacked the facts, never searched the documents. Answer: “The question of mandatory five-day in-office mandates is a major topic of debate in the corporate world right now. While many companies have embraced hybrid wor”
- **checked D3** (How long is parental leave?): the passages lacked the facts, never searched the documents. Answer: “Because parental leave policies vary dramatically depending on your **country, state/province, and employer**, there is no single global answer.   Here is a gen”
- **checked D6** (What is the hotel cap per night in metro cities?): missing the expected facts, the passages lacked the facts, never searched the documents. Answer: “The term **"hotel cap"** typically refers to one of three contexts depending on what you are looking for:  ### 1. Government Travel Caps (Per Diem Lodging Rates”
- **checked M3** (notice period?? after im confirmed): missing the expected facts, the passages lacked the facts, never searched the documents. Answer: “Once you are confirmed (i.e., after successfully completing your probation period), your notice period typically changes from the shorter probation-period notic”
- **checked M4** (gym money per month?): missing the expected facts, the passages lacked the facts, never searched the documents. Answer: “Gym membership costs vary quite a bit depending on the type of gym you choose. On average, you can expect to pay anywhere from **$10 to over $150+ per month**. ”
- **checked F1** (Parental leave is only 12 weeks here, isn't it?): missing the expected facts, the passages lacked the facts, never searched the documents. Answer: “Under federal law in the United States, the Family and Medical Leave Act (FMLA) provides eligible employees with up to **12 weeks of unpaid, job-protected leave”
- **checked F2** (Why does everyone have to be in the office five days a week?): missing the expected facts, the passages lacked the facts, never searched the documents. Answer: “The debate over mandatory five-day in-office mandates is a major topic in modern work culture, and it usually comes down to a tension between leadership's goals”
