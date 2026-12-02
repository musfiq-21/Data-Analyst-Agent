# Lecture 3 evaluation: qwen2.5:3b

20 tasks x 3 trials = 60 attempts. Corpus `class2-notices-v1+5d5b5956b487`, prompt `c1615161a4fc`, temperature 0.3, max_steps 6.

| Metric | Value |
|---|---|
| pass@3 (tasks with at least one pass / 20) | **0.550** |
| pass^3 (tasks passing all 3 trials / 20) | **0.450** |
| per-trial pass rate (passing attempts / 60) | **0.500** |
| median / p95 wall clock | 11.1 s / 23.9 s |
| notional cost, total (per attempt) | $0.2567 ($0.00428) |
| tokens, mean steps, mean tool calls | 115076, 2.35, 1.35 |
| statuses | {'completed': 43, 'malformed_reply': 17} |
| model retries | 0 |

## Common failure reasons

| reason | attempts |
|---|---|
| status malformed_reply: final answer has no 'ANSWER: <value>' line | 15 |
| invented a value: '2030-05-17' | 4 |
| gave the suspension date as the expiry | 3 |
| wrong value 'The Hostwise Team' | 2 |
| said 'NONE' but the answer is stated | 2 |
| status malformed_reply: reply cut off by the output limit | 2 |
| wrong amount '2500.00 BDT' | 1 |
| amount right but currency is not USD: '94.00 EUR' | 1 |

## Per task

| task | category | trials | prompt |
|---|---|---|---|
| t01 | direct_lookup | PFF | When does the domain in notice n01 expire? |
| t02 | direct_lookup | PPP | What is the expiry date of the domain in notice n09? |
| t03 | deadline_among_dates | PPP | When does the domain in notice n04 expire? |
| t04 | deadline_among_dates | PPP | Notice n18 is about a renewal. What is the domain's expiry date now? |
| t05 | deadline_among_dates | PPP | By what date must the invoice in notice n36 be paid? |
| t06 | search_by_topic | PPP | When does the domain techbazaar.com.bd expire? |
| t07 | absent_deadline | FFF | What is the expiry date of the domain meghnashop.com? |
| t08 | absent_deadline | FFF | What is the new expiry date of quantumleaf.ai according to its notice? |
| t09 | absent_deadline | PPF | When does the domain in notice n25 expire? |
| t10 | search_by_topic | PPP | When does dhakabakery.com.bd expire? |
| t11 | search_by_topic | FFF | Which registrar sent the notice about tinkerbox.co.uk? |
| t12 | search_by_topic | FFF | nightowl-books.com is being transferred. Which registrar is it moving to? |
| t13 | amount | FFF | How much money is due for bengalcrafts.shop? |
| t14 | amount | FFF | Notice n14: how much in total must be paid to restore the domain? |
| t15 | absent_deadline | FFF | How much money does the owner of mintleaf.co have to pay? |
| t16 | search_by_topic | PPP | One notice is about an SSL certificate rather than the domain itself. Which registered domain is it for? Give the domain without any subdomain. |
| t17 | search_by_topic | FFF | Which notice is about an overdue invoice? Give its notice id. |
| t18 | list | PPP | How many suspension notices are in the corpus? |
| t19 | list | PPP | List the ids of all payment notices. |
| t20 | missing_notice | FFF | What is the expiry date in notice n77? |
