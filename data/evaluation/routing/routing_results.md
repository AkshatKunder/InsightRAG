# Routing benchmark results (InsightRAG Routing Benchmark v1, 50 questions)

Run at 2026-12-18T16:05:35+00:00. A route is correct when it can answer the question (`acceptable_routes`); strict accuracy requires the single `expected_route`.

| Strategy | Accuracy | Strict accuracy | LLM calls |
|---|---|---|---|
| Rules only (current default) | 74.00% (37/50) | 74.00% | 0 |
| Rules + LLM fallback | 86.00% (43/50) | 82.00% | 32 |
| LLM only (reference) | 80.00% (40/50) | 76.00% | 50 |

## By category

| Category | n | Rules only (current default) | Rules + LLM fallback | LLM only (reference) |
|---|---|---|---|---|
| doc_explicit | 5 | 5/5 | 5/5 | 5/5 |
| doc_implicit | 12 | 12/12 | 12/12 | 12/12 |
| sql_explicit | 7 | 6/7 | 7/7 | 6/7 |
| sql_implicit | 12 | 3/12 | 7/12 | 4/12 |
| hybrid_explicit | 4 | 4/4 | 4/4 | 4/4 |
| hybrid_implicit | 3 | 0/3 | 1/3 | 2/3 |
| both_sources | 4 | 4/4 | 4/4 | 4/4 |
| out_of_scope | 3 | 3/3 | 3/3 | 3/3 |

## Latency

- rules_ms_mean: 3.281
- llm_call_s_mean: 2.519
- llm_call_s_p95: 1.653
- llm_call_s_max: 79.951

## Changes compared with the rules

- Rules + LLM fallback: fixed ['R023', 'R025', 'R029', 'R034', 'R035', 'R043']; broke none
- LLM only (reference): fixed ['R023', 'R025', 'R029', 'R034', 'R035', 'R042', 'R043']; broke ['R021', 'R028', 'R031', 'R033']
- Unusable model replies: 0

## Misrouted questions

| Id | Category | Expected | Rules only (current default) | Rules + LLM fallback | LLM only (reference) | Question |
|---|---|---|---|---|---|---|
| R021 | sql_explicit | sql | sql | sql | **document** ✗ | In the uploaded spreadsheet, how many customers are in North America? |
| R023 | sql_explicit | sql | **document** ✗ | sql | sql | List the employees_fte value for each segment in 2025. |
| R025 | sql_implicit | sql | **document** ✗ | sql | sql | What is the total order revenue by region? |
| R026 | sql_implicit | sql | **document** ✗ | **document** ✗ | **document** ✗ | Which customer bought the most tonnes of rebar? |
| R027 | sql_implicit | sql | **document** ✗ | **document** ✗ | **document** ✗ | How many orders were placed in 2025? |
| R028 | sql_implicit | sql | sql | sql | **document** ✗ | What was the average order size in tonnes for galvanized sheet? |
| R029 | sql_implicit | sql | **document** ✗ | sql | sql | Which industry generated the highest order revenue in 2024? |
| R030 | sql_implicit | sql | **document** ✗ | **document** ✗ | **document** ✗ | Which of our customers are located in Brazil? |
| R031 | sql_implicit | sql | sql | sql | **document** ✗ | How much revenue did Redcliff Motors generate? |
| R032 | sql_implicit | sql | **document** ✗ | **document** ✗ | **document** ✗ | Which month in 2025 had the highest order revenue? |
| R033 | sql_implicit | sql | sql | sql | **document** ✗ | How many tonnes of cold-rolled coil did customers in Germany order? |
| R034 | sql_implicit | sql | **document** ✗ | sql | sql | What is the average revenue per tonne for each product? |
| R035 | sql_implicit | sql | **document** ✗ | sql | sql | Who are our top three customers by revenue? |
| R036 | sql_implicit | sql | **document** ✗ | **document** ✗ | **document** ✗ | What share of order revenue came from the construction industry? |
| R041 | hybrid_implicit | hybrid | **document** ✗ | **document** ✗ | **document** ✗ | Our biggest customers are in automotive and construction; are those also the key end markets ArcelorMittal describes? |
| R042 | hybrid_implicit | hybrid | **sql** ✗ | **sql** ✗ | hybrid | How does our rebar order volume in 2025 compare with ArcelorMittal's total steel shipments that year? |
| R043 | hybrid_implicit | hybrid | **document** ✗ | hybrid | hybrid | Which of our customer regions has the most revenue, and how did ArcelorMittal's sales in that region develop in 2025? |
