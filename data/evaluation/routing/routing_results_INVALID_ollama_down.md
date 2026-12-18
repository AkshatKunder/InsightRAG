# Routing benchmark results (InsightRAG Routing Benchmark v1, 50 questions)

Run at 2026-12-18T15:53:55+00:00. A route is correct when it can answer the question (`acceptable_routes`); strict accuracy requires the single `expected_route`.

| Strategy | Accuracy | Strict accuracy | LLM calls |
|---|---|---|---|
| Rules only (current default) | 74.00% (37/50) | 74.00% | 0 |
| Rules + LLM fallback | 74.00% (37/50) | 74.00% | 32 |
| LLM only (reference) | 48.00% (24/50) | 48.00% | 50 |

## By category

| Category | n | Rules only (current default) | Rules + LLM fallback | LLM only (reference) |
|---|---|---|---|---|
| doc_explicit | 5 | 5/5 | 5/5 | 5/5 |
| doc_implicit | 12 | 12/12 | 12/12 | 12/12 |
| sql_explicit | 7 | 6/7 | 6/7 | 0/7 |
| sql_implicit | 12 | 3/12 | 3/12 | 0/12 |
| hybrid_explicit | 4 | 4/4 | 4/4 | 0/4 |
| hybrid_implicit | 3 | 0/3 | 0/3 | 0/3 |
| both_sources | 4 | 4/4 | 4/4 | 4/4 |
| out_of_scope | 3 | 3/3 | 3/3 | 3/3 |

## Latency

- rules_ms_mean: 9.497
- llm_call_s_mean: 2.033
- llm_call_s_p95: 2.054
- llm_call_s_max: 2.091

## Changes compared with the rules

- Rules + LLM fallback: fixed none; broke none
- LLM only (reference): fixed none; broke ['R018', 'R019', 'R020', 'R021', 'R022', 'R024', 'R028', 'R031', 'R033', 'R037', 'R038', 'R039', 'R040']
- Unusable model replies: 50

## Misrouted questions

| Id | Category | Expected | Rules only (current default) | Rules + LLM fallback | LLM only (reference) | Question |
|---|---|---|---|---|---|---|
| R018 | sql_explicit | sql | sql | sql | **document** ✗ | What was the total revenue in the orders table? |
| R019 | sql_explicit | sql | sql | sql | **document** ✗ | How many customers are there per country in the customers dataset? |
| R020 | sql_explicit | sql | sql | sql | **document** ✗ | Which segment had the highest operating income in 2025 in the segment KPI table? |
| R021 | sql_explicit | sql | sql | sql | **document** ✗ | In the uploaded spreadsheet, how many customers are in North America? |
| R022 | sql_explicit | sql | sql | sql | **document** ✗ | What were Mining sales in 2024 in the segment_kpis data? |
| R023 | sql_explicit | sql | **document** ✗ | **document** ✗ | **document** ✗ | List the employees_fte value for each segment in 2025. |
| R024 | sql_explicit | sql | sql | sql | **document** ✗ | What is the total order revenue per customer region in the orders data? |
| R025 | sql_implicit | sql | **document** ✗ | **document** ✗ | **document** ✗ | What is the total order revenue by region? |
| R026 | sql_implicit | sql | **document** ✗ | **document** ✗ | **document** ✗ | Which customer bought the most tonnes of rebar? |
| R027 | sql_implicit | sql | **document** ✗ | **document** ✗ | **document** ✗ | How many orders were placed in 2025? |
| R028 | sql_implicit | sql | sql | sql | **document** ✗ | What was the average order size in tonnes for galvanized sheet? |
| R029 | sql_implicit | sql | **document** ✗ | **document** ✗ | **document** ✗ | Which industry generated the highest order revenue in 2024? |
| R030 | sql_implicit | sql | **document** ✗ | **document** ✗ | **document** ✗ | Which of our customers are located in Brazil? |
| R031 | sql_implicit | sql | sql | sql | **document** ✗ | How much revenue did Redcliff Motors generate? |
| R032 | sql_implicit | sql | **document** ✗ | **document** ✗ | **document** ✗ | Which month in 2025 had the highest order revenue? |
| R033 | sql_implicit | sql | sql | sql | **document** ✗ | How many tonnes of cold-rolled coil did customers in Germany order? |
| R034 | sql_implicit | sql | **document** ✗ | **document** ✗ | **document** ✗ | What is the average revenue per tonne for each product? |
| R035 | sql_implicit | sql | **document** ✗ | **document** ✗ | **document** ✗ | Who are our top three customers by revenue? |
| R036 | sql_implicit | sql | **document** ✗ | **document** ✗ | **document** ✗ | What share of order revenue came from the construction industry? |
| R037 | hybrid_explicit | hybrid | hybrid | hybrid | **document** ✗ | Compare Europe's 2025 sales in the segment KPI table with the Europe sales figure in the annual report. |
| R038 | hybrid_explicit | hybrid | hybrid | hybrid | **document** ✗ | What were Europe's 2025 sales in the segment KPI table, and what does the annual report say about market conditions in Europe? |
| R039 | hybrid_explicit | hybrid | hybrid | hybrid | **document** ✗ | Compare the total revenue in the orders data with ArcelorMittal's total sales in the annual report. |
| R040 | hybrid_explicit | hybrid | hybrid | hybrid | **document** ✗ | How many customers are in the customers table, and what does the report say about ArcelorMittal's main customer industries? |
| R041 | hybrid_implicit | hybrid | **document** ✗ | **document** ✗ | **document** ✗ | Our biggest customers are in automotive and construction; are those also the key end markets ArcelorMittal describes? |
| R042 | hybrid_implicit | hybrid | **sql** ✗ | **sql** ✗ | **document** ✗ | How does our rebar order volume in 2025 compare with ArcelorMittal's total steel shipments that year? |
| R043 | hybrid_implicit | hybrid | **document** ✗ | **document** ✗ | **document** ✗ | Which of our customer regions has the most revenue, and how did ArcelorMittal's sales in that region develop in 2025? |
