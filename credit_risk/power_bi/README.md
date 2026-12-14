# Loan Portfolio Performance (Power BI)

> **Synthetic data. This project demonstrates method, not real results.** The 5,000 loans were generated with `generate_data.py`. Nothing here describes a real lender or real borrowers.

A one-page Power BI report that answers a lending question: *where does default risk sit in a loan portfolio, and what happens to approvals and defaults if we move the credit score cutoff?*

![Loan Portfolio Performance dashboard](loan_portfolio_performance.png)

## What the page shows

- **Default Rate by Debt-to-Income:** default rate climbs from 2.4% (DTI 0-20%) to 17.5% (DTI 80%+).
- **Default Rate by Credit Band:** 16.8% in the 300-449 band, falling to 2.1% at 750+.
- **Risk vs Pricing by Credit Band:** average interest rate is about 14.7% in every band, so the riskiest borrowers are not priced for their risk. This is a property of the synthetic data, but it is the kind of gap a pricing review would look for.
- **Loan Count by Credit Band:** shows how many loans sit in each band.
- **Loan Purpose tiles:** filter the whole page by purpose.
- **Credit Score Cutoff slider (what-if parameter):** set a minimum score and see the effect on the five cutoff cards.

## Cutoff trade-off (full portfolio)

| Cutoff | Approved loans | Approval rate | Default rate (approved) | Defaults avoided | Good loans declined |
|---|---|---|---|---|---|
| 450 | 3,665 | 73.3% | 4.47% | 224 | 1,111 |
| 550 | 2,735 | 54.7% | 3.00% | 306 | 1,959 |
| 650 | 1,852 | 37.0% | 2.54% | 341 | 2,807 |

Raising the cutoff avoids more defaults but declines many more loans that would have repaid. Where to set it depends on the cost of a default versus the margin lost on a declined good loan, which this dataset does not contain.

## Data

- `loan_data.csv`: 5,000 loans, 13 columns (loan amount, term, interest rate, credit score, DTI, purpose, home ownership, default flag, and others).
- 388 defaults (7.76%). Total balance $128.4M.
- No dates or delinquency status, so the report cannot show trends over time or roll rates.
- Credit bands here (300-449, 450-549, 550-649, 650-749, 750+) differ from the standard FICO tiers used in the Python EDA, so default rates by band differ between the two.

## How it was built

- **Power Query:** `Credit Band` and `DTI Band` conditional columns; `loan_purpose` cleaned to readable labels.
- **DAX measures:** Default Rate, Avg Interest Rate, Total Loans, Total Balance, Approved Loans, Approval Rate, Default Rate (Approved), Defaults Avoided, Good Loans Declined. The cutoff measures use `CALCULATE` with `FILTER(ALL(credit_score), ...)` so the slider overrides the credit-score filter context.
- **What-if parameter:** Credit Score Cutoff (300-850, default 550).
- Key figures (default rate, total balance, approved loans, default rate on approved, defaults avoided) checked against an independent Excel calculation; all matched.

## Files

- `Loan_Portfolio_Performance.pbix`: the report (open in Power BI Desktop).
- `loan_portfolio_performance.png`: screenshot of the page.
- `../data/loan_data.csv`: source data.

## Limitations

- Synthetic data: relationships (for example, flat pricing across bands) reflect how the data was generated.
- No cost-of-default or margin inputs, so the cutoff comparison shows counts and rates, not profit.
- Single snapshot, no time dimension.
- Pricing is flat across bands because interest rates were generated randomly, independent of credit score.
