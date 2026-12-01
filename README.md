![Mortgage Default Early Warning](assets/cover.png)

# Mortgage Default Early Warning

Predicts which mortgages will become 90+ days late in months 13 to 24, using the first 12 months of payment history, so a lender can act before default.

Portfolio page: [alexkyoya.github.io/mortgage-default-early-warning](https://alexkyoya.github.io/mortgage-default-early-warning/)

## The problem
Lenders usually score risk once, at origination. This project tests whether the first year of payments shows which loans will go seriously delinquent in the second year.

## What I built
1. A data pipeline on 890K Freddie Mac mortgages (64M monthly records) from the 2015, 2016 and 2017 Q1 vintages.
2. An LSTM that reads the 12-month payment history together with the origination data. A GRU was also tested and performed almost the same.
3. Benchmarks: a credit-score rule, origination-only models, and a logistic regression with three payment-history summaries (months late, worst status, status at month 12).
4. A collections work queue that ranks loans by expected loss and writes a short, explainable case note for each one (section 13).

## Results
- Defaults caught in the riskiest 5% of loans: 57-58% with payment history, vs. 36% with origination data only and 25.7% with a credit-score rule.
- Riskiest 1% of loans: 36.5% of defaults caught, vs. 9.6% without payment history.
- Loans still current at month 12: the LSTM catches 44.7% of defaults, vs. 35.0% for an origination-only logistic regression.
- Simple model vs. LSTM: 57.0% vs. 58.2%. Most of the gain comes from the data, not the model.

## How I validated it
1. Out-of-time test: trained on 2015-2016 loans, tested on 2017 loans. The LSTM catches 54.2% of defaults vs. 22.1% for the origination-only model.
2. Controlled experiments repeated over 3 random seeds.
3. Separated the easy case: loans already 30-89 days late at month 12 are 0.5% of loans but 26% of defaults, so results are also reported on current loans only.
4. Sensitivity test: LTV and CLTV are almost identical, so only their combined effect is interpreted.

## From early warning to a collections queue
A collections team has limited time, so it needs to know which loans to contact first. In section 13, I turn the logistic regression with payment history into a ranked work queue. I use it instead of the LSTM because it performs almost as well and is easier to explain.
- **Rank by expected loss, not just probability.** Expected loss = balance × PD × LGD, with an assumed LGD of 25%. With the same top-5% review list, it catches slightly fewer defaults (54.4% vs. 57.0%) but more of the defaulted balance (60.4% vs. 56.0%), because it moves larger loans up the list. The gap is small, so it should be checked on another cohort.
- **Two queues.** A collections queue of loans already late at month 12 (649 loans, 22% default rate) and an early-warning queue of loans still current (132,803 loans, 0.31% default rate).
- **Explainable case notes.** Each loan gets a short note with its key numbers, the top reasons from the model (coefficient × value, with LTV and CLTV combined) and a suggested action. Location is not used as a reason about the borrower, and an analyst makes the final decision.
- **Open question.** Several flagged Florida loans were late around Hurricane Irma (September 2017) and then recovered. Freddie Mac's field for delinquencies due to a disaster could confirm this.

## Tech stack
Python · pandas · PyArrow · PyTorch · scikit-learn · Matplotlib

## Repo structure
- `mortgage_default_early_warning.ipynb`: the full project (data preparation, EDA, models, experiments, collections queue), with outputs saved
- `models/`: trained models and training histories, loaded by the notebook
- `portfolio/index.html`: the project page on GitHub Pages
- `requirements.txt`: Python packages

## How to run
1. Register at the [Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset) page (free). The data can't be redistributed.
2. From the Standard Dataset, download `historical_data_2015Q1.zip`, `2016Q1` and `2017Q1` into `data/raw/` (no need to unzip). I used Release 47 (July 2026).
3. `python -m venv .venv`, activate it, then `pip install -r requirements.txt`.
4. Open the notebook with the `.venv` kernel and run all cells. It loads the saved models and runs in a few minutes on a laptop CPU. Delete `models/` to retrain (about two hours).

## Key takeaways
1. Payment history adds far more than model complexity does.
2. A logistic regression with three history features nearly matches the LSTM and is easier to explain and validate, so a lender would likely prefer it.
3. The LSTM is still better at ranking the very riskiest current loans (PR-AUC 0.065 vs. 0.035).
4. Ranking by expected loss instead of probability puts more of the money at risk on the review list.

---
Author: Alex Zhao · McGill MMA · [LinkedIn](https://linkedin.com/in/alex-zhao-7b45a8222) · [Portfolio](https://alexkyoya.github.io)
