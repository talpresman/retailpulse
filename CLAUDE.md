# RetailPulse: CrewAI Flow final project

## Working with the user
- Solo final project for an AI development course at the Hebrew University.
- Talk to the user in Hebrew, in the masculine form, as he writes.
- He is learning while building. Before each step, say briefly what you are about to build and why. After it, say what you checked and what came out. Keep explanations simple and short, and don't dump large blocks of code without explaining them.
- After submission we will go over the whole project together, so keep the code readable.

## The project
Business question: which customers are likely to churn?

Dataset: Online Retail II (UCI dataset 502, also on Kaggle). About 1.07M rows from 12/2009 to 12/2011, from a UK online gift store (many of its customers are wholesalers).
- Each row is one product line inside an invoice.
- Columns: Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country.
- The UCI version is an .xlsx with two sheets (one per year), which must be concatenated. The Kaggle version is a single CSV.
- The raw file lives in `data/`, which is gitignored. The README explains where to download it.

### Crew 1: Data Analyst (3 agents, sequential)
- **Data Engineer:** loads, validates and cleans the data.
  - Drop rows with a missing Customer ID, invoices starting with "C", Quantity <= 0 or Price <= 0, and exact duplicates.
  - Convert InvoiceDate to datetime and Customer ID to int, and add TotalPrice = Quantity * Price.
  - Outputs: `clean_data.csv` plus a summary of how many rows each cleaning step removed.
- **EDA Analyst:** Matplotlib/Seaborn charts gathered into `eda_report.html`.
  - Monthly revenue, for trend and seasonality. December 2011 is a partial month, so don't read it as a drop.
  - Top products, top countries (also shown without the UK), and how concentrated revenue is across customers.
- **Business Analyst:** writes `insights.md` and `dataset_contract.json`.
  - The contract covers schema, allowed values, assumptions, constraints and the churn/cutoff definition.
  - Keep the contract's JSON structure fixed so the check can parse it.

### Crew 2: Data Scientist (3 agents, sequential)
- **Feature Engineer:** customer-level RFM features and the churn label, saved to `features.csv`.
- **Model Trainer:** Logistic Regression vs Random Forest, saved to `model.pkl`.
- **Model Evaluator:** ROC-AUC, F1 and Precision/Recall.
  - Outputs: `evaluation_report.md` and `model_card.md`.
  - The model card covers purpose, training data, metrics, limitations and ethical considerations.

### The Flow
The run goes in this order:
1. Crew 1.
2. Check that the clean data matches the contract.
3. Crew 2.
4. Before training, check that all features exist.
5. Outputs.

A failed check stops the run with a clear log message and no crash (use `@router`). Logs are saved in the repo.

## Mandatory rules (from the lecturer's feedback)
1. **Churn uses a cutoff date.**
   - RFM is computed only from transactions before the cutoff.
   - Label = 1 if the customer made no purchase in the 90 days after the cutoff, otherwise 0.
   - The cutoff must be at least 90 days before the end of the data, and only customers active before the cutoff are included.
   - Document all of this in `dataset_contract.json` and `model_card.md`.
2. **Order of work:** first get the Flow running end-to-end with a simple model (Logistic Regression only). Only after that, improve the models and the app. Deployment (Streamlit Cloud) and Supabase are cancelled (decided 5.12).

## Engineering rules
- All computation runs in Python tools (pandas/sklearn), never "in the LLM's head". Tools write data to files and return short text summaries.
- `random_state=42` everywhere.
- LLM: OpenAI. The key goes in `.env` and is never committed. The user types the key into `.env` himself, so don't ask him to paste it in chat. Use a small, cheap model.
- Outputs go to `outputs/` and logs go to `logs/`.
- GitHub: one branch and one Pull Request per stage.

## Stages and dates
| Stage | What | When |
|---|---|---|
| 0 | Setup: Python 3.10–3.13, uv, crewai CLI, `crewai create flow retailpulse`, git repo and GitHub, `.gitignore` (data/, .env, logs as needed), dataset in `data/`, `.env` | done (5.12) |
| 1 | End-to-end skeleton: both crews with simple tools, LR only, both checks. One command produces every output file | 5.12 |
| 2 | Full Crew 1: cleaning summary, EDA report, insights, contract including the cutoff | 6.12 |
| 3 | Full Crew 2: RFM before the cutoff, 90-day label, LR vs RF, metrics, evaluation report, model card | 6.12 |
| 4 | Streamlit app: insights and EDA, model comparison, churn prediction by Customer ID | 7.12 |
| 5 | README, cleanup, presentation and demo video | 8.12 |
| ~~6~~ | ~~Optional: Streamlit Cloud + Supabase~~ | cancelled |

Presentation day: 9.12.

## Self-checks before calling a stage done
- **Numbers make sense:** rows removed per cleaning step, number of customers, churn rate.
- **No leakage:** no feature uses data from after the cutoff.
- **Reproducible:** two runs give the same metrics.
- **Checks work:** break the contract on purpose and confirm the Flow stops with a log message and no traceback.
- Tell the user what was checked and what the results were.
