# RetailPulse

**Which customers are likely to churn?** RetailPulse answers this for a UK online gift
store. A [CrewAI](https://crewai.com) Flow runs two crews of agents: one prepares and
analyses the data, the other builds and evaluates a churn model. A Streamlit app then
shows the insights, compares the models and predicts churn for a given customer.

Final project for an AI development course at the Hebrew University.

## How it works

```
Crew 1: Data Analyst                     Crew 2: Data Scientist
  Data Engineer   → clean_data.csv          Feature Engineer → features.csv
  EDA Analyst     → eda_report.html         Model Trainer    → model.pkl
  Business Analyst→ insights.md,            Model Evaluator  → evaluation_report.md,
                    dataset_contract.json                      model_card.md

Flow:  Crew 1 → [check: clean data matches the contract]
              → Crew 2 features → [check: every feature exists and is valid]
              → Crew 2 training + evaluation → [check: all outputs exist]
```

- **Agents decide, Python computes.** Every number comes from a pandas/scikit-learn
  tool. The tools write files and return short summaries to the agents.
- **Checks stop the run cleanly.** If a check fails, the Flow routes to a stop step,
  logs the reason to `logs/flow_run.log`, and exits without a traceback.
- **Reproducible.** `random_state=42` is used everywhere, and two runs give identical metrics.

### Churn definition

| | |
|---|---|
| Cutoff date | 2011-09-09 |
| Population | customers with a purchase in the 365 days before the cutoff |
| Features | recency, frequency, monetary, tenure and average order value, computed **only from purchases before the cutoff** |
| Label | churn = 1 if there is no purchase in the 90 days after the cutoff (until 2011-12-08) |

The cutoff leaves a full 90-day window before the data ends (2011-12-09). The
definition is recorded in `outputs/dataset_contract.json` and `outputs/model_card.md`.

### Results

| | |
|---|---|
| Rows before → after cleaning | 1,067,371 → 779,425 |
| Customers in the model | 4,324 (49.6% churn) |

| Model | CV ROC-AUC (train) | Test ROC-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|
| **Logistic Regression** (selected) | 0.757 | 0.761 | 0.694 | 0.690 | 0.699 |
| Random Forest | 0.757 | 0.751 | 0.676 | 0.662 | 0.690 |

The model is chosen by 5-fold cross-validation on the training set only. A CV
difference below 0.01 counts as a tie, and a tie goes to the simpler model. The test
set is used once, for the final numbers.

## Setup

Requirements: Python 3.10–3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/talpresman/retailpulse.git
cd retailpulse
uv tool install crewai --python 3.12   # the crewai CLI
uv sync                                # project dependencies into .venv
```

Create a `.env` file in the project root with your OpenAI key. The file is gitignored,
so it is never committed.

```
OPENAI_API_KEY=sk-...
MODEL=gpt-4o-mini
```

### Dataset

The raw data is not in the repository. Download **Online Retail II** from the UCI
Machine Learning Repository:

<https://archive.ics.uci.edu/dataset/502/online+retail+ii>

Unzip it and put the Excel file here:

```
data/online_retail_II.xlsx
```

The file has two sheets (2009–2010 and 2010–2011), and the pipeline combines them.
The first run reads the Excel file, which takes about two minutes, and caches it as
`data/raw_combined.parquet`. Later runs start in seconds.

## Running

**The Flow** (both crews, the checks, and every output file):

```bash
crewai run
```

A full run takes a few minutes and costs a few cents with `gpt-4o-mini`. It writes:

- **Outputs to `outputs/`:** clean data, cleaning summary, EDA report, insights,
  dataset contract, features, model, metrics, evaluation report and model card.
- **Logs to `logs/`:** `flow_run.log`, plus one log per crew.

**The tools without the LLM.** This runs the same steps and checks, with no API cost
and no `insights.md`:

```bash
uv run python scripts/run_tools_offline.py
```

**The app.** Run the Flow first, then:

```bash
uv run streamlit run app/streamlit_app.py
```

Open <http://localhost:8501>. The app has three tabs:

1. **Insights & EDA**: cleaning numbers, business insights and charts.
2. **Model comparison**: metrics, confusion matrices and feature importance.
3. **Churn prediction**: enter a Customer ID (for example `12346`) to see the churn
   probability and what really happened. The app explains why a customer is not
   in the population, if they aren't.

**Tests:**

```bash
uv run pytest
```

The tests include the whole Flow, run end to end with fake crews. A broken contract,
a crashing crew and a missing feature must each stop the run cleanly. The app tests
run only after the Flow has created `outputs/`.

## Project structure

```
src/retailpulse/
  main.py          the Flow (order, checks, logging)
  config.py        paths, cutoff, windows, random_state, feature list
  checks.py        the checks between the crews
  core/            pure pandas/sklearn logic: cleaning, eda, contract,
                   features, modeling, reports, predict
  tools/           CrewAI tools wrapping core/
  crews/           the two crews (agents.yaml, tasks.yaml, crew class)
app/               Streamlit app
scripts/           run the tools without the LLM
tests/             pytest suite
outputs/, logs/    created by the Flow
data/              raw dataset (gitignored)
```

## Limitations

- **One fixed cutoff.** The 90-day window covers the Christmas season, when even
  occasional customers buy.
- **Purchase history only.** The model uses no demographics, marketing or web data.
- **Wholesalers.** Many customers are wholesalers, whose buying rhythm differs from
  that of retail customers.
- **Predictions are as of the cutoff date (2011-09-09), not today.**

See `outputs/model_card.md` for details and ethical considerations.
