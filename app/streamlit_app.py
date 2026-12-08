"""RetailPulse Streamlit app.

Reads the files the Flow wrote to outputs/ (it never calls an LLM). Run the Flow
first (`crewai run`), then:
    uv run streamlit run app/streamlit_app.py
"""
import json

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from retailpulse import config
from retailpulse.core import modeling, predict

st.set_page_config(page_title="RetailPulse", page_icon="📉", layout="wide")


# ---------- loading (cached: files are read once per session) ----------

@st.cache_data
def load_json(path: str) -> dict:
    return json.loads(open(path, encoding="utf-8").read())


@st.cache_data
def load_text(path: str) -> str:
    return open(path, encoding="utf-8").read()


@st.cache_data
def load_features() -> pd.DataFrame:
    return pd.read_csv(config.FEATURES)


@st.cache_data
def load_purchases() -> pd.DataFrame:
    """Only the two columns needed to explain why a customer is not in the population."""
    return pd.read_csv(config.CLEAN_DATA, usecols=["Customer ID", "InvoiceDate"],
                       parse_dates=["InvoiceDate"])


@st.cache_resource
def load_model() -> dict:
    return joblib.load(config.MODEL)


@st.cache_data
def test_customer_ids() -> set:
    """Customers in the test set: the model never saw them during training."""
    feats = load_features()
    _, X_test, _, _ = modeling.split(feats, config.FEATURE_COLUMNS, config.LABEL_COLUMN,
                                     config.RANDOM_STATE, config.TEST_SIZE)
    return set(feats.loc[X_test.index, config.ID_COLUMN])


required = [config.INSIGHTS, config.EDA_REPORT, config.CLEANING_SUMMARY, config.CONTRACT,
            config.FEATURES, config.METRICS, config.MODEL, config.CLEAN_DATA]
missing = [p.name for p in required if not p.exists()]
if missing:
    st.error(f"Missing outputs: {', '.join(missing)}. Run the Flow first: `crewai run`.")
    st.stop()

contract = load_json(str(config.CONTRACT))
churn_def = contract["churn_definition"]
results = load_json(str(config.METRICS))
best = results["best_model"]


# ---------- header + sidebar ----------

st.title("RetailPulse: which customers are likely to churn?")
st.caption("UK online gift store, Online Retail II (UCI 502), 12/2009 to 12/2011.")

with st.sidebar:
    st.header("Churn definition")
    st.markdown(
        f"- **Cutoff:** {churn_def['cutoff_date']}\n"
        f"- **Population:** bought between {churn_def['active_from']} and the cutoff "
        f"({churn_def['active_lookback_days']} days)\n"
        f"- **Churn = 1:** no purchase in the {churn_def['window_days']} days after the cutoff "
        f"(until {churn_def['window_end']})\n"
        f"- **Features** use only purchases before the cutoff."
    )
    st.header("Selected model")
    st.markdown(f"**{best}**")

tab_insights, tab_models, tab_predict = st.tabs(
    ["Insights & EDA", "Model comparison", "Churn prediction"]
)


# ---------- tab 1: insights and EDA ----------

with tab_insights:
    cleaning = load_json(str(config.CLEANING_SUMMARY))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw rows", f"{cleaning['rows_in']:,}")
    c2.metric("Clean rows", f"{cleaning['rows_out']:,}")
    c3.metric("Customers", f"{cleaning['customers']:,}")
    c4.metric("Invoices", f"{cleaning['invoices']:,}")

    with st.expander("Rows removed by each cleaning step"):
        st.dataframe(pd.DataFrame(cleaning["steps"]), hide_index=True, use_container_width=True)

    st.markdown(load_text(str(config.INSIGHTS)))
    st.subheader("Exploratory analysis")
    components.html(load_text(str(config.EDA_REPORT)), height=900, scrolling=True)


# ---------- tab 2: model comparison ----------

with tab_models:
    st.markdown(f"**Selected: {best}.** {results['selection_note']}")
    st.caption(f"Rule: {results['selection_rule']}. Test set: {results['n_test']} customers, "
               f"never used to choose the model.")

    rows = []
    for name, m in results["models"].items():
        t = m["test"]
        rows.append({
            "Model": name + (" ✓" if name == best else ""),
            "CV ROC-AUC (train)": f"{m['cv_roc_auc_mean']:.3f} ± {m['cv_roc_auc_std']:.3f}",
            "Test ROC-AUC": round(t["roc_auc"], 3), "Test F1": round(t["f1"], 3),
            "Precision": round(t["precision"], 3), "Recall": round(t["recall"], 3),
            "Accuracy": round(t["accuracy"], 3),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(f"Always predicting 'churn' would score accuracy {results['churn_rate_test']:.1%}.")

    for col, (name, m) in zip(st.columns(len(results["models"])), results["models"].items()):
        with col:
            st.subheader(name)
            cm = m["test"]["confusion_matrix"]
            st.markdown("Confusion matrix (test set)")
            st.dataframe(pd.DataFrame(
                [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                index=["Actual stay", "Actual churn"], columns=["Predicted stay", "Predicted churn"],
            ), use_container_width=True)
            st.markdown("Feature importance")
            imp = pd.Series(m["feature_importance"], name="importance")
            st.bar_chart(imp, horizontal=True, color="#257de0")


# ---------- tab 3: prediction by Customer ID ----------

with tab_predict:
    st.markdown(
        f"The model scores customers **as of the cutoff ({churn_def['cutoff_date']})**: "
        f"how likely each one was to stop buying in the next {churn_def['window_days']} days. "
        f"Because this is historical data, we can also show what really happened."
    )
    feats = load_features()
    examples = feats.sample(3, random_state=config.RANDOM_STATE)[config.ID_COLUMN].tolist()
    customer_id = st.number_input(
        "Customer ID", min_value=0, step=1, value=int(examples[0]),
        help=f"For example: {', '.join(map(str, examples))}",
    )

    status = predict.customer_status(
        int(customer_id), feats, load_purchases(),
        churn_def["cutoff_date"], churn_def["active_lookback_days"], config.ID_COLUMN,
    )
    if status["status"] != "in_population":
        st.warning(status["message"])
    else:
        bundle = load_model()
        row = feats.set_index(config.ID_COLUMN).loc[int(customer_id)]
        proba = predict.predict_proba(bundle["model"], row, config.FEATURE_COLUMNS)
        flagged = proba >= results["threshold"]
        actual = int(row[config.LABEL_COLUMN])

        c1, c2, c3 = st.columns(3)
        c1.metric("Churn probability", f"{proba:.0%}")
        c2.metric("Prediction", "Likely to churn" if flagged else "Likely to stay")
        c3.metric("What really happened", "Churned" if actual else "Came back")

        unseen = int(customer_id) in test_customer_ids()
        st.caption(
            "This customer is in the **test set**: the model never saw them during training."
            if unseen else
            "This customer is in the **training set**, so the model has seen their outcome. "
            "Test-set customers give a fairer picture."
        )

        st.markdown("**Customer profile at the cutoff** (compared with the median active customer)")
        median = feats[config.FEATURE_COLUMNS].median()
        st.dataframe(pd.DataFrame({
            "This customer": row[config.FEATURE_COLUMNS].astype(float).round(1),
            "Median customer": median.round(1),
        }), use_container_width=True)
