"""
Project 30 - Health Insurance Premium Prediction  |  INT315 Cluster Computing
Streamlit dashboard on top of the PySpark / Spark MLlib pipeline used in the notebook and report.

Run:   streamlit run app.py
Needs: insurance.csv next to this file (it is downloaded automatically if missing).
"""
import os
import urllib.request

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.stat import Correlation
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

st.set_page_config(page_title="Insurance Premium Prediction (PySpark)", page_icon="🩺", layout="wide")

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "insurance.csv")
CSV_URL = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
KAGGLE_URL = "https://www.kaggle.com/datasets/mirichoi0218/insurance"

NUM = ["age", "bmi", "children"]
CAT = ["sex", "smoker", "region"]
FS1_NUM, FS1_CAT = ["age", "bmi", "children"], ["sex", "smoker", "region"]
FS2_NUM = ["age", "bmi", "children", "age_sq", "smoker_bmi", "smoker_obese", "smoker_age"]
FS2_CAT = ["sex", "smoker", "region", "bmi_cat"]
MISS_RATES = {"age": 0.03, "sex": 0.02, "bmi": 0.06, "children": 0.05, "smoker": 0.04, "region": 0.05}
# ----------------------------------------------------------------------------- Spark helpers
@st.cache_resource(show_spinner="Starting Spark session ...")
def get_spark():
    spark = (SparkSession.builder.master("local[*]").appName("Project30_Dashboard")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.driver.memory", "2g")
             .config("spark.ui.enabled", "false")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def add_features(d):
    return (d.withColumn("smoker_flag", (F.col("smoker") == "yes").cast("double"))
             .withColumn("obese", (F.col("bmi") >= 30).cast("double"))
             .withColumn("age_sq", F.col("age") ** 2)
             .withColumn("smoker_bmi", F.col("smoker_flag") * F.col("bmi"))
             .withColumn("smoker_obese", F.col("smoker_flag") * F.col("obese"))
             .withColumn("smoker_age", F.col("smoker_flag") * F.col("age"))
             .withColumn("bmi_cat", F.when(F.col("bmi") < 18.5, "underweight")
                                     .when(F.col("bmi") < 25, "normal")
                                     .when(F.col("bmi") < 30, "overweight").otherwise("obese"))
             .withColumn("log_charges", F.log("charges")))


def build_stages(num_cols, cat_cols):
    idx = [StringIndexer(inputCol=c, outputCol=c + "_idx") for c in cat_cols]
    ohe = OneHotEncoder(inputCols=[c + "_idx" for c in cat_cols], outputCols=[c + "_vec" for c in cat_cols])
    asm = VectorAssembler(inputCols=num_cols + [c + "_vec" for c in cat_cols], outputCol="features")
    return idx + [ohe, asm]


def impute(df, num_strategy="median", cat_strategy="mode"):
    out = df
    for c in NUM:
        out = out.withColumn(c, F.col(c).cast("double"))
    imp = Imputer(strategy=num_strategy, inputCols=NUM, outputCols=[c + "_imp" for c in NUM]).fit(out)
    out = imp.transform(out)
    for c in NUM:
        out = out.drop(c).withColumnRenamed(c + "_imp", c)
    fill = {}
    for c in CAT:
        if cat_strategy == "mode":
            fill[c] = (out.filter(F.col(c).isNotNull()).groupBy(c).count().orderBy(F.desc("count")).first()[0])
        else:
            fill[c] = "unknown"
    return out.fillna(fill)


def inject_nulls(truth, rate_scale=1.0, seed=SEED):
    dirty = truth
    for i, (c, p) in enumerate(MISS_RATES.items()):
        dt = dict(truth.dtypes)[c]
        dirty = dirty.withColumn(c, F.when(F.rand(seed + i) < p * rate_scale, F.lit(None).cast(dt)).otherwise(F.col(c)))
    return dirty


def evaluate(pred_df, label="charges", pred="prediction"):
    ev = lambda m: RegressionEvaluator(labelCol=label, predictionCol=pred, metricName=m).evaluate(pred_df)
    return {"RMSE": ev("rmse"), "R2": ev("r2"), "MAE": ev("mae")}


def feature_names(d, col="features"):
    attrs = d.schema[col].metadata["ml_attr"]["attrs"]
    flat = [a for k in attrs for a in attrs[k]]
    return [a["name"] for a in sorted(flat, key=lambda a: a["idx"])]
# ----------------------------------------------------------------------------- data + models (cached)
@st.cache_resource(show_spinner="Loading data into Spark and cleaning it ...")
def load_data():
    spark = get_spark()
    if not os.path.exists(CSV):
        urllib.request.urlretrieve(CSV_URL, CSV)
    schema = StructType([
        StructField("age", IntegerType()), StructField("sex", StringType()),
        StructField("bmi", DoubleType()), StructField("children", IntegerType()),
        StructField("smoker", StringType()), StructField("region", StringType()),
        StructField("charges", DoubleType())])
    raw = spark.read.csv(CSV, header=True, schema=schema)
    truth = raw.dropDuplicates().withColumn("id", F.monotonically_increasing_id()).cache()
    dirty = inject_nulls(truth).cache()
    clean = impute(dirty, "median", "mode").drop("id")
    for c in NUM:
        clean = clean.withColumn(c, F.col(c).cast("double"))
    dfe = add_features(clean).cache()
    dfe.createOrReplaceTempView("insurance")
    n_raw = raw.count()
    return {"raw_rows": n_raw, "truth": truth, "dirty": dirty, "df": dfe}


@st.cache_resource(show_spinner="Training Linear Regression models in Spark ...")
def train_models():
    d = load_data()
    dfe = d["df"]
    train, test = dfe.randomSplit([0.8, 0.2], seed=SEED)
    train.cache(); test.cache()

    mean_tr = train.agg(F.avg("charges")).first()[0]
    base_pred = test.withColumn("prediction", F.lit(mean_tr))
    m1 = Pipeline(stages=build_stages(FS1_NUM, FS1_CAT) +
                  [LinearRegression(featuresCol="features", labelCol="charges")]).fit(train)
    m2 = Pipeline(stages=build_stages(FS2_NUM, FS2_CAT) +
                  [LinearRegression(featuresCol="features", labelCol="charges")]).fit(train)
    p1, p2 = m1.transform(test), m2.transform(test)

    metrics = {"Baseline (mean)": evaluate(base_pred),
               "LR-1 basic features": evaluate(p1),
               "LR-2 + interactions": evaluate(p2)}

    test_pdf = p2.select("age", "sex", "bmi", "children", "smoker", "region", "charges",
                         F.col("prediction").alias("pred_lr2")).toPandas()
    test_pdf["pred_lr1"] = p1.select("prediction").toPandas()["prediction"].values
    test_pdf["pred_base"] = mean_tr

    # coefficient table for LR-1 with regression-summary statistics
    lrm = m1.stages[-1]
    names = feature_names(m1.transform(train.limit(5)))
    coef = pd.DataFrame({"feature": names + ["intercept"],
                         "coefficient": list(lrm.coefficients.toArray()) + [lrm.intercept]})
    try:
        s = lrm.summary
        coef["std_error"] = s.coefficientStandardErrors
        coef["t_value"] = s.tValues
        coef["p_value"] = s.pValues
    except Exception:
        pass
    return {"m1": m1, "m2": m2, "metrics": metrics, "test": test_pdf, "coef": coef,
            "n_train": train.count(), "n_test": test.count()}


@st.cache_data(show_spinner=False)
def pdf_all():
    return load_data()["df"].select("age", "sex", "bmi", "children", "smoker", "region", "charges").toPandas()
# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("🩺 Premium Prediction")
st.sidebar.caption("INT315 Cluster Computing · Project 30")
st.sidebar.markdown("**Sairaj Gupta** · Reg. 12322496  \nSection 423HK · Roll 30")
st.sidebar.divider()
st.sidebar.markdown(f"Dataset: [Medical Cost Personal Datasets (Kaggle)]({KAGGLE_URL})")

data = load_data()
models = train_models()
spark = get_spark()
full = pdf_all()

st.sidebar.divider()
st.sidebar.subheader("Filters (Explore tab)")
age_rng = st.sidebar.slider("Age", 18, 64, (18, 64))
bmi_rng = st.sidebar.slider("BMI", 15.0, 54.0, (15.0, 54.0))
sel_smoker = st.sidebar.multiselect("Smoker", ["yes", "no"], default=["yes", "no"])
sel_region = st.sidebar.multiselect("Region", sorted(full.region.unique()), default=sorted(full.region.unique()))
sel_sex = st.sidebar.multiselect("Sex", ["female", "male"], default=["female", "male"])

st.title("Health Insurance Premium Prediction")
st.caption("PySpark + Spark MLlib Linear Regression · all numbers on this dashboard are computed by Spark")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Overview", "🔎 Explore (Spark SQL)", "🤖 Model results", "💰 Premium calculator", "🧪 Missing-value lab"])
# ----------------------------------------------------------------------------- 1 overview
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers (after de-duplication)", f"{len(full):,}")
    c2.metric("Average premium", f"${full.charges.mean():,.0f}")
    c3.metric("Smokers", f"{(full.smoker == 'yes').mean():.0%}")
    c4.metric("Best model R²", f"{models['metrics']['LR-2 + interactions']['R2']:.3f}")

    st.markdown(
        "**Pipeline:** load CSV into a Spark DataFrame → remove duplicate → inject random missing values "
        "(~23 % of rows affected, as in the report) → median / mode imputation with Spark ML `Imputer` → "
        "feature engineering → `StringIndexer` + `OneHotEncoder` + `VectorAssembler` → `LinearRegression` → "
        "RMSE / R² / MAE on a held-out 20 % test set.")
    st.info("The public dataset has no income or policy-type columns and no missing values. Nulls were injected "
            "on purpose to demonstrate data cleaning; `smoker`, `region`, `sex` and `children` stand in for "
            "policy / risk information.")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Data preview")
        st.dataframe(full.head(15), width="stretch", hide_index=True)
    with right:
        st.subheader("Spark schema")
        st.code("\n".join(f"{n}: {t}" for n, t in data["df"].select(*full.columns).dtypes), language="text")
        st.caption(f"Raw file: {data['raw_rows']:,} rows · train {models['n_train']:,} / test {models['n_test']:,}")

    st.subheader("Missing values injected into the raw copy")
    n = data["dirty"].count()
    nulls = data["dirty"].select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in MISS_RATES]).toPandas().T
    nulls.columns = ["missing_count"]
    nulls["missing_%"] = (nulls.missing_count / n * 100).round(2)
    a, b = st.columns([1, 2])
    a.dataframe(nulls, width="stretch")
    b.bar_chart(nulls["missing_%"])
# ----------------------------------------------------------------------------- 2 explore
with tab2:
    flt = ((full.age.between(*age_rng)) & (full.bmi.between(*bmi_rng)) &
           (full.smoker.isin(sel_smoker)) & (full.region.isin(sel_region)) & (full.sex.isin(sel_sex)))
    sub = full[flt]
    st.markdown(f"**{len(sub):,} customers match the filters** · average premium "
                f"**${sub.charges.mean():,.0f}**" if len(sub) else "No customers match the filters.")
    if len(sub):
        a, b = st.columns(2)
        with a:
            st.subheader("Average premium by group")
            by = st.selectbox("Group by", ["smoker", "region", "sex", "children"], key="grp")
            g = sub.groupby(by, as_index=False).charges.mean().rename(columns={"charges": "avg_premium"})
            st.altair_chart(alt.Chart(g).mark_bar().encode(
                x=alt.X(f"{by}:N", sort="-y"), y="avg_premium:Q", tooltip=[by, alt.Tooltip("avg_premium:Q", format=",.0f")],
                color=alt.Color(f"{by}:N", legend=None)).properties(height=300), width="stretch")
        with b:
            st.subheader("Premium distribution")
            st.altair_chart(alt.Chart(sub).mark_bar().encode(
                x=alt.X("charges:Q", bin=alt.Bin(maxbins=30), title="premium ($)"), y="count()",
                color=alt.Color("smoker:N")).properties(height=300), width="stretch")
        a, b = st.columns(2)
        with a:
            st.subheader("Age vs premium")
            st.altair_chart(alt.Chart(sub).mark_circle(size=40, opacity=0.6).encode(
                x="age:Q", y="charges:Q", color="smoker:N",
                tooltip=["age", "bmi", "smoker", "region", alt.Tooltip("charges:Q", format=",.0f")]
            ).properties(height=330).interactive(), width="stretch")
        with b:
            st.subheader("BMI vs premium")
            st.altair_chart(alt.Chart(sub).mark_circle(size=40, opacity=0.6).encode(
                x="bmi:Q", y="charges:Q", color="smoker:N",
                tooltip=["age", "bmi", "smoker", "region", alt.Tooltip("charges:Q", format=",.0f")]
            ).properties(height=330).interactive(), width="stretch")
        st.caption("Notice the jump for smokers once BMI reaches about 30 — this is why the interaction feature "
                   "`smoker × obese` improves the model.")

    st.subheader("Correlation heat-map (Spark ML `Correlation`)")
    cdf = (data["df"].withColumn("smoker_flag", (F.col("smoker") == "yes").cast("double"))
           .withColumn("sex_male", (F.col("sex") == "male").cast("double")))
    cols = ["age", "bmi", "children", "smoker_flag", "sex_male", "charges"]
    vec = VectorAssembler(inputCols=cols, outputCol="v").transform(cdf).select("v")
    cm = pd.DataFrame(Correlation.corr(vec, "v", "pearson").head()[0].toArray(), index=cols, columns=cols)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig, width="content")

    st.subheader("Try your own Spark SQL query")
    st.caption("The data is registered as the temporary view `insurance` "
               "(columns: age, sex, bmi, children, smoker, region, charges, plus engineered columns). SELECT queries only.")
    q = st.text_area("SQL", value="SELECT smoker, region, COUNT(*) AS customers, ROUND(AVG(charges),0) AS avg_premium\n"
                                  "FROM insurance\nGROUP BY smoker, region\nORDER BY avg_premium DESC", height=130)
    if st.button("Run query"):
        if not q.strip().lower().startswith("select") or ";" in q.strip().rstrip(";"):
            st.error("Only a single SELECT statement is allowed.")
        else:
            try:
                st.dataframe(spark.sql(q.rstrip().rstrip(";")).limit(500).toPandas(), width="stretch", hide_index=True)
            except Exception as e:  # noqa: BLE001
                st.error(f"Query failed: {str(e).splitlines()[0]}")
# ----------------------------------------------------------------------------- 3 model results
with tab3:
    st.subheader("Test-set metrics (274 unseen customers)" if models["n_test"] == 274
                 else f"Test-set metrics ({models['n_test']} unseen customers)")
    mt = pd.DataFrame(models["metrics"]).T.round(4)
    st.dataframe(mt, width="stretch")
    ca, cb = st.columns(2)
    ca.altair_chart(alt.Chart(mt.reset_index().rename(columns={"index": "model"})).mark_bar().encode(
        y=alt.Y("model:N", sort="x", title=None), x=alt.X("RMSE:Q", title="RMSE ($) — lower is better"),
        color=alt.Color("model:N", legend=None)).properties(height=200), width="stretch")
    cb.altair_chart(alt.Chart(mt.reset_index().rename(columns={"index": "model"})).mark_bar().encode(
        y=alt.Y("model:N", sort="-x", title=None), x=alt.X("R2:Q", title="R² — higher is better"),
        color=alt.Color("model:N", legend=None)).properties(height=200), width="stretch")
    base_rmse = models["metrics"]["Baseline (mean)"]["RMSE"]
    lr1_rmse = models["metrics"]["LR-1 basic features"]["RMSE"]
    lr2_rmse = models["metrics"]["LR-2 + interactions"]["RMSE"]
    st.success(f"Basic Linear Regression cuts the error by {1 - lr1_rmse / base_rmse:.0%} versus the mean baseline; "
               f"adding the smoker × obesity interaction cuts RMSE a further {1 - lr2_rmse / lr1_rmse:.0%}.")

    st.subheader("Actual vs predicted premium")
    which = st.radio("Model", ["LR-2 + interactions", "LR-1 basic features"], horizontal=True)
    col = "pred_lr2" if which.startswith("LR-2") else "pred_lr1"
    t = models["test"].rename(columns={col: "predicted"})
    lim = float(max(t.charges.max(), t.predicted.max()) * 1.05)
    pts = alt.Chart(t).mark_circle(size=55, opacity=0.7).encode(
        x=alt.X("charges:Q", title="Actual premium ($)", scale=alt.Scale(domain=[0, lim])),
        y=alt.Y("predicted:Q", title="Predicted premium ($)", scale=alt.Scale(domain=[0, lim])),
        color="smoker:N", tooltip=["age", "bmi", "smoker", "region", alt.Tooltip("charges:Q", format=",.0f"),
                                   alt.Tooltip("predicted:Q", format=",.0f")])
    line = alt.Chart(pd.DataFrame({"x": [0, lim], "y": [0, lim]})).mark_line(color="red", strokeDash=[6, 4]).encode(x="x", y="y")
    st.altair_chart((pts + line).properties(height=450).interactive(), width="stretch")
    st.caption("Points on the red dashed line are perfect predictions.")

    a, b = st.columns(2)
    with a:
        st.subheader("Residuals")
        r = t.assign(residual=t.charges - t.predicted)
        st.altair_chart(alt.Chart(r).mark_bar().encode(
            x=alt.X("residual:Q", bin=alt.Bin(maxbins=40), title="actual − predicted ($)"), y="count()"
        ).properties(height=280), width="stretch")
    with b:
        st.subheader("Error by segment")
        r["abs_err"] = r.residual.abs(); r["sq_err"] = r.residual ** 2
        seg = (r.groupby("smoker").agg(n=("charges", "size"), RMSE=("sq_err", lambda s: np.sqrt(s.mean())),
                                       MAE=("abs_err", "mean"), avg_premium=("charges", "mean")).round(0))
        st.dataframe(seg, width="stretch")

    st.subheader("LR-1 coefficients (Spark regression summary)")
    st.dataframe(models["coef"].round(4), width="stretch", hide_index=True)
    st.caption("Reference levels: female, northwest, and the dropped smoker dummy (so `smoker_vec_no` is negative: "
               "a non-smoker pays less than a smoker).")
# ----------------------------------------------------------------------------- 4 calculator
with tab4:
    st.subheader("Premium calculator")
    st.caption("Uses the saved Spark pipelines (encoders + regression). LR-2 is the more accurate model.")
    with st.form("quote"):
        c1, c2, c3 = st.columns(3)
        age = c1.slider("Age", 18, 64, 35)
        bmi = c2.slider("BMI", 15.0, 54.0, 27.0, 0.1)
        children = c3.slider("Children", 0, 5, 1)
        c4, c5, c6 = st.columns(3)
        sex = c4.selectbox("Sex", ["female", "male"])
        smoker = c5.radio("Smoker", ["no", "yes"], horizontal=True)
        region = c6.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])
        go = st.form_submit_button("Estimate premium")

    def predict_rows(rows):
        sdf = spark.createDataFrame(pd.DataFrame(rows).astype({"age": float, "bmi": float, "children": float}))
        sdf = add_features(sdf.withColumn("charges", F.lit(1.0)))
        p1 = models["m1"].transform(sdf).select("prediction").toPandas()["prediction"].values
        p2 = models["m2"].transform(sdf).select("prediction").toPandas()["prediction"].values
        return p1, p2

    if go:
        p1, p2 = predict_rows([{"age": age, "sex": sex, "bmi": bmi, "children": children, "smoker": smoker, "region": region}])
        peers = full[(full.smoker == smoker) & (full.age.between(age - 5, age + 5))]
        a, b, c = st.columns(3)
        a.metric("Estimated premium (LR-2)", f"${max(p2[0], 0):,.0f}")
        b.metric("Basic model (LR-1)", f"${max(p1[0], 0):,.0f}")
        c.metric("Average of similar customers", f"${peers.charges.mean():,.0f}",
                 help=f"{len(peers)} customers with the same smoking status and age within ±5 years")
        st.caption(f"Typical error of LR-2 on unseen customers is about ±${models['metrics']['LR-2 + interactions']['RMSE']:,.0f} (RMSE).")

        st.subheader("What-if: how BMI changes this customer's premium")
        grid = np.round(np.arange(16, 50.1, 1.0), 1)
        rows = [{"age": age, "sex": sex, "bmi": float(x), "children": children, "smoker": s, "region": region}
                for s in ["no", "yes"] for x in grid]
        _, pp = predict_rows(rows)
        wf = pd.DataFrame({"bmi": np.tile(grid, 2), "smoker": ["no"] * len(grid) + ["yes"] * len(grid), "premium": pp})
        st.altair_chart(alt.Chart(wf).mark_line(point=True).encode(
            x="bmi:Q", y=alt.Y("premium:Q", title="predicted premium ($)"), color="smoker:N",
            tooltip=["bmi", "smoker", alt.Tooltip("premium:Q", format=",.0f")]).properties(height=330), width="stretch")
        st.caption("The gap between the lines widens after BMI 30 — the smoker × obesity effect found in the analysis.")
# ----------------------------------------------------------------------------- 5 missing-value lab
with tab5:
    st.subheader("Missing-value lab")
    st.caption("Corrupt the clean data with random nulls, clean it with a chosen strategy, train a basic Linear Regression "
               "in Spark and score it on a clean hold-out set (20 % of rows).")
    c1, c2 = st.columns(2)
    scale = c1.slider("Amount of missing data (1.0× = the rates used in the report, ~23 % of rows affected)", 0.0, 4.0, 1.0, 0.5)
    strat = c2.selectbox("Cleaning strategy", ["Drop rows with nulls", "Median / mode imputation", "Mean / 'unknown' category"])
    if "lab_runs" not in st.session_state:
        st.session_state.lab_runs = []
    if st.button("Run experiment"):
        truth = data["truth"]
        dirty = inject_nulls(truth, rate_scale=scale)
        is_test = (F.col("id") % 5 == 0)
        test_truth = truth.filter(is_test)
        for c in NUM:
            test_truth = test_truth.withColumn(c, F.col(c).cast("double"))
        train_d = dirty.filter(~is_test)
        if strat.startswith("Drop"):
            train_d = train_d.dropna()
            for c in NUM:
                train_d = train_d.withColumn(c, F.col(c).cast("double"))
        elif strat.startswith("Median"):
            train_d = impute(train_d, "median", "mode")
        else:
            train_d = impute(train_d, "mean", "unknown")
        n_train = train_d.count()
        if n_train < 50:
            st.warning("Too few rows left to train a model with this setting.")
        else:
            with st.spinner("Training in Spark ..."):
                m = Pipeline(stages=build_stages(FS1_NUM, FS1_CAT) +
                             [LinearRegression(featuresCol="features", labelCol="charges")]).fit(train_d)
                res = evaluate(m.transform(test_truth))
            st.session_state.lab_runs.append({"missing × rate": scale, "strategy": strat, "training_rows": n_train, **res})
    if st.session_state.lab_runs:
        st.dataframe(pd.DataFrame(st.session_state.lab_runs).round(4), width="stretch", hide_index=True)
        if st.button("Clear results"):
            st.session_state.lab_runs = []
            st.rerun()
        st.caption("With randomly missing data, all strategies score about the same on this small linear model; "
                   "imputation mainly matters because it keeps more training rows and is safer when missingness is not random.")
    else:
        st.info("Pick a setting and press **Run experiment**. Run several to compare strategies.")

st.divider()
st.caption("INT315 Cluster Computing · Project 30 · Sairaj Gupta (12322496) · Spark MLlib · "
           f"Data: [Kaggle — Medical Cost Personal Datasets]({KAGGLE_URL})")
