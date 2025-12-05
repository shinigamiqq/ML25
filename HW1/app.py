import streamlit as st
import pandas as pd
import plotly.express as px
import pickle
from pathlib import Path

st.set_page_config(page_title="Car Price Prediction", layout="wide")

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "linear_model.pkl"
FEATURES_PATH = MODEL_DIR / "feature_names.pkl"

@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(FEATURES_PATH, "rb") as f:
        feature_names = pickle.load(f)
    return model, feature_names


def prepare_features(df, feature_names):
    df_proc = df.copy()

    for col in df_proc.columns:
        if df_proc[col].dtype == "object":
            df_proc[col] = df_proc[col].astype(str)

    for col in feature_names:
        if col not in df_proc.columns:
            df_proc[col] = 0

    return df_proc[feature_names]


try:
    model, feature_names = load_model()
except Exception as e:
    st.error(f"Ошибка загрузки модели: {e}")
    st.stop()

st.title("Предсказание цены автомобиля")

st.header("EDA. Исследовательский анализ данных")

uploaded_file = st.file_uploader("Загрузите CSV файл с данными", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("Предварительный просмотр данных:")
    st.dataframe(df.head())

    num_cols = df.select_dtypes(include=["int64", "float64"]).columns

    st.subheader("Гистограммы числовых признаков")
    for col in num_cols:
        fig = px.histogram(df, x=col, nbins=30, title=f"Гистограмма {col}")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Boxplot для числовых признаков")
    for col in num_cols:
        fig = px.box(df, y=col, title=f"Boxplot {col}")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Матрица корреляций")
    corr = df[num_cols].corr()
    fig = px.imshow(corr, text_auto=True, title="Корреляционная матрица")
    st.plotly_chart(fig, use_container_width=True)

else:
    st.info("Загрузите файл, чтобы увидеть EDA.")
    st.stop()


st.header("Предсказание цены из CSV")

if uploaded_file:
    try:
        X = prepare_features(df, feature_names)
        preds = model.predict(X)
        df["predicted_price"] = preds

        st.subheader("Результаты предсказания")
        st.dataframe(df[["predicted_price"]])

        fig = px.histogram(df, x="predicted_price", nbins=40,
                           title="Распределение предсказанных цен")
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Ошибка при прогнозировании: {e}")

st.header("Веса обученной модели")

coef_df = pd.DataFrame({
    "feature": feature_names,
    "weight": model.coef_
}).sort_values("weight")

fig = px.bar(coef_df, x="weight", y="feature",
             orientation="h", title="Веса модели")

st.plotly_chart(fig, use_container_width=True)

st.header("Сделать предсказание вручную")

input_data = {}

with st.form("manual_input"):
    col1, col2 = st.columns(2)
    for i, col in enumerate(feature_names):
        with (col1 if i % 2 == 0 else col2):
            if df[col].dtype == "object":
                unique_vals = df[col].astype(str).unique().tolist()
                input_data[col] = st.selectbox(col, unique_vals)
            else:
                default = float(df[col].median()) if col in df else 0.0
                input_data[col] = st.number_input(col, value=default)

    submit_manual = st.form_submit_button("Предсказать")

if submit_manual:
    inp_df = pd.DataFrame([input_data])
    prepared = prepare_features(inp_df, feature_names)
    pred_price = model.predict(prepared)[0]

    st.success(f"Предсказанная цена: **{pred_price:,.0f} ₽**")
