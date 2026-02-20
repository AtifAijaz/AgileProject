import streamlit as st
import tensorflow as tf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import tensorflow as tf
from tensorflow.keras.models import load_model
import pickle
from datetime import datetime
from data_processing import DataProcessor
from model_training import ModelTrainer
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Canada Employment Forecasting", layout="wide", page_icon="📊")

st.title("🇨🇦 Deep Learning Employment Forecasting: Canada (2020-2025)")
st.markdown("### Predicting Employment Rates across Canadian Provinces using LSTM/GRU/1D-CNN")

@st.cache_resource
def load_trained_models():
    try:
        lstm_model = load_model('models/lstm_model.h5')
        gru_model = load_model('models/gru_model.h5')
        cnn_model = load_model('models/cnn_model.h5')
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        return lstm_model, gru_model, cnn_model, scaler
    except:
        return None, None, None, None

def main():
    st.sidebar.header("⚙️ Configuration")

    mode = st.sidebar.radio("Select Mode", ["📤 Upload & Train", "📈 Forecasting Dashboard", "📊 Model Comparison"])

    if mode == "📤 Upload & Train":
        training_section()
    elif mode == "📈 Forecasting Dashboard":
        forecasting_section()
    else:
        comparison_section()

def training_section():
    st.header("📤 Data Upload & Model Training")

    uploaded_file = st.file_uploader("Upload Employment Data CSV", type=['csv'])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        st.subheader("📋 Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True)

        st.metric("Total Records", df.shape[0])
        st.metric("Features", df.shape[1])

        col1, col2 = st.columns(2)
        with col1:
            sequence_length = st.slider("Sequence Length (months)", 6, 24, 12)
        with col2:
            epochs = st.slider("Training Epochs", 10, 200, 50)

        model_type = st.selectbox("Select Model Architecture",
                                   ["LSTM", "GRU", "1D-CNN", "All Models"])

        if st.button("🚀 Start Training", type="primary"):
            with st.spinner("Processing data and training models..."):
                processor = DataProcessor(sequence_length=sequence_length)
                processed_data = processor.process_dataframe(df)

                if processed_data is not None:
                    X_train, X_val, X_test, y_train, y_val, y_test, scaler, df_pivoted = processed_data

                    st.success(f"✅ Data processed: {X_train.shape[0]} training samples")

                    trainer = ModelTrainer(sequence_length, X_train.shape[2])

                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    models_to_train = []
                    if model_type == "All Models":
                        models_to_train = ["LSTM", "GRU", "CNN"]
                    else:
                        models_to_train = [model_type]

                    results = {}
                    for idx, model_name in enumerate(models_to_train):
                        status_text.text(f"Training {model_name} model...")

                        if model_name == "LSTM":
                            model, history = trainer.train_lstm(X_train, y_train, X_val, y_val, epochs)
                        elif model_name == "GRU":
                            model, history = trainer.train_gru(X_train, y_train, X_val, y_val, epochs)
                        else:
                            model, history = trainer.train_cnn(X_train, y_train, X_val, y_val, epochs)

                        results[model_name] = {'model': model, 'history': history}
                        progress_bar.progress((idx + 1) / len(models_to_train))

                    status_text.text("✅ Training completed!")

                    trainer.save_models(results, scaler)

                    st.success("🎉 Models trained and saved successfully!")

                    for model_name, data in results.items():
                        st.subheader(f"{model_name} Training History")
                        fig = plot_training_history(data['history'])
                        st.plotly_chart(fig, use_container_width=True)

def forecasting_section():
    st.header("📈 Employment Forecasting Dashboard")

    lstm_model, gru_model, cnn_model, scaler = load_trained_models()

    if lstm_model is None:
        st.warning("⚠️ No trained models found. Please train models first in the 'Upload & Train' section.")
        return

    uploaded_file = st.file_uploader("Upload Employment Data CSV for Forecasting", type=['csv'])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        processor = DataProcessor()
        processed_data = processor.process_dataframe(df)

        if processed_data is not None:
            X_train, X_val, X_test, y_train, y_val, y_test, scaler, df_pivoted = processed_data

            st.sidebar.subheader("🎯 Forecasting Options")
            model_choice = st.sidebar.selectbox("Select Model", ["LSTM", "GRU", "1D-CNN"])
            forecast_months = st.sidebar.slider("Forecast Horizon (months)", 1, 24, 12)

            provinces = ['Alberta', 'British_Columbia', 'Manitoba', 'New_Brunswick',
                        'Newfoundland_and_Labrador', 'Nova_Scotia', 'Ontario',
                        'Prince_Edward_Island', 'Quebec', 'Saskatchewan']

            selected_province = st.sidebar.selectbox("Select Province", provinces)

            if st.sidebar.button("🔮 Generate Forecast", type="primary"):
                with st.spinner("Generating forecasts..."):
                    if model_choice == "LSTM":
                        model = lstm_model
                    elif model_choice == "GRU":
                        model = gru_model
                    else:
                        model = cnn_model

                    predictions = model.predict(X_test)
                    predictions_original = scaler.inverse_transform(predictions)
                    y_test_original = scaler.inverse_transform(y_test)

                    metrics_cols = [col for col in df_pivoted.columns if selected_province in col]

                    st.subheader(f"📊 {selected_province.replace('_', ' ')} Employment Forecasts")

                    fig = make_subplots(rows=2, cols=2,
                                       subplot_titles=("Full-Time Male", "Full-Time Female",
                                                     "Part-Time Male", "Part-Time Female"))

                    metric_names = ['FT_M', 'FT_F', 'PT_M', 'PT_F']
                    positions = [(1,1), (1,2), (2,1), (2,2)]

                    for metric, pos in zip(metric_names, positions):
                        col_name = f"{selected_province}_{metric}"
                        if col_name in df_pivoted.columns:
                            col_idx = df_pivoted.columns.get_loc(col_name)

                            actual_values = y_test_original[:, col_idx]
                            predicted_values = predictions_original[:, col_idx]

                            fig.add_trace(
                                go.Scatter(y=actual_values, mode='lines', name='Actual',
                                         line=dict(color='blue', width=2)),
                                row=pos[0], col=pos[1]
                            )
                            fig.add_trace(
                                go.Scatter(y=predicted_values, mode='lines', name='Predicted',
                                         line=dict(color='red', width=2, dash='dash')),
                                row=pos[0], col=pos[1]
                            )

                    fig.update_layout(height=700, showlegend=True, title_text=f"{model_choice} Model Predictions")
                    st.plotly_chart(fig, use_container_width=True)

                    st.subheader("📈 Performance Metrics")
                    display_metrics(y_test_original, predictions_original, df_pivoted.columns, selected_province)

def comparison_section():
    st.header("📊 Model Performance Comparison")

    lstm_model, gru_model, cnn_model, scaler = load_trained_models()

    if lstm_model is None:
        st.warning("⚠️ No trained models found. Please train models first.")
        return

    st.info("Upload your test dataset to compare model performances")

    uploaded_file = st.file_uploader("Upload Test Data CSV", type=['csv'])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        processor = DataProcessor()
        processed_data = processor.process_dataframe(df)

        if processed_data is not None:
            X_train, X_val, X_test, y_train, y_val, y_test, scaler, df_pivoted = processed_data

            if st.button("🔍 Compare Models", type="primary"):
                with st.spinner("Evaluating all models..."):
                    models = {
                        'LSTM': lstm_model,
                        'GRU': gru_model,
                        '1D-CNN': cnn_model
                    }

                    comparison_data = []

                    for model_name, model in models.items():
                        predictions = model.predict(X_test, verbose=0)
                        predictions_original = scaler.inverse_transform(predictions)
                        y_test_original = scaler.inverse_transform(y_test)

                        mse = np.mean((y_test_original - predictions_original) ** 2)
                        mae = np.mean(np.abs(y_test_original - predictions_original))
                        rmse = np.sqrt(mse)

                        comparison_data.append({
                            'Model': model_name,
                            'MSE': f"{mse:.2f}",
                            'MAE': f"{mae:.2f}",
                            'RMSE': f"{rmse:.2f}"
                        })

                    comparison_df = pd.DataFrame(comparison_data)

                    st.subheader("📊 Model Comparison Table")
                    st.dataframe(comparison_df, use_container_width=True)

                    st.subheader("📉 Visual Comparison")
                    fig = go.Figure()

                    metrics = ['MAE', 'RMSE']
                    for metric in metrics:
                        values = [float(row[metric]) for row in comparison_data]
                        fig.add_trace(go.Bar(name=metric, x=[d['Model'] for d in comparison_data], y=values))

                    fig.update_layout(barmode='group', title="Model Performance Comparison",
                                     xaxis_title="Model", yaxis_title="Error Value",
                                     height=500)
                    st.plotly_chart(fig, use_container_width=True)

def plot_training_history(history):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Loss", "Validation Loss"))

    fig.add_trace(
        go.Scatter(y=history.history['loss'], mode='lines', name='Training Loss',
                  line=dict(color='blue', width=2)),
        row=1, col=1
    )

    fig.add_trace(
        go.Scatter(y=history.history['val_loss'], mode='lines', name='Validation Loss',
                  line=dict(color='red', width=2)),
        row=1, col=2
    )

    fig.update_layout(height=400, showlegend=True)
    return fig

def display_metrics(y_true, y_pred, columns, province):
    metrics_cols = [col for col in columns if province in col]

    col1, col2, col3 = st.columns(3)

    overall_mse = np.mean((y_true - y_pred) ** 2)
    overall_mae = np.mean(np.abs(y_true - y_pred))
    overall_rmse = np.sqrt(overall_mse)

    col1.metric("Mean Squared Error (MSE)", f"{overall_mse:.2f}")
    col2.metric("Mean Absolute Error (MAE)", f"{overall_mae:.2f}")
    col3.metric("Root Mean Squared Error (RMSE)", f"{overall_rmse:.2f}")

if __name__ == "__main__":
    main()
