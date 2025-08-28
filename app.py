import streamlit as st
import pandas as pd
import joblib
import json
import plotly.express as px
import numpy as np

st.set_page_config(layout="wide")

# --- 1. LOAD ALL ASSETS (MODELS, SCALERS, COLUMNS) ---
@st.cache_resource
def load_assets():
    """Loads all 6 necessary files for both models."""
    try:
        assets = {
            "model_A": joblib.load('model_A.pkl'),
            "scaler_A": joblib.load('scaler_A.pkl'),
            "model_B": joblib.load('model_B.pkl'),
            "scaler_B": joblib.load('scaler_B.pkl'),
        }
        with open('columns_A.json', 'r') as f:
            assets["columns_A"] = json.load(f)
        with open('columns_B.json', 'r') as f:
            assets["columns_B"] = json.load(f)
        return assets
    except FileNotFoundError as e:
        st.error(f"Error loading assets: {e}. Please ensure all 6 asset files are in the directory.")
        return None

assets = load_assets()

# --- 2. USER INTERFACE (SIDEBAR FOR INPUTS) ---
st.sidebar.header("🎓 Enter Student Profile")
def user_input_features():
    stream_options = ['Computer Science and Engineering', 'Electronics and Communication Engineering', 'Information Technology', 'Mechanical Engineering', 'Electrical Engineering', 'Civil Engineering']
    board_options = list(set([col.split('_')[-1] for col in assets["columns_B"] if 'board' in col]))

    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    stream = st.sidebar.selectbox("Stream", stream_options)
    tenth_board = st.sidebar.selectbox("10th Board", board_options)
    twelfth_board = st.sidebar.selectbox("12th Board", board_options)
    tenth_marks = st.sidebar.slider("10th Marks (%)", 0.0, 100.0, 85.0)
    twelfth_marks = st.sidebar.slider("12th Marks (%)", 0.0, 100.0, 88.0)
    cgpa = st.sidebar.slider("CGPA (out of 10)", 0.0, 10.0, 8.5)
    internships = st.sidebar.selectbox("Internships", ["Yes", "No"])
    training = st.sidebar.selectbox("Technical Training", ["Yes", "No"])
    backlog = st.sidebar.selectbox("Backlog in 5th Sem", ["No", "Yes"])
    tech_course = st.sidebar.selectbox("Completed Technical Course", ["Yes", "No"])
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("Soft Skill Features")
    innovative_project = st.sidebar.selectbox("Innovative Project Done?", ["Yes", "No"])
    communication_level = st.sidebar.slider("Communication Level (1=Poor, 5=Excellent)", 1, 5, 3)

    user_data = {
        'Gender': 1 if gender == 'Male' else 0, '10th marks': tenth_marks, '12th marks': twelfth_marks, 'Cgpa': cgpa,
        'Internships(Y/N)': 1 if internships == 'Yes' else 0, 'Training(Y/N)': 1 if training == 'Yes' else 0,
        'Backlog in 5th sem': 0 if backlog == 'No' else 1, 'Technical Course(Y/N)': 1 if tech_course == 'Yes' else 0,
        'Innovative Project(Y/N)': 1 if innovative_project == 'Yes' else 0, 'Communication level': communication_level,
        'Stream': stream, '10th board': tenth_board, '12th board': twelfth_board
    }
    return pd.DataFrame([user_data])

input_df = user_input_features()

def preprocess_for_model(df, model_columns):
    """Prepares the user input dataframe for a specific model's requirements."""
    processed_df = pd.DataFrame(columns=model_columns)
    processed_df.loc[0] = 0

    for col in processed_df.columns:
        if col in df.columns:
            processed_df[col] = df[col].values[0]

    if f"Stream_{df['Stream'].values[0]}" in processed_df.columns:
        processed_df[f"Stream_{df['Stream'].values[0]}"] = 1
    if f"10th_board_{df['10th board'].values[0]}" in processed_df.columns:
        processed_df[f"10th_board_{df['10th board'].values[0]}"] = 1
    if f"12th_board_{df['12th board'].values[0]}" in processed_df.columns:
        processed_df[f"12th_board_{df['12th board'].values[0]}"] = 1
        
    return processed_df.astype(float)

# --- 3. MAIN PAGE LAYOUT (TITLE AND TABS) ---
st.title("The Impact of Soft Skills on Placement Prediction")
st.markdown("This application demonstrates how including **soft skills** can improve the accuracy of student job placement predictions using Logistic Regression models.")

tab1, tab2 = st.tabs(["**🚀 Live Prediction Demo**", "**📊 Model Performance Analysis**"])

# --- TAB 1: LIVE PREDICTION ---
with tab1:
    st.header("Live Prediction Comparison")
    if assets and st.sidebar.button("Predict Placement"):
        # --- MODEL A PREDICTION (ACADEMIC/TECH ONLY) ---
        df_A = preprocess_for_model(input_df.copy(), assets["columns_A"])
        scaled_A = assets["scaler_A"].transform(df_A)
        prediction_A = assets["model_A"].predict(scaled_A)[0]
        proba_A = assets["model_A"].predict_proba(scaled_A)[0]

        # --- MODEL B PREDICTION (WITH SOFT SKILLS) ---
        df_B = preprocess_for_model(input_df.copy(), assets["columns_B"])
        scaled_B = assets["scaler_B"].transform(df_B)
        prediction_B = assets["model_B"].predict(scaled_B)[0]
        proba_B = assets["model_B"].predict_proba(scaled_B)[0]

        # --- DISPLAY RESULTS SIDE-BY-SIDE ---
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Model A: Academic & Technical Only")
            if prediction_A == 1: st.success("Predicted: **Placed**")
            else: st.error("Predicted: **Not Placed**")
            st.metric("Confidence", f"{proba_A[prediction_A]*100:.2f}%")
            st.progress(proba_A[prediction_A])

        with col2:
            st.subheader("Model B: With Soft Skills")
            if prediction_B == 1: st.success("Predicted: **Placed**")
            else: st.error("Predicted: **Not Placed**")
            st.metric("Confidence", f"{proba_B[prediction_B]*100:.2f}%")
            st.progress(proba_B[prediction_B])

        if prediction_A != prediction_B:
            st.markdown("---")
            if prediction_B == 1:
                st.balloons()
                st.info("💡 **Insight:** Soft skills changed the prediction to **'Placed'**!", icon="✅")
            else:
                st.info("💡 **Insight:** Soft skills changed the prediction to **'Not Placed'**!", icon="⚠️")

# --- TAB 2: MODEL PERFORMANCE ANALYSIS ---
with tab2:
    st.header("Comparing Model Performance")
    st.markdown("These metrics are based on the test set evaluation from the research notebook.")
    
    # Updated metrics for the Logistic Regression models from your notebook
    metrics_data = {'Model': ['Model A (LR)', 'Model B (LR)'],
                    'F1-Score (Placed)': [0.7955, 0.9136],
                    'Accuracy': [0.7778, 0.9136]}
    metrics_df = pd.DataFrame(metrics_data)
    fig_metrics = px.bar(metrics_df, x='Model', y=['F1-Score (Placed)', 'Accuracy'], 
                         barmode='group', title="F1-Score and Accuracy: Model A vs. Model B",
                         labels={'value': 'Score', 'variable': 'Metric'}, text_auto='.4f')
    st.plotly_chart(fig_metrics, use_container_width=True)

    st.subheader("Feature Importance Analysis for Model B")
    st.markdown("Logistic Regression doesn't have `feature_importances_`, but we can use the `coefficients` to see feature influence. The magnitude (absolute value) indicates importance.")
    
    # Get coefficients from the logistic regression model
    coefficients = assets["model_B"].coef_[0]
    feature_importance_df = pd.DataFrame({'Feature': assets["columns_B"], 'Coefficient': coefficients})
    feature_importance_df['Importance'] = np.abs(feature_importance_df['Coefficient']) # Use absolute value for magnitude
    feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)
    
    # Color code soft skills vs. academic/technical
    feature_importance_df['Color'] = 'Technical/Academic'
    feature_importance_df.loc[feature_importance_df['Feature'].isin(['Communication level', 'Innovative Project(Y/N)']), 'Color'] = 'Soft Skill'
    
    # Create the plot
    fig_importance = px.bar(feature_importance_df.head(15), x='Importance', y='Feature', 
                            orientation='h', title="Top 15 Most Important Features in Model B (by Coefficient Magnitude)",
                            color='Color', color_discrete_map={'Soft Skill': '#FF6347', 'Technical/Academic': '#1E90FF'},
                            text_auto='.3f')
    fig_importance.update_layout(yaxis={'categoryorder':'total ascending'})
    st.plotly_chart(fig_importance, use_container_width=True)