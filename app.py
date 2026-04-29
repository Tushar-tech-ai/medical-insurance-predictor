import streamlit as st
import pandas as pd
import pickle
import plotly.express as px # Ek aur library install karni hogi: pip install plotly

# Load pipe
model = pickle.load(open('insurance_model.pkl', 'rb'))

st.set_page_config(page_title="Insurance Premium Predictor")
st.title("🏥 Medical Insurance Predictor")

# Input Fields
age = st.number_input("Age", min_value=1, max_value=100, value=25)
sex = st.selectbox("Sex", ["male", "female"])
bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, value=22.0)
children = st.selectbox("Children", [0,1,2,3,4,5])
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox("Region", ["southeast", "southwest", "northeast", "northwest"])

if st.button("Predict Premium"):
    # Create DataFrame for prediction
    input_data = pd.DataFrame([[age, sex, bmi, children, smoker, region]],
                             columns=['age', 'sex', 'bmi', 'children', 'smoker', 'region'])
    
    prediction = model.predict(input_data)
    st.success(f"Estimated Annual Premium: ${round(prediction[0], 2)}")



st.divider() # Ek line khinchne ke liye
st.subheader("📊 Data Insights")

# Dataset load karein graphs ke liye
df_display = pd.read_csv('insurance.csv')

# Graph 1: Age vs Charges
fig1 = px.scatter(df_display, x="age", y="charges", color="smoker", 
                 title="Age and Smoking effect on Premium")
st.plotly_chart(fig1)

# Graph 2: Region wise Average Charges 
avg_charges = df_display.groupby('region')['charges'].mean().reset_index()

fig2 = px.bar(avg_charges, x="region", y="charges", 
             title="Average cost on different Regions",
             labels={"charges": "Average Premium ($)"},
             color_discrete_sequence=['#00CC96']) # Green color ke liye
st.plotly_chart(fig2)