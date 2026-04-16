#setting up the user interface/app
#!pip install streamlit
import streamlit as st
import pandas as pd
import joblib  

st.title('Early Alzheimer Forecasting')
st.write('Enter patient\'s biomarkers to calculate risk probability.')

#user inputs
col1, col2 = st.columns(2)

with col1:
  age = st.slider('Age', 60, 90, 75)
  gender = st.selectbox('Gender', ['Male', 'Female'])
  ethnicity = st.selectbox('Ethnicity', ['Caucasian', 'African American', 'Asian', 'Other'])
  edu_level = st.selectbox('Education Level', ['None', 'High School', 'Bachelor\'s', 'Higher'])
  bmi = st.number_input('BMI', 15.0, 40.0)
  smoking = st.radio('Smoking', ['No', 'Yes'])
  alc_consump = st.number_input('Alcohol Consumption', 0.0, 10.0)
  phys_activity = st.slider ('Physical Activity', 0, 10, 5)
  diet_quality = st.slider('Diet Quality', 0, 10, 5)
  sleep_quality = st.slider('Sleep Quality', 4, 10, 8)
  fam_hist = st.radio('Family History of Alzheimer\'s', ['No', 'Yes'])
with col2:
  cardio = st.checkbox('Cardiovascular Disease')
  diabetes = st.checkbox('Diabetes')
  depression = st.checkbox('Depression')
  head_injury = st.checkbox('Head Injury')
  hypertension = st.checkbox('Hypertension')
  sys_bp = st.number_input('Systolic Blood Pressure', 90, 250)
  dia_bp = st.number_input('Diastolic Blood Pressure', 60, 200)
  tot_chol = st.number_input('Total Cholesterol', 0.0, 300.0)
  chol_ldl = st.number_input('LDL Cholesterol', 0.0, 300.0)
  chol_hdl = st.number_input('HDL Cholesterol', 0.0, 300.0)
  chol_trig = st.number_input('Triglycerides', 0.0, 300.0)

st.divider()
st.subheader('Cognitive & Functional Assessments')
c1, c2, c3 = st.columns(3)
with c1: mmse = st.slider('MMSE', 0, 30, 15)
with c2: func_assess = st.slider('Functional Assessment', 0, 10, 5)
with c3: adl = st.slider('ADL', 0, 10, 5)

mem_complaints = st.radio('Memory Complaints', ['No', 'Yes'])
beh_problems = st.radio('Behavioral Problems', ['No', 'Yes'])
conf = st.radio('Confusion', ['No', 'Yes'])
disorientation = st.radio('Disorientation', ['No', 'Yes'])
personality_changes = st.radio('Personality Changes', ['No', 'Yes'])
diff_tasks = st.radio('Difficulty Completing Tasks', ['No', 'Yes'])
forget = st.radio('Forgetfulness', ['No', 'Yes'])

#convert categories to numbers 
gender_map = {'Male': 0, 'Female': 1}
ethnicity_map = {'Caucasian': 0, 'African American': 1, 'Asian': 2, 'Other': 3}
education_map = {'None': 0, 'High School': 1, 'Bachelor\'s': 2, 'Higher': 3}
binary_map = {'No': 0, 'Yes': 1}

#final features list
input_data = [ age, gender_map[gender], ethnicity_map[ethnicity], education_map[edu_level], bmi,
              binary_map[smoking], alc_consump, phys_activity, diet_quality, sleep_quality,
              binary_map[fam_hist], int(cardio), int(diabetes), int(depression), int(head_injury),
              int(hypertension), sys_bp, dia_bp, tot_chol, chol_ldl, chol_hdl, chol_trig, mmse,
              func_assess, binary_map[mem_complaints], binary_map[beh_problems], adl, binary_map[conf],
              binary_map[disorientation], binary_map[personality_changes], binary_map[diff_tasks],
              binary_map[forget]]

#prediction
if st.button('Predict Alzheimer\'s Risk'):
  try:
    #load
    model = joblib.load('alzheimers_model.pkl')
    scaler = joblib.load('scaler.pkl')
    
    #prep: scale/reshape -> 2D array is needed
    import numpy as np
    data_array = np.array([input_data]).flatten()

    #scaler wants 15 continuous features
    cont_indices = [0, 4, 6, 7, 8, 9, 16, 17, 18, 19, 20, 21, 22, 23, 26]
    to_scale = data_array[cont_indices].reshape(1, -1)
    scaled_data = scaler.transform(to_scale)[0]

    final_features = data_array.copy().astype(float)
    for i, idx in enumerate(cont_indices):
      final_features[idx] = scaled_data[i]
    
    final_input = final_features.reshape(1, -1)
   
    #get probability
    pred_prob = model.predict_proba(final_input)[0][1]

    #show result
    st.divider()
    st.header(f'Calculated Risk: {pred_prob: .1%}')
   
    if pred_prob > 0.5:
     st.error('High Risk: Follow up with doctor recommended')
    else:
     st.success('Low Risk: Continue to routinely monitor')
  except FileNotFoundError:
    st.error('Model not found. Please train the model first.')

