import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os


model_files={
    "Linear Regression": "ML_Model/Linear_Regression_model.pkl",
    "Decision Tree":"ML_Model/Decision_Tree_model.pkl",
    "Random Forest":"ML_Model/Random_Forest_model.pkl",
    "KNN":"ML_Model/KNN_model.pkl",
    "SVM":"ML_Model/SVM_model.pkl",
    "Naive Bayes(Classifer)":"ML_Model/Naive_Bayes_model,pkl"

}

loaded_models={}
for name,path in model_files.items():
    if os.path.exists(path):
        loaded_models[name]=joblib.load(path)
    

st.title("House Price Prediction System")
st.write("Enter the house details below to predict the price.")

#User Inputs

area=st.number_input("Area (sq ft)",min_value=500,max_value=20000,value=7500)
bedrooms= st.number_input("Number of Bedrooms",min_value=1,max_value=10,value=3)
bathrooms= st.number_input("Number of Bathrooms",min_value=1,max_value=10,value=2)
stories= st.number_input("Number of Stories",min_value=1,max_value=5,value=2)
parking= st.number_input("Number of parking",min_value=0,max_value=5,value=1)

mainroad= st.selectbox("Main road?",["yes","No"])
guestroom= st.selectbox("Guest Room?",["yes","No"])
Basement= st.selectbox("Basemnet?",["yes","No"])
hotwaterheating= st.selectbox("hot water heating?",["yes","No"])
airconditioning= st.selectbox("air conditioning?",["yes","No"])
prefarea=st.selectbox("Preferred Area?", ["yes", "no"])
furnishingstatus= st.selectbox("furnishingstatus?",["furnished", "semi-furnished", "unfurnished"])

#Convert to Dataframe
input_data=pd.DataFrame([[
    area,bedrooms,bathrooms,stories,parking,
    mainroad,guestroom,Basement,hotwaterheating,
    airconditioning,prefarea,furnishingstatus
]],columns=[
    "area","bedrooms","bathrooms","stories","parking",
    "mainroad","guestroom","basement","hotwaterheating",
    "airconditioning","prefarea","furnishingstatus"

]
)

st.subheader("Choose a model for Prediction")

model_choice=st.selectbox("Select Model",list(loaded_models.keys()))


if st.button("Predict"):
    model=loaded_models[model_choice]
    prediciton=model.predict(input_data)

    if "Naive Bayes" in model_choice:
        st.success(f" Predicated Price Category: **{prediciton[0]}**")
    else:
        st.success(f" Predicated Price:** Rupeese {int(prediciton[0])}**")

