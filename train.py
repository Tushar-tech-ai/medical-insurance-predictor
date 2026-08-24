import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv('insurance.csv')


X = df.drop(columns=['charges'])
y = df['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

step1 = ColumnTransformer(transformers=[
    ('encoder', OneHotEncoder(drop='first'), [1, 4, 5]),
    ('scaler', StandardScaler(), [0, 2, 3])
], remainder='passthrough')


step2 = RandomForestRegressor(n_estimators=100, random_state=42)


pipe = Pipeline([
    ('preprocessor', step1),
    ('model', step2)
])

pipe.fit(X_train, y_train)


with open('insurance_model.pkl', 'wb') as f:
    pickle.dump(pipe, f)

print("Model Trained and Saved Successfully!")
