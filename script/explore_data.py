from multilayer_perceptron.process_data import load_data, FEATURES
import pandas as pd

data = load_data("data/data.csv")
print(data["diagnosis"].value_counts())
pd.set_option("display.width", 200)
# print(data.drop(columns="id").describe().T)
print(data.drop(columns="id").groupby("diagnosis").mean().T)
y = (data["diagnosis"] == "M").astype(int)  # True/False → 1/0
print(data[FEATURES].corrwith(y).sort_values(ascending=False))
