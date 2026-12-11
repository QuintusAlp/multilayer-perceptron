from multilayer_perceptron.process_data import load_data
import pandas as pd

data = load_data("data/data.csv")

benign = data[data["diagnosis"] == "B"]
malignant = data[data["diagnosis"] == "M"]


def shuffle(data, seed: int):
    shuffled = data.sample(frac=1, random_state=seed).reset_index(drop=True)
    return shuffled


def split_data(data, ratio):
    cut = int(len(data) * ratio)  # e.g. 357 * 0.8 → 285
    data_train = data.iloc[:cut]  # first 80% of the rows
    data_valid = data.iloc[cut:]  # remaining 20%
    return data_train, data_valid


s_benign = shuffle(benign, 42)
s_malignant = shuffle(malignant, 42)

benign_train, benign_valid = split_data(s_benign, 0.8)
malignant_train, malignant_valid = split_data(s_malignant, 0.8)

train_set = pd.concat([benign_train, malignant_train])
valid_set = pd.concat([benign_valid, malignant_valid])

train_set = shuffle(train_set, 12)
valid_set = shuffle(valid_set, 12)

train_set.to_csv("data/train.csv", header=False, index=False)
valid_set.to_csv("data/valid.csv", header=False, index=False)

print(train_set.shape, valid_set.shape)
print(train_set["diagnosis"].value_counts(normalize=True))
print(valid_set["diagnosis"].value_counts(normalize=True))
