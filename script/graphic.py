import matplotlib.pyplot as plt
from multilayer_perceptron.process_data import FEATURES, load_data

data = load_data("data/data.csv")

benign = data[data["diagnosis"] == "B"]
malignant = data[data["diagnosis"] == "M"]

fig, axes = plt.subplots(6, 5, figsize=(20, 22))  # 30 small plots in a 6x5 grid
for ax, feature in zip(axes.flat, FEATURES):
    ax.hist(benign[feature], bins=30, alpha=0.5, label="B", color="tab:blue")
    ax.hist(malignant[feature], bins=30, alpha=0.5, label="M", color="tab:red")
    ax.set_title(feature)
axes.flat[0].legend()
fig.tight_layout()
plt.savefig("histograms.png")


corr = data[FEATURES].corr()  # 30×30 table: every feature against every other

fig, ax = plt.subplots(figsize=(14, 12))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90)
ax.set_yticks(range(len(FEATURES)), FEATURES)
fig.colorbar(im)
fig.tight_layout()
plt.savefig("correlation.png")
