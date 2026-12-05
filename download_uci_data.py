import pandas as pd

base = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
cols = ["age","sex","cp","trestbps","chol","fbs","restecg",
        "thalach","exang","oldpeak","slope","ca","thal","num"]

parts = []
for source in ["cleveland", "hungarian", "switzerland", "va"]:
    d = pd.read_csv(base + f"processed.{source}.data", header=None,
                    names=cols, na_values="?", skipinitialspace=True)
    d["source"] = source
    parts.append(d)

combined = pd.concat(parts, ignore_index=True)
print(combined.shape)          # should be (920, 15)
combined.to_csv("uci_heart_combined.csv", index=False)

from google.colab import files
files.download("uci_heart_combined.csv")