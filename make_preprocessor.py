"""Rebuilds preprocessor_tree.pkl (only needed if you change versions or lose it)."""
import pickle

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("HR.csv", encoding="utf-8-sig")
df = df.drop(columns=["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"])
X, y = df.drop(columns="Attrition"), df["Attrition"]
x_train, _, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)

cat = [c for c in X if not pd.api.types.is_numeric_dtype(X[c])]
num = [c for c in X if c not in cat]
pre = ColumnTransformer([("cat", OneHotEncoder(), cat), ("num", StandardScaler(), num)],
                        sparse_threshold=0)
pre.fit(x_train)

with open("preprocessor_tree.pkl", "wb") as f:
    pickle.dump(pre, f)
print("Saved preprocessor_tree.pkl")
