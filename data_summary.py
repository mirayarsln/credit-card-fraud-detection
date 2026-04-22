import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/creditcard.csv")

class_counts = df["Class"].value_counts().sort_index()

plt.figure(figsize=(6, 6))
plt.pie(
    class_counts.values,
    labels=["Class 0", "Class 1"],
    autopct="%1.4f%%",
    startangle=90
)
plt.title("Class Distribution (%)")
plt.show()