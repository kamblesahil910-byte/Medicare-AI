import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import ast
from pathlib import Path

BASE_DIR = Path(__file__).parent
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(BASE_DIR / "dataset/processed_train.csv")

sns.set_theme(style="whitegrid")

# Calculate clinical evidence count
df["Evidence_Count"] = df["EVIDENCES"].apply(
    lambda x: len(ast.literal_eval(x))
)

print("\n--- DATASET SUMMARY ---")
print("Total records:", len(df))
print("Total diseases:", df["PATHOLOGY"].nunique())

print("\n--- AGE STATISTICS ---")
print(df["AGE"].describe())

print("\n--- DISEASE DISTRIBUTION ---")
print(df["PATHOLOGY"].value_counts())

# Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(17, 12))

# Disease distribution
df["PATHOLOGY"].value_counts().head(15).sort_values().plot(
    kind="barh",
    ax=axes[0, 0],
    color="steelblue"
)
axes[0, 0].set_title("Top 15 Diseases")
axes[0, 0].set_xlabel("Number of Records")

# Age distribution
sns.histplot(
    data=df, x="AGE", bins=20,
    kde=True, ax=axes[0, 1]
)
axes[0, 1].set_title("Age Distribution")

# Sex distribution
sns.countplot(
    data=df, x="SEX",
    ax=axes[1, 0], color="teal"
)
axes[1, 0].set_title("Sex Distribution")

# Clinical evidence distribution
sns.histplot(
    data=df, x="Evidence_Count",
    bins=20, ax=axes[1, 1]
)
axes[1, 1].set_title("Clinical Evidence Distribution")

fig.suptitle(
    "DDXPlus Dataset — Exploratory Data Analysis",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.94], h_pad=3, w_pad=2)
plt.savefig(REPORTS_DIR / "eda_dashboard.png", dpi=200)
plt.show()