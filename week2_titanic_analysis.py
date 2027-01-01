"""Week 2 real-world dataset analysis using the Titanic passenger dataset."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
OUTPUT_DIR = Path("outputs")


def load_data(url: str = DATA_URL) -> pd.DataFrame:
    """Download the Titanic dataset and return it as a DataFrame."""
    return pd.read_csv(url)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing values and duplicate rows while preserving useful fields."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()

    cleaned["age"] = cleaned["age"].fillna(cleaned["age"].median())
    cleaned["embarked"] = cleaned["embarked"].fillna(cleaned["embarked"].mode()[0])
    cleaned["embark_town"] = cleaned["embark_town"].fillna(
        cleaned["embark_town"].mode()[0]
    )
    cleaned["deck"] = cleaned["deck"].fillna("Unknown")
    cleaned["fare"] = cleaned["fare"].fillna(cleaned["fare"].median())

    cleaned["survived_label"] = cleaned["survived"].map({0: "No", 1: "Yes"})
    cleaned["class_label"] = cleaned["class"].astype(str)
    cleaned["sex_label"] = cleaned["sex"].str.capitalize()
    cleaned["family_size"] = cleaned["sibsp"] + cleaned["parch"] + 1
    cleaned["is_alone"] = np.where(cleaned["family_size"] == 1, "Yes", "No")
    cleaned["age_group"] = pd.cut(
        cleaned["age"],
        bins=[0, 12, 18, 35, 60, np.inf],
        labels=["Child", "Teen", "Young Adult", "Adult", "Senior"],
        right=False,
    )
    return cleaned


def analyze(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Create the required filtered, sorted, grouped, and aggregated results."""
    first_class = df[df["class"] == "First"].copy()
    first_class_sorted = first_class.sort_values(
        ["fare", "age"], ascending=[False, True]
    )

    survival_by_class = (
        df.groupby("class", observed=True)["survived"]
        .agg(["count", "sum", "mean"])
        .rename(columns={"count": "passengers", "sum": "survivors", "mean": "survival_rate"})
    )
    survival_by_sex = (
        df.groupby("sex")["survived"]
        .agg(["count", "sum", "mean"])
        .rename(columns={"count": "passengers", "sum": "survivors", "mean": "survival_rate"})
    )
    age_group_summary = (
        df.groupby("age_group", observed=True)
        .agg(
            passengers=("survived", "count"),
            survivors=("survived", "sum"),
            survival_rate=("survived", "mean"),
            average_fare=("fare", "mean"),
        )
        .reset_index()
    )
    family_summary = (
        df.groupby("is_alone")
        .agg(
            passengers=("survived", "count"),
            survivors=("survived", "sum"),
            survival_rate=("survived", "mean"),
            average_fare=("fare", "mean"),
        )
        .reset_index()
    )
    return {
        "first_class_sorted": first_class_sorted,
        "survival_by_class": survival_by_class,
        "survival_by_sex": survival_by_sex,
        "age_group_summary": age_group_summary,
        "family_summary": family_summary,
    }


def create_visualizations(df: pd.DataFrame, output_dir: Path = OUTPUT_DIR) -> None:
    """Create and save the required visualizations."""
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-darkgrid")

    fig, ax = plt.subplots(figsize=(8, 5))
    df.groupby("class", observed=True)["survived"].mean().plot(
        kind="bar", ax=ax, color=["#4C78A8", "#F2CF5B", "#E45756"]
    )
    ax.set_title("Survival Rate by Passenger Class")
    ax.set_xlabel("Passenger class")
    ax.set_ylabel("Survival rate")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(output_dir / "survival_by_class.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    df.groupby("sex")["survived"].mean().plot(
        kind="bar", ax=ax, color=["#72B7B2", "#E45756"]
    )
    ax.set_title("Survival Rate by Sex")
    ax.set_xlabel("Sex")
    ax.set_ylabel("Survival rate")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(output_dir / "survival_by_sex.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    df[df["survived"] == 0]["age"].plot(kind="hist", bins=20, alpha=0.6, label="Did not survive", ax=ax)
    df[df["survived"] == 1]["age"].plot(kind="hist", bins=20, alpha=0.6, label="Survived", ax=ax)
    ax.set_title("Age Distribution by Survival")
    ax.set_xlabel("Age")
    ax.set_ylabel("Passenger count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "age_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for status, group in df.groupby("survived"):
        ax.scatter(group["age"], group["fare"], alpha=0.55, label="Survived" if status else "Did not survive")
    ax.set_title("Age vs Fare by Survival")
    ax.set_xlabel("Age")
    ax.set_ylabel("Fare")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "age_vs_fare.png", dpi=150)
    plt.close(fig)

    correlation = df[["survived", "age", "fare", "family_size"]].corr()
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlation.columns)), correlation.columns, rotation=45)
    ax.set_yticks(range(len(correlation.index)), correlation.index)
    for row in range(len(correlation.index)):
        for col in range(len(correlation.columns)):
            ax.text(col, row, f"{correlation.iloc[row, col]:.2f}", ha="center", va="center")
    ax.set_title("Correlation Heatmap")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)


def print_summary(df: pd.DataFrame, results: dict[str, pd.DataFrame]) -> None:
    """Print key findings for the analysis summary."""
    print("Dataset shape:", df.shape)
    print("Duplicate rows remaining:", df.duplicated().sum())
    print("Overall survival rate:", round(df["survived"].mean(), 3))
    print("\nSurvival by class:")
    print(results["survival_by_class"].round(3))
    print("\nSurvival by sex:")
    print(results["survival_by_sex"].round(3))
    print("\nAge group summary:")
    print(results["age_group_summary"].round(3))
    print("\nTraveling alone summary:")
    print(results["family_summary"].round(3))
    print("\nCorrelation with survival:")
    print(df[["survived", "age", "fare", "family_size"]].corr()["survived"].round(3))


def main() -> None:
    raw = load_data()
    cleaned = clean_data(raw)
    results = analyze(cleaned)
    create_visualizations(cleaned)
    print_summary(cleaned, results)


if __name__ == "__main__":
    main()
