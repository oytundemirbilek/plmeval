"""Module that provides calculations for evaluation metrics."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def calculate_classification_metrics(
    df: pd.DataFrame,
) -> tuple[float, float, float, float]:
    """Calculate and print classification metrics for a given DataFrame."""
    y_true = df["SolubleLabel"].to_numpy()
    y_pred = df["SolublePredicted"].to_numpy()

    f1_w, f1_mac, acc, roc_auc = (
        float(f1_score(y_true, y_pred, average="weighted")),
        float(f1_score(y_true, y_pred, average="macro")),
        float(accuracy_score(y_true, y_pred)),
        float(roc_auc_score(y_true, y_pred)),
    )

    print(
        f"F1 Score (weighted): {f1_w:.4f}, F1 Score (macro): {f1_mac:.4f}, "
        + f"Accuracy: {acc:.4f}, ROC AUC: {roc_auc:.4f}"
    )
    return f1_w, f1_mac, acc, roc_auc


def calculate_metrics_per_go_term(
    solubility_pred_df: pd.DataFrame, go_category_df: pd.DataFrame
) -> None:
    """Calculate and print classification metrics for each GO term."""
    go_pred_df = solubility_pred_df.merge(
        go_category_df,
        how="left",
        left_on="ACC",
        right_on="accession",
    )
    all_go_labels = go_pred_df[" go_label"].unique()
    df_rows = []
    for go_label in all_go_labels:
        eval_df = go_pred_df[go_pred_df[" go_label"] == go_label]
        category_df = go_category_df[go_category_df[" go_label"] == go_label]
        if eval_df.empty:
            print(f"No predictions for GO label: {go_label}")
            continue
        print("----------------------------------------------")
        print(f"Size of test subset: {len(eval_df)}/{len(category_df)} all samples")
        print(f"Calculating metrics for GO label: {go_label}")
        metrics = calculate_classification_metrics(eval_df)
        metrics_list = list(metrics)
        df_row = metrics_list + [go_label, len(eval_df), len(category_df)]
        df_rows.append(df_row)

    go_metrics_df = pd.DataFrame(
        df_rows,
        columns=[
            "F1 Score (weighted)",
            "F1 Score (macro)",
            "Accuracy",
            "ROC AUC",
            "GO Label",
            "Test Subset Size",
            "Total Samples in Category",
        ],
    )

    go_metrics_df.to_csv("results/deeploc_go_metrics.csv", index=False)

    go_metrics_df = go_metrics_df.sort_values("ROC AUC", ascending=False)
    term_labels = (
        go_metrics_df["GO Label"]
        + r" ($\mathbf{"
        + go_metrics_df["Test Subset Size"].astype(str)
        + "}$)"
    )
    sns.set_theme(style="whitegrid")
    figure, dot_axis = plt.subplots(figsize=(14, 7))

    sns.scatterplot(
        data=go_metrics_df,
        x=term_labels,
        y="F1 Score (macro)",
        marker="o",
        s=90,
        label="Macro F1",
        ax=dot_axis,
    )
    sns.scatterplot(
        data=go_metrics_df,
        x=term_labels,
        y="F1 Score (weighted)",
        marker="X",
        s=90,
        label="Weighted F1",
        ax=dot_axis,
    )
    sns.scatterplot(
        data=go_metrics_df,
        x=term_labels,
        y="ROC AUC",
        marker="^",
        s=90,
        label="ROC AUC",
        ax=dot_axis,
    )

    dot_axis.set(xlabel="", ylabel="Score", title="Per-GO-term performance")
    plt.setp(
        dot_axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor"
    )
    sns.move_legend(dot_axis, "lower left")

    figure.tight_layout()
    figure.savefig("figures/deeploc_goterm_metrics.png", dpi=300)


solubility_pred_df = pd.read_csv("results/deeploc_predictions.csv")
go_category_df = pd.read_csv("datasets/deeploc_goterms_molecular_function.csv")
uniref_checks_df = pd.read_csv("datasets/deeploc_dataset_uniref50_check.csv")
calculate_metrics_per_go_term(solubility_pred_df, go_category_df)

print("Calculating metrics for proteins in UniRef50...")
uniref_pred_df = solubility_pred_df.merge(
    uniref_checks_df[["ACC", "IN_UNIREF50_202602"]],
    how="left",
    left_on="ACC",
    right_on="ACC",
)
is_uniref_pred_df = uniref_pred_df[uniref_pred_df["IN_UNIREF50_202602"]]
not_uniref_pred_df = uniref_pred_df[~uniref_pred_df["IN_UNIREF50_202602"]]
calculate_classification_metrics(is_uniref_pred_df)
calculate_classification_metrics(not_uniref_pred_df)
