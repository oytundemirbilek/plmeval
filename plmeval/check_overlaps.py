"""Module to check overlaps between Swissprot and Uniref50 datasets."""

import sqlite3

import pandas as pd

df = pd.read_csv(
    "./datasets/Swissprot_Membrane_Types_Train_Validation_dataset.csv", index_col=0
)
print(df)
print(df["ACC"].nunique())

swissprot_accessions = df["ACC"].tolist()


def in_uniref50(accessions: list[str], db: str) -> list[bool]:
    """Check if proteins are in uniref50 database."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    print(
        con.execute("SELECT name, sql FROM sqlite_master WHERE type='table'").fetchall()
    )
    acc_string = ",".join(f"'{acc}'" for acc in accessions)

    query = f"SELECT uniprot_accession FROM uniref50_members WHERE uniprot_accession IN ({acc_string})"
    found: set[str] = {row[0] for row in con.execute(query)}
    con.close()
    print(f"Query finished for: {db}")
    return [acc in found for acc in accessions]


# This DB file is on the server.
db_file = "/cta/share/users/uniprot/uniref/uniref50_2026_02/uniref50_members.db"
exists_in_uniref50_202602 = in_uniref50(swissprot_accessions, db_file)

df["IN_UNIREF50_202602"] = exists_in_uniref50_202602

df.to_csv(
    "./datasets/deeploc_dataset_uniref50_checked.csv",
    index=False,
)
