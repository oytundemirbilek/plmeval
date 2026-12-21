"""Module for interacting with the STRING database API to retrieve id information."""

import pandas as pd
from Bio import SeqIO


def read_fasta_to_dataframe(fasta_path: str) -> pd.DataFrame:
    """"""
    records = [
        (record.id, str(record.seq)) for record in SeqIO.parse(fasta_path, "fasta")
    ]
    return pd.DataFrame(records, columns=["id", "sequence"])


def map_accessions_to_string_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Map UniProt accessions to STRING IDs using the STRING database alias file."""
    wanted_accessions = set(df["protein_acc1"]) | set(df["protein_acc2"])

    matching_chunks = []
    for chunk in pd.read_csv(
        "datasets/protein.aliases.v12.5.txt.gz",
        sep="\t",
        header=0,
        names=["string_id", "alias", "source"],
        chunksize=5_000_000,
    ):
        is_wanted = chunk["alias"].isin(wanted_accessions)
        is_uniprot = chunk["source"].str.contains("UniProt_AC", na=False)
        matching_chunks.append(chunk[is_wanted & is_uniprot])

    uniprot_aliases = pd.concat(matching_chunks)
    uniprot_to_string = uniprot_aliases.drop_duplicates("alias").set_index("alias")[
        "string_id"
    ]

    df["protein_ids1"] = df["protein_acc1"].map(uniprot_to_string)
    df["protein_ids2"] = df["protein_acc2"].map(uniprot_to_string)
    return df


if __name__ == "__main__":
    # PATH_TO_SEQUENCES = "./datasets/uniprot_sprot.fasta"
    # dataset = read_fasta_to_dataframe(PATH_TO_SEQUENCES)
    # print(dataset.head())
    # df = pd.read_csv("datasets/negatome.csv")
    # mapped_df = map_accessions_to_string_ids(df)
    # df.to_csv("datasets/negatome_with_string_ids.csv", index=False)

    df = pd.read_csv("datasets/negatome_with_string_ids.csv")
    df["protein_id1"] = df["protein_id1"].fillna(df["protein_acc1"])
    df["protein_id2"] = df["protein_id2"].fillna(df["protein_acc2"])
    df.to_csv("datasets/negatome_with_string_ids_filled.csv", index=False)
