"""Module for your custom dataset and how it should be treated."""

from __future__ import annotations

import os
from collections.abc import Iterator
from functools import lru_cache

import h5py  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split  # type: ignore[import-untyped]
from torch import Tensor
from torch.nn import Module
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

ROOT_PATH = os.path.dirname(__file__)
DATA_PATH = os.path.join(ROOT_PATH, "..", "datasets")
PATH_TO_SEQUENCES = os.path.join(DATA_PATH, "string_human_sequences.csv")
PATH_TO_AA_SCALES = os.path.join(DATA_PATH, "aaontology_scales_raw.csv")
PATH_TO_PROTT5 = os.path.join(DATA_PATH, "string_human_sequence_embeddings_protT5.h5")
COLUMN_NAMES = ["protein_id1", "protein_id2", "protein_seq1", "protein_seq2", "label"]

# substitutes:
# "U": ("C",),
# "O": ("K",),
# "B": ("D", "N"),
# "Z": ("E", "Q"),
# "J": ("I", "L"),
aa_scales_df = pd.read_csv(PATH_TO_AA_SCALES, index_col=0)
aa_scales_df.loc["B"] = (aa_scales_df.loc["D"] + aa_scales_df.loc["N"]) / 2
aa_scales_df.loc["Z"] = (aa_scales_df.loc["E"] + aa_scales_df.loc["Q"]) / 2
aa_scales_df.loc["J"] = (aa_scales_df.loc["I"] + aa_scales_df.loc["L"]) / 2
mean_values = aa_scales_df.mean(axis=0)
std_values = aa_scales_df.std(axis=0)
aa_scales_df = (aa_scales_df - mean_values) / std_values
aa_scales_df.loc["X"] = 0.1


def batch_collate_tokenize(
    batch: list[Tensor], tokenizer: Module, max_length: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, list[str], list[str]]:
    """Definition of how the batched data will be treated."""
    ids1, ids2, sequences1, sequences2, labels = zip(*batch, strict=True)
    inputs1 = tokenizer(
        list(sequences1),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    inputs2 = tokenizer(
        list(sequences2),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    return (
        inputs1["input_ids"],
        inputs2["input_ids"],
        inputs1["attention_mask"],
        inputs2["attention_mask"],
        torch.tensor(labels, dtype=torch.float32).unsqueeze(-1),
        list(ids1),
        list(ids2),
    )


@lru_cache(maxsize=1)
def _prott5_index() -> dict[str, int]:
    """Map every protein ID to its row in the HDF5 file, built once."""
    with h5py.File(PATH_TO_PROTT5, "r") as h5_file:
        return {pid: i for i, pid in enumerate(h5_file["proteins"].asstr()[:])}


def lookup_prott5_embedding(protein_id: str) -> np.ndarray:
    """Look up the ProtT5 embedding for a given protein ID."""
    index = _prott5_index()
    if protein_id not in index:
        raise KeyError(f"Protein {protein_id} not found")

    with h5py.File(PATH_TO_PROTT5, "r") as h5_file:
        embedding: np.ndarray = h5_file["embeddings"][index[protein_id]]

    return embedding


def lookup_aascales_embedding(sequence: str) -> np.ndarray:
    """Look up the AA scales embedding for a given protein sequence."""
    aa_scales_dict = aa_scales_df.to_dict(orient="index")
    embedding = np.array([list(aa_scales_dict[aa].values()) for aa in sequence])
    return embedding


def batch_collate_prott5(
    batch: list[tuple[str, str, object, object, float]],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, list[str], list[str]]:
    """Definition of how the batched data will be treated."""
    ids1, ids2, _, _, labels = zip(*batch, strict=True)

    embeddings1 = [
        torch.from_numpy(lookup_prott5_embedding(protein_id)).float()
        for protein_id in ids1
    ]
    embeddings2 = [
        torch.from_numpy(lookup_prott5_embedding(protein_id)).float()
        for protein_id in ids2
    ]

    lengths1 = torch.tensor([embedding.shape[0] for embedding in embeddings1])
    lengths2 = torch.tensor([embedding.shape[0] for embedding in embeddings2])

    padded1 = pad_sequence(embeddings1, batch_first=True)
    padded2 = pad_sequence(embeddings2, batch_first=True)

    mask1 = torch.arange(padded1.shape[1])[None, :] < lengths1[:, None]
    mask2 = torch.arange(padded2.shape[1])[None, :] < lengths2[:, None]

    return (
        padded1,
        padded2,
        mask1.unsqueeze(-1).to(padded1.dtype),
        mask2.unsqueeze(-1).to(padded2.dtype),
        torch.tensor(labels, dtype=torch.float32).unsqueeze(-1),
        list(ids1),
        list(ids2),
    )


def batch_collate_aascales(
    batch: list[tuple[str, str, object, object, float]],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, list[str], list[str]]:
    """Definition of how the batched data will be treated."""
    ids1, ids2, sequences1, sequences2, labels = zip(*batch, strict=True)

    embeddings1 = [
        torch.tensor(lookup_aascales_embedding(sequence)).float()
        for sequence in sequences1
    ]
    embeddings2 = [
        torch.tensor(lookup_aascales_embedding(sequence)).float()
        for sequence in sequences2
    ]

    # Convert sequences to one-hot encoded tensors
    lengths1 = torch.tensor([embedding.shape[0] for embedding in embeddings1])
    lengths2 = torch.tensor([embedding.shape[0] for embedding in embeddings2])

    padded1 = pad_sequence(embeddings1, batch_first=True)
    padded2 = pad_sequence(embeddings2, batch_first=True)

    mask1 = torch.arange(padded1.shape[1])[None, :] < lengths1[:, None]
    mask2 = torch.arange(padded2.shape[1])[None, :] < lengths2[:, None]

    return (
        padded1,
        padded2,
        mask1.unsqueeze(-1).to(padded1.dtype),
        mask2.unsqueeze(-1).to(padded2.dtype),
        torch.tensor(labels, dtype=torch.float32).unsqueeze(-1),
        list(ids1),
        list(ids2),
    )


class ProteinInteractionDataset(Dataset):
    """A protein dataset class for common functionalities of DeepLoc data."""

    def __init__(
        self,
        path_to_pos_data: str,
        path_to_neg_data: str | None = None,
        min_confidence_pos: float = 700,
        min_confidence_infer: float = 400,
        max_confidence_infer: float = 700,
        max_sequence_length: int = 1024,
        mode: str = "inference",
        val_fraction: float = 0.10,
        test_fraction: float = 0.40,
        device: str | torch.device | None = None,
        random_seed: int = 0,
    ):
        """
        Dataset class to initialize data operations, cross validation and preprocessing.

        Parameters
        ----------
        path_to_pos_data: string
            Path where the expected positive pair data is stored (interacting proteins).
        path_to_neg_data: string
            Path where the expected negative pair data is stored (non-interacting proteins).
        mode: string
            Which split to return, can be 'train', 'validation', 'test', or 'inference'.
            Use 'inference' to load all data if you have a pretrained model and want to use
            it in-production.
        current_fold: integer
            Defines which cross validation fold will be selected for training.
        in_memory: bool
            Whether to store all data in memory or not.
        """
        super().__init__()
        self.mode = mode
        self.path_to_pos_data = path_to_pos_data
        self.path_to_neg_data = path_to_neg_data
        self.min_confidence_pos = min_confidence_pos
        self.min_confidence_infer = min_confidence_infer
        self.max_confidence_infer = max_confidence_infer
        self.max_sequence_length = max_sequence_length
        self.val_fraction = val_fraction
        self.test_fraction = test_fraction
        if device is None:
            device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.random_seed = random_seed

        self.seq_df = pd.read_csv(PATH_TO_SEQUENCES, index_col=0)
        self.seq_df["sequence_length"] = self.seq_df["sequence"].str.len()

        if mode != "inference":
            self.pos_data = self.read_positive_data()
            self.neg_data = self.read_negative_data()
            self.proteins_combined = self.combine_positive_negative_ids()
            self.n_pairs_total = self.get_number_of_protein_pairs()
            self.n_proteins_total = self.get_number_of_proteins()
            self.tr_proteins, self.val_proteins, self.test_proteins = (
                self.get_fold_indices(
                    val_fraction=val_fraction, test_fraction=test_fraction
                )
            )
            if mode == "train":
                self.selected_proteins = self.tr_proteins
            elif mode == "validation":
                self.selected_proteins = self.val_proteins
            elif mode == "test":
                self.selected_proteins = self.test_proteins
            else:
                raise ValueError(
                    "mode should be 'train', 'validation', 'test', or 'inference'"
                )
            self.selected_pos_pairs = self.assign_pairs_to_split(
                self.pos_data, self.selected_proteins
            ).assign(label=1)
            self.selected_neg_pairs = self.assign_pairs_to_split(
                self.neg_data, self.selected_proteins
            ).assign(label=0)
            self.selected_pairs = pd.concat(
                [
                    self.selected_pos_pairs[COLUMN_NAMES],
                    self.selected_neg_pairs[COLUMN_NAMES],
                ],
                ignore_index=True,
            )
            self.n_proteins_in_split = len(self.selected_proteins)
            self.n_pairs_in_split = len(self.selected_pairs)
        elif mode == "inference":
            self.infer_data = self.read_inference_data()
            self.selected_pairs = self.infer_data.assign(label=-1)[COLUMN_NAMES]
            self.n_proteins_total = pd.concat(
                [
                    self.selected_pairs[["protein_id1"]].rename(
                        columns={"protein_id1": "protein_id"}
                    ),
                    self.selected_pairs[["protein_id2"]].rename(
                        columns={"protein_id2": "protein_id"}
                    ),
                ]
            )["protein_id"].nunique()
            self.n_pairs_total = len(self.selected_pairs)

    def __getitem__(self, index: int) -> tuple[str, str, str, str, int]:
        """Get one sample."""
        protein_id1 = str(self.selected_pairs["protein_id1"].iat[index])
        protein_id2 = str(self.selected_pairs["protein_id2"].iat[index])
        sequence1 = str(self.selected_pairs["protein_seq1"].iat[index])
        sequence2 = str(self.selected_pairs["protein_seq2"].iat[index])
        label = int(self.selected_pairs["label"].iat[index])
        return protein_id1, protein_id2, sequence1, sequence2, label

    def __len__(self) -> int:
        """Get length of dataset."""
        if self.mode == "inference":
            return self.n_pairs_total
        else:
            return self.n_pairs_in_split

    def combine_positive_negative_ids(self) -> pd.DataFrame:
        """Combine positive and negative protein IDs into a single dataframe."""
        pos_ids = pd.concat(
            [
                self.pos_data[["protein_id1"]].rename(
                    columns={"protein_id1": "protein_id"}
                ),
                self.pos_data[["protein_id2"]].rename(
                    columns={"protein_id2": "protein_id"}
                ),
            ]
        ).drop_duplicates()
        pos_ids["has_positive_pairs"] = True
        neg_ids = pd.concat(
            [
                self.neg_data[["protein_id1"]].rename(
                    columns={"protein_id1": "protein_id"}
                ),
                self.neg_data[["protein_id2"]].rename(
                    columns={"protein_id2": "protein_id"}
                ),
            ]
        ).drop_duplicates()
        neg_ids["has_negative_pairs"] = True
        combined_ids = pd.merge(
            pos_ids,
            neg_ids,
            left_on="protein_id",
            right_on="protein_id",
            how="outer",
        )
        return combined_ids.fillna(False)

    def get_number_of_proteins(self) -> int:
        """Find how many samples are expected in ALL dataset.

        E.g., number of images in the target folder, number of rows in dataframe.
        """
        return len(self.proteins_combined)

    def get_number_of_protein_pairs(self) -> int:
        """Find how many samples are expected in ALL dataset.

        E.g., number of images in the target folder, number of rows in dataframe.
        """
        return len(self.pos_data) + len(self.neg_data)

    def read_negative_data(self) -> pd.DataFrame:
        if self.path_to_neg_data is not None:
            df = pd.read_csv(self.path_to_neg_data)
            return self.filter_by_sequence_length(df)
        if self.mode == "inference":
            return pd.DataFrame(columns=["protein_id1", "protein_id2", "label"])

        all_proteins = pd.Series(
            pd.unique(
                pd.concat([self.pos_data["protein_id1"], self.pos_data["protein_id2"]])
            )
        )
        degree = all_proteins.map(
            pd.concat(
                [self.pos_data["protein_id1"], self.pos_data["protein_id2"]]
            ).value_counts()
        )
        rng = np.random.default_rng(0)
        sampled_pairs: list[pd.DataFrame] = []

        for protein_id, group in self.pos_data.groupby("protein_id1"):
            is_candidate = ~all_proteins.isin(group["protein_id2"]) & (
                all_proteins != protein_id
            )
            sample_pool = all_proteins[is_candidate]
            pool_weights = degree[is_candidate].to_numpy()
            partners = rng.choice(
                sample_pool.to_numpy(),
                size=min(len(group), len(sample_pool)),
                replace=False,
                p=pool_weights / pool_weights.sum(),
            )
            sampled_pairs.append(
                pd.DataFrame({"protein_id1": protein_id, "protein_id2": partners})
            )

        negative_data = pd.concat(sampled_pairs, ignore_index=True)
        negative_data["label"] = 0
        negative_data = self.add_sequences(negative_data)
        return self.filter_by_sequence_length(negative_data)

    def read_positive_data(self) -> pd.DataFrame:
        """Read and store positive data in a pandas dataframe.

        Returns
        -------
        pos_data: pandas dataframe
            A dataframe stores the positive data.
        """
        df = pd.read_csv(self.path_to_pos_data)
        df = self.add_sequences(
            df[df["combined_score"] >= self.min_confidence_pos]
            .sample(frac=1, random_state=self.random_seed)
            .reset_index(drop=True)
        )
        return self.filter_by_sequence_length(df)

    def read_inference_data(self) -> pd.DataFrame:
        """Read and store inference data in a pandas dataframe.

        Returns
        -------
        inference_data: pandas dataframe
            A dataframe stores the inference data.
        """
        df = pd.read_csv(self.path_to_pos_data)
        df = self.add_sequences(
            df[
                (df["combined_score"] >= self.min_confidence_infer)
                & (df["combined_score"] <= self.max_confidence_infer)
            ]
        )
        return self.filter_by_sequence_length(df)

    def add_sequences(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """Add the sequence of both proteins of every pair."""
        sequence_of_protein = self.seq_df["sequence"]
        return pairs_df.assign(
            protein_seq1=pairs_df["protein_id1"].map(sequence_of_protein),
            protein_seq2=pairs_df["protein_id2"].map(sequence_of_protein),
        )

    def filter_by_sequence_length(self, pairs_df: pd.DataFrame) -> pd.DataFrame:
        """Filter pairs by sequence length."""
        return pairs_df[
            (pairs_df["protein_seq1"].str.len() <= self.max_sequence_length)
            & (pairs_df["protein_seq2"].str.len() <= self.max_sequence_length)
        ]

    def assign_pairs_to_split(
        self, pairs_df: pd.DataFrame, selected_ids: np.ndarray
    ) -> pd.DataFrame:
        """Assign pairs according to the split protein IDs."""
        split_proteins = set(selected_ids)
        first_protein_in_split = pairs_df["protein_id1"].isin(split_proteins)
        second_protein_in_split = pairs_df["protein_id2"].isin(split_proteins)
        return pairs_df[first_protein_in_split & second_protein_in_split]

    def get_fold_indices(
        self, val_fraction: float = 0.10, test_fraction: float = 0.40
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get indices of train, validation and test splits.

        Instead of cross validation, DeepLoc dataset was split into partitions,
        that homology partitioned into (maximum 30% sequence similarity) five folds.

        Returns
        -------
        tr_indices: numpy ndarray
            Indices to get the training dataset.
        val_indices: numpy ndarray
            Indices to get the validation dataset.
        test_indices: numpy ndarray
            Indices to get the test dataset.
        """
        membership_class = self.proteins_combined["has_positive_pairs"].astype(
            int
        ) * 2 + self.proteins_combined["has_negative_pairs"].astype(int)

        train_ids, holdout_ids, train_class, holdout_class = train_test_split(
            self.proteins_combined["protein_id"],
            membership_class,
            test_size=val_fraction + test_fraction,
            stratify=membership_class,
            random_state=self.random_seed,
        )

        val_ids, test_ids = train_test_split(
            holdout_ids,
            test_size=test_fraction / (val_fraction + test_fraction),
            stratify=holdout_class,
            random_state=self.random_seed,
        )

        return train_ids.to_numpy(), val_ids.to_numpy(), test_ids.to_numpy()

    def __repr__(self) -> str:
        """Return information about dataset as its string representation."""
        if self.mode == "inference":
            return (
                f"{self.__class__.__name__} dataset ({self.mode}) with:\n"
                f"n_pairs={self.n_pairs_total},\n"
                f"n_proteins={self.n_proteins_total}"
            )
        else:
            return (
                f"{self.__class__.__name__} dataset ({self.mode}) with:\n"
                f"n_pairs_in_fold={self.n_pairs_in_split}/{self.n_pairs_total},\n"
                f"n_proteins_in_fold={self.n_proteins_in_split}/{self.n_proteins_total},\n"
                f"size of splits by protein: train={len(self.tr_proteins)}, validation={len(self.val_proteins)}, "
                f"test={len(self.test_proteins)}\n"
                f"size of split by class label: positive={len(self.selected_pos_pairs)}, negative={len(self.selected_neg_pairs)}, "
            )


class BalancedPairBatchSampler:
    """Yield batches of n_per_class positive and n_per_class negative row indices."""

    def __init__(
        self,
        dataset: ProteinInteractionDataset,
        n_per_class: int = 4,
        random_seed: int = 0,
    ):
        negative_indices = dataset.selected_pairs.index[
            dataset.selected_pairs["label"] == 0
        ].to_numpy()
        self.positive_indices = dataset.selected_pairs.index[
            dataset.selected_pairs["label"] == 1
        ].to_numpy()
        n_batches = len(negative_indices) // n_per_class

        self.negative_batches = negative_indices[: n_batches * n_per_class].reshape(
            n_batches, n_per_class
        )
        self.n_per_class = n_per_class
        self.rng = np.random.default_rng(random_seed)

    def __len__(self) -> int:
        return len(self.negative_batches)

    def __iter__(self) -> Iterator[list[int]]:
        for negatives in self.negative_batches:
            positives = self.rng.choice(
                self.positive_indices, self.n_per_class, replace=False
            )
            yield positives.tolist() + negatives.tolist()


if __name__ == "__main__":
    from torch.utils.data import DataLoader

    tr_dataset = ProteinInteractionDataset(
        path_to_pos_data="./datasets/string_ppi_human_physical.csv",
        path_to_neg_data="./datasets/negatome_with_string_ids_filled.csv",
        mode="train",
        val_fraction=0.1,
        test_fraction=0.4,
        device="cuda:0",
    )
    infer_dataset = ProteinInteractionDataset(
        path_to_pos_data="./datasets/string_ppi_human_physical.csv",
        path_to_neg_data="./datasets/negatome_with_string_ids_filled.csv",
        mode="inference",
        val_fraction=0.1,
        test_fraction=0.4,
        device="cuda:0",
    )
    sampler = BalancedPairBatchSampler(tr_dataset, n_per_class=4)
    print(tr_dataset)
    print(infer_dataset)
    print(tr_dataset.selected_proteins)
    print(tr_dataset.selected_neg_pairs.head())
    print(tr_dataset.selected_pos_pairs.head())

    tr_dataloader = DataLoader(tr_dataset, batch_sampler=sampler)
    infer_dataloader = DataLoader(infer_dataset)
    id1, id2, seq1, seq2, label = next(iter(tr_dataloader))
    print(
        f"Interaction: {id1}-{id2} Label: {label}, \n"
        f"Sequence1: {seq1}, \n"
        f"Sequence2: {seq2}, \n"
    )
    id1, id2, seq1, seq2, label = next(iter(infer_dataloader))
    print(
        f"Interaction: {id1}-{id2} Label: {label}, \n"
        f"Sequence1: {seq1}, \n"
        f"Sequence2: {seq2}, \n"
    )

    tr_dataloader2 = DataLoader(
        tr_dataset, batch_sampler=sampler, collate_fn=batch_collate_aascales
    )
    embed1, embed2, mask1, mask2, label, id1, id2 = next(iter(tr_dataloader2))
    print(
        f"Interaction: {id1}-{id2} Label: {label}, \n"
        f"Embed1 shape: {embed1.shape}, \n"
        f"Embed2 shape: {embed2.shape}, \n"
        f"Mask1 shape: {mask1.shape}, \n"
        f"Mask2 shape: {mask2.shape}, \n"
    )
