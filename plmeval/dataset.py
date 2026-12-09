"""Module for your custom dataset and how it should be treated."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.nn import Module
from torch.utils.data import Dataset

ROOT_PATH = os.path.dirname(__file__)
DATA_PATH = os.path.join(ROOT_PATH, "..", "datasets")


def batch_collate_tokenize(
    batch: list[Tensor], tokenizer: Module, max_length: int
) -> tuple[Tensor, Tensor, Tensor, list[str]]:
    """Definition of how the batched data will be treated."""
    sample_ids, sample_data, labels = zip(*batch, strict=True)
    inputs = tokenizer(
        sample_data,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    return (
        inputs["input_ids"],
        inputs["attention_mask"],
        torch.stack(labels),
        list(sample_ids),
    )


class DeepLocDataset(Dataset):
    """A protein dataset class for common functionalities of DeepLoc data."""

    def __init__(
        self,
        path_to_data: str,
        mode: str = "inference",
        current_fold: int = 0,
        test_fold: int = 4,
        in_memory: bool = False,
        device: str | torch.device | None = None,
        random_seed: int = 0,
    ):
        """
        Dataset class to initialize data operations, cross validation and preprocessing.

        Parameters
        ----------
        path_to_data: string
            Path where the expected data is stored.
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
        self.in_memory = in_memory
        self.path_to_data = path_to_data
        self.current_fold = current_fold
        self.test_fold = test_fold
        if self.current_fold == self.test_fold:
            raise ValueError(
                "current_fold and test_fold should be different for train/validation/test splits."
            )
        if device is None:
            device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.random_seed = random_seed
        self.n_samples_total = self.get_number_of_samples()
        self.samples_ids = self.get_uniprot_accession()

        if mode != "inference" and in_memory:
            self.samples_labels = self.get_labels()

        if self.in_memory:
            self.loaded_samples = self.get_all_samples()

        if mode != "inference":
            self.tr_indices, self.val_indices, self.test_indices = (
                self.get_fold_indices()
            )

        if mode == "train":
            self.selected_indices = self.tr_indices
            if self.in_memory:
                self.samples_labels = self.samples_labels[self.selected_indices]
                self.loaded_samples = self.loaded_samples[self.selected_indices]
                self.samples_ids = self.samples_ids[self.selected_indices]
        elif mode == "validation":
            self.selected_indices = self.val_indices
            if self.in_memory:
                self.samples_labels = self.samples_labels[self.selected_indices]
                self.loaded_samples = self.loaded_samples[self.selected_indices]
                self.samples_ids = self.samples_ids[self.selected_indices]
        elif mode == "test":
            self.selected_indices = self.test_indices
            if self.in_memory:
                self.samples_labels = self.samples_labels[self.selected_indices]
                self.loaded_samples = self.loaded_samples[self.selected_indices]
                self.samples_ids = self.samples_ids[self.selected_indices]
        elif mode != "inference":
            raise ValueError(
                "mode should be 'train', 'validation', 'test', or 'inference'"
            )
        if mode == "inference":
            self.n_samples_in_split = self.n_samples_total
        else:
            self.n_samples_in_split = len(self.selected_indices)

    def __getitem__(self, index: int) -> tuple[str, list[str], Tensor | None]:
        """Get one sample."""
        sample_id = self.samples_ids[index]
        if self.in_memory:
            label = (
                None
                if self.mode == "inference"
                else torch.from_numpy(self.samples_labels[index : index + 1]).to(
                    self.device
                )
            )
            # sample_data = torch.from_numpy(self.loaded_samples[index]).to(self.device)
            sample_data = self.loaded_samples[index]
        else:
            sample_data, label = self.get_sample_data(index)
        return sample_id, sample_data, label

    def __len__(self) -> int:
        """Get length of dataset."""
        return self.n_samples_in_split

    def get_number_of_samples(self) -> int:
        """Find how many samples are expected in ALL dataset.

        E.g., number of images in the target folder, number of rows in dataframe.
        """
        with open(self.path_to_data, encoding="utf-8") as fp:
            n_lines = len(fp.readlines())
        return n_lines - 1

    def get_labels(self) -> np.ndarray:
        """Read and store labels in a numpy array.

        Returns
        -------
        labels: numpy ndarray
            An array stores the labels for each sample.
        """
        return pd.read_csv(self.path_to_data)["Soluble"].to_numpy()

    def get_uniprot_accession(self) -> np.ndarray:
        """Read and store Uniprot Accession IDs in a numpy array.

        Returns
        -------
        ids: numpy ndarray
            An array stores the Uniprot Accession IDs for each sample.
        """
        return pd.read_csv(self.path_to_data)["ACC"].to_numpy()

    # Currently unused.
    @staticmethod
    def encode_sequence(sequence: str) -> np.ndarray:
        """Encode a protein sequence into a numerical representation.

        Parameters
        ----------
        sequence: string
            A protein sequence to be encoded.

        Returns
        -------
        encoded_sequence: numpy ndarray
            A numpy array represents the encoded sequence.
        """
        # Example encoding: Convert each amino acid to its ASCII value.
        print(f"Encoding sequence: {sequence}")
        return np.array([ord(aa) for aa in sequence[0]], dtype=np.float32)

    def get_sample_data(self, index: int) -> tuple[list[str], Tensor]:
        """
        Get one sample data and its label (or any ground truth object).

        If we cannot or do not want to store all the samples in memory, we need to
        read the data based on selected indices (train, validation or test).

        Parameters
        ----------
        index: integer
            In-split index of the expected sample.
            (e.g., 2 means the 3rd sample from validation split if mode is 'validation')

        Returns
        -------
        tensor: torch Tensor
            A torch tensor represents the data for the sample.
        """

        def skip_unselected(row_idx: int) -> bool:
            if row_idx == 0:
                return False
            return row_idx != (self.selected_indices[index] + 1)

        # Read the data row based on the index and skip unselected rows.
        # This is a memory-efficient way to read only the required row from a potentially large CSV file.
        sample_data_row = pd.read_csv(self.path_to_data, skiprows=skip_unselected)
        # sample_data = (
        #     torch.from_numpy(
        #         sample_data_row[["Sequence"]]
        #         .apply(self.encode_sequence)["Sequence"]
        #         .to_numpy()
        #     )
        #     .float()
        #     .to(self.device)
        # )
        sample_data = sample_data_row["Sequence"][0]  # .to_list()
        sample_label = torch.from_numpy(sample_data_row["Soluble"].to_numpy()).to(
            self.device
        )
        return sample_data, sample_label

    def preprocess(self, data: Tensor) -> Tensor:  # noqa: PLR6301
        """Apply any preprocessing method here."""
        return data

    def get_all_samples(self) -> np.ndarray:
        """
        Convert data from all samples to the Torch Tensor objects to store in a list later.

        This function can be memory-consuming but time-saving, recommended to be used on small datasets.

        Returns
        -------
        all_data: np.ndarray
            A numpy array represents all data.
        """
        return pd.read_csv(self.path_to_data)["Sequence"].to_numpy()

    def get_fold_indices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        partition_ids = pd.read_csv(self.path_to_data)["Partition"].to_numpy()
        tr_indices = np.where(
            (partition_ids != self.current_fold) & (partition_ids != self.test_fold)
        )[0]
        val_indices = np.where(partition_ids == self.current_fold)[0]
        test_indices = np.where(partition_ids == self.test_fold)[0]
        return tr_indices, val_indices, test_indices

    def __repr__(self) -> str:
        """Return information about dataset as its string representation."""
        return (
            f"{self.__class__.__name__} dataset ({self.mode}) with:\n"
            f"n_samples_in_fold={self.n_samples_in_split}/{self.n_samples_total},\n"
            f"current fold:{self.current_fold + 1}/5, test fold:{self.test_fold + 1}/5,\n"
            f"length of splits: train={len(self.tr_indices)}, validation={len(self.val_indices)}, "
            f"test={len(self.test_indices)}"
        )


if __name__ == "__main__":
    from torch.utils.data import DataLoader

    dataset = DeepLocDataset(
        path_to_data="./datasets/deeploc_dataset_uniref50_check.csv",
        mode="train",
        current_fold=0,
        in_memory=True,
        test_fold=4,
    )
    print(dataset)

    dataloader = DataLoader(dataset, batch_size=10)
    acc_id, sequence, label = next(iter(dataloader))
    print(acc_id)
    print(sequence)
    print(label)
    print(f"Sequence shape: {len(sequence)}, Label shape: {label.shape}")
    print(dataset.loaded_samples)
