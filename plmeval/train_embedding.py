"""Module for training script."""

from __future__ import annotations

import json
import os
from typing import Literal

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score  # type: ignore[import-untyped]
from torch.nn import Module
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers.models.esm.configuration_esm import EsmConfig

from plmeval.dataset import (
    BalancedPairBatchSampler,
    ProteinInteractionDataset,
    batch_collate_aascales,
    batch_collate_prott5,
)
from plmeval.model import EmbeddingsForPPIPrediction
from plmeval.pooling import Attention1dPoolingProjection
from plmeval.utils import EarlyStopping

# We used 35813 (part of the Fibonacci Sequence) as the seed when we conducted experiments
# These two options should be seed to ensure reproducible (If you are using cudnn backend)
# https://pytorch.org/docs/stable/notes/randomness.html
if torch.cuda.is_available():
    from torch.backends import cudnn

    cudnn.deterministic = True
    cudnn.benchmark = False

FILE_PATH = os.path.dirname(__file__)

DATASETS = {
    "string-negatome": ProteinInteractionDataset,
    "bernett-gold": ProteinInteractionDataset,
}


class BaseTrainer:
    """Wrapper around training function to save all the training parameters."""

    def __init__(
        self,
        # Data related:
        dataset: str,
        # Training related:
        n_epochs: int,
        learning_rate: float,
        interaction_type: Literal["physical", "regulatory"] = "physical",
        embeddings: Literal["prott5", "aascales"] = "prott5",
        hidden_size: int = 1024,
        min_confidence_pos: int = 700,
        max_sequence_length: int = 1024,
        val_fraction: float = 0.1,
        test_fraction: float = 0.4,
        weight_decay: float = 0.001,
        n_per_class_in_batch: int = 4,
        validation_period: int = 5,
        patience: int | None = None,
        # Model related:
        model_name: str = "default_model_name",
        random_seed: int = 0,
        device: str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        self.device = device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.random_seed = random_seed
        self.dataset = dataset
        self.interaction_type = interaction_type
        self.min_confidence_pos = min_confidence_pos
        self.max_sequence_length = max_sequence_length
        self.hidden_size = hidden_size
        self.embeddings = embeddings
        self.val_fraction = val_fraction
        self.test_fraction = test_fraction
        self.n_epochs = n_epochs
        self.n_per_class_in_batch = n_per_class_in_batch
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.patience = patience
        self.validation_period = validation_period
        self.model_name = model_name
        self.model_save_path = os.path.join(FILE_PATH, "..", "models", model_name)
        if not os.path.exists(self.model_save_path):
            os.makedirs(self.model_save_path)

        self.model_params_save_path = os.path.join(
            FILE_PATH, "..", "models", model_name + "_params.json"
        )
        with open(self.model_params_save_path, "w", encoding="utf-8") as f:
            json.dump(self.__dict__, f, indent=4)

        self.dtype = dtype
        self.val_score_per_epoch: list[float] = []

    def __repr__(self) -> str:
        """Return string representation of the Trainer as training parameters."""
        return str(self.__dict__)

    @torch.no_grad()
    def validate(self, model: Module, val_dataloader: DataLoader) -> float:
        """Run validation loop."""
        model.eval()
        val_losses: list = []
        preds_list: list = []
        labels_list: list = []
        logits_list: list = []
        for (
            input_ids1,
            input_ids2,
            attn_mask1,
            attn_mask2,
            labels,
            _,
            _,
        ) in tqdm(val_dataloader):

            outputs = model(
                input_ids1=input_ids1.to(device=self.device, dtype=self.dtype),
                input_ids2=input_ids2.to(device=self.device, dtype=self.dtype),
                attention_mask1=attn_mask1.to(device=self.device, dtype=self.dtype),
                attention_mask2=attn_mask2.to(device=self.device, dtype=self.dtype),
                labels=labels.to(device=self.device, dtype=self.dtype),
            )
            val_loss = outputs.loss
            val_losses.append(val_loss.detach())

            labels = labels.squeeze(-1).long()
            # Get predictions
            preds = (outputs.logits.squeeze(-1) > 0).long()
            preds_list.extend(preds.cpu().detach().tolist())
            labels_list.extend(labels.cpu().detach().tolist())
            logits_list.extend(outputs.logits.squeeze(-1).cpu().detach().tolist())

        all_preds = np.array(preds_list)
        all_labels = np.array(labels_list)
        all_logits = np.array(logits_list)
        val_accuracy = accuracy_score(all_labels, all_preds)
        val_f1_w = f1_score(all_labels, all_preds, average="weighted")
        val_f1_mac = f1_score(all_labels, all_preds, average="macro")
        val_f1_mic = f1_score(all_labels, all_preds, average="micro")
        roc_auc = roc_auc_score(all_labels, all_logits)
        conf_matrix = confusion_matrix(all_labels, all_preds)
        print(
            f"Validation Accuracy: {val_accuracy:.4f}, F1 Score (weighted): {val_f1_w:.4f}, "
            + f"F1 Score (macro): {val_f1_mac:.4f}, Validation Loss: {torch.stack(val_losses).mean().item():.4f} "
            + f"F1 Score (micro): {val_f1_mic:.4f}, ROC AUC: {roc_auc:.4f}, Confusion Matrix: \n{conf_matrix}"
        )

        model.train()
        return float(roc_auc)

    def train(self, checkpoint_path: str | None = None) -> Module:
        """Train model."""
        tr_dataset = DATASETS[self.dataset](
            path_to_pos_data=f"./datasets/string_ppi_human_{self.interaction_type}.csv",
            path_to_neg_data=None,
            mode="train",
            min_confidence_pos=self.min_confidence_pos,
            max_sequence_length=self.max_sequence_length,
            val_fraction=self.val_fraction,
            test_fraction=self.test_fraction,
            device=self.device,
            random_seed=self.random_seed,
        )
        val_dataset = DATASETS[self.dataset](
            path_to_pos_data=f"./datasets/string_ppi_human_{self.interaction_type}.csv",
            path_to_neg_data=None,
            mode="validation",
            min_confidence_pos=self.min_confidence_pos,
            max_sequence_length=self.max_sequence_length,
            val_fraction=self.val_fraction,
            test_fraction=self.test_fraction,
            device=self.device,
            random_seed=self.random_seed,
        )
        tr_batch_sampler = BalancedPairBatchSampler(
            tr_dataset, n_per_class=self.n_per_class_in_batch
        )

        # Load pre-trained ESM2 model and tokenizer
        config = EsmConfig()
        config.update({"hidden_size": self.hidden_size, "num_labels": 1})
        model: Module
        if self.embeddings == "prott5":
            model = Attention1dPoolingProjection(config)
        elif self.embeddings == "aascales":
            model = EmbeddingsForPPIPrediction(config)
        else:
            raise ValueError(
                f"Invalid embeddings type: {self.embeddings}. Choose from 'prott5' or 'aascales'."
            )
        model.to(self.device, dtype=self.dtype)  # type: ignore[arg-type]
        model.train()
        optimizer = AdamW(
            model.parameters(), weight_decay=self.weight_decay, lr=self.learning_rate
        )
        early_stopping = EarlyStopping(self.patience)

        tr_dataloader = DataLoader(
            tr_dataset,
            batch_sampler=tr_batch_sampler,
            collate_fn=(
                batch_collate_prott5
                if self.embeddings == "prott5"
                else batch_collate_aascales
            ),
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=self.n_per_class_in_batch * 2,
            shuffle=False,
            collate_fn=(
                batch_collate_prott5
                if self.embeddings == "prott5"
                else batch_collate_aascales
            ),
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
        )
        print(len(tr_dataset), len(tr_batch_sampler))
        print(len(val_dataset))
        print(val_dataset.selected_pairs["label"].value_counts())

        best_val_score = 0.0
        for epoch in range(self.n_epochs):
            tr_losses = []
            val_scores = []
            if checkpoint_path is not None and epoch == 0:
                val_score = self.validate(model, val_dataloader)
                best_val_score = val_score
                self.val_score_per_epoch.append(val_score)

            for (
                input_ids1,
                input_ids2,
                attn_mask1,
                attn_mask2,
                labels,
                _,
                _,
            ) in tqdm(tr_dataloader):
                optimizer.zero_grad()

                outputs = model(
                    input_ids1=input_ids1.to(device=self.device, dtype=self.dtype),
                    input_ids2=input_ids2.to(device=self.device, dtype=self.dtype),
                    attention_mask1=attn_mask1.to(device=self.device, dtype=self.dtype),
                    attention_mask2=attn_mask2.to(device=self.device, dtype=self.dtype),
                    labels=labels.to(device=self.device, dtype=self.dtype),
                )
                tr_loss = outputs.loss

                tr_loss.backward()
                optimizer.step()

                tr_losses.append(tr_loss.detach())
                tqdm.write(
                    f"Epoch: {epoch + 1}/{self.n_epochs} | Batch Tr. Loss: {tr_loss.item()}"
                )
            avg_tr_loss = torch.stack(tr_losses).mean().item()
            print(
                f"Epoch: {epoch + 1}/{self.n_epochs} | Avg. Tr. Loss: {avg_tr_loss:.4f}"
            )

            if (epoch + 1) % self.validation_period == 0:
                val_score = self.validate(model, val_dataloader)

                self.val_score_per_epoch.append(val_score)
                val_scores.append(val_score)
                early_stopping.step(val_score)
                if early_stopping.check_patience():
                    break

                if val_score > best_val_score:
                    print(
                        f"Validation score improved from {best_val_score:.4f} to {val_score:.4f}. Saving model..."
                    )
                    torch.save(
                        model.state_dict(),
                        os.path.join(self.model_save_path, "model.pt"),
                    )
                    best_val_score = val_score

        return model


if __name__ == "__main__":
    # NOTE 1: 1-5 epochs are usually enough for fine-tuning. More epochs likely lead to overfitting.
    # NOTE 2: cuda:2 is used for training on the server. Change it to cuda or cpu if you are running locally.
    # NOTE 3: token_length and batch_size together should be adjusted based on your GPU memory. Below settings
    # approximately use ~34GB GPU memory. token_length should be selected based on the sequence length distribution of
    # the dataset. For example, if the dataset has many sequences longer than 512, you may want to increase token_length
    # to 1024 or 2048. However, in order to fit this length into memory, you may consider to reduce batch_size. Or you
    # may use another model with smaller number of parameters (e.g., facebook/esm2_t6_8M_UR50D) to reduce memory usage.
    trainer = BaseTrainer(
        dataset="string-negatome",
        min_confidence_pos=950,
        interaction_type="physical",
        max_sequence_length=1024,
        embeddings="aascales",
        hidden_size=532,
        n_epochs=100,
        learning_rate=1e-4,
        n_per_class_in_batch=64,
        model_name="aascales_zscale_bilinear_stringnegatome_phys_conf950_lr1e4_seqlength1024",
        validation_period=1,
        device="cuda:2" if torch.cuda.is_available() else "cpu",
    )
    trainer.train(checkpoint_path=None)
