"""Module for inference and testing scripts."""

from __future__ import annotations

import json
import os
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score  # type: ignore[import-untyped]
from torch import Tensor
from torch.nn import Module
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers.models.esm.configuration_esm import EsmConfig

from plmeval.dataset import (
    ProteinInteractionDataset,
    batch_collate_aascales,
    batch_collate_prott5,
)
from plmeval.model import EmbeddingsForPPIPrediction
from plmeval.pooling import Attention1dPoolingProjection

DATASETS = {
    "string-negatome": ProteinInteractionDataset,
    "bernett-gold": ProteinInteractionDataset,
}


class BaseInferer:
    """Inference loop for a trained model. Run the testing scheme."""

    def __init__(
        self,
        dataset: str,
        model_path: str,
        model_params: dict[str, Any],
        out_path: str | None = None,
        interaction_type: Literal["physical", "regulatory"] = "physical",
        embeddings: Literal["prott5", "aascales"] = "aascales",
        min_confidence_pos: int = 700,
        min_confidence_infer: int = 400,
        max_confidence_infer: int = 700,
        val_fraction: float = 0.1,
        test_fraction: float = 0.4,
        random_seed: int = 0,
        device: str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """
        Initialize the inference (or testing) setup.

        Parameters
        ----------
        dataset: string
            Which dataset should be used for inference.
        model: torch Module, optional
            The model needs to be tested or inferred. If None, model_path
            and model_params should be specified to load a model.
        model_path: string, optional
            Path to the expected model.
        model_params: dictionary, optional
            Parameters that was specified before the training of the model.
        out_path: string, optional
            If you want to save the predictions, specify a path.
        metric_name: string
            Metric to evaluate the test performance of the model.
        """
        self.dataset = dataset
        self.interaction_type = interaction_type
        self.min_confidence_pos = min_confidence_pos
        self.min_confidence_infer = min_confidence_infer
        self.max_confidence_infer = max_confidence_infer
        self.val_fraction = val_fraction
        self.test_fraction = test_fraction
        self.device = device
        self.embeddings = embeddings
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        self.model_path = model_path
        self.out_path = out_path
        self.random_seed = random_seed
        self.model_params = model_params
        self.model: Module
        self.model = self.load_model_from_file(
            model_path=model_path, model_params=model_params, device=device
        )
        self.dataset = dataset
        self.dtype = dtype

    @torch.no_grad()
    def run(self, mode: str = "test") -> Tensor:
        """
        Run inference loop whether for testing purposes or in-production.

        Parameters
        ----------
        mode: string
            Either 'test' or 'infer'. Whether to use all dataset samples or just the testing split.
            This can be handy when testing a pretrained model on your private dataset. Set 'infer'
            if you want to use your model in production.

        Returns
        -------
        test_losses: list of floats
            Test loss for each sample. Or any metric you will define. Calculates only if test_split_only is True.
        """
        self.model.eval()

        test_dataset = DATASETS[self.dataset](
            path_to_pos_data=f"./datasets/string_ppi_human_{self.interaction_type}.csv",
            path_to_neg_data="./datasets/negatome_with_string_ids_filled.csv",
            mode="test",
            min_confidence_pos=self.min_confidence_pos,
            val_fraction=self.val_fraction,
            test_fraction=self.test_fraction,
            device=self.device,
            random_seed=self.random_seed,
        )
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=1,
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

        save_path = os.path.join("results")
        if not os.path.exists(os.path.join(save_path)):
            os.makedirs(os.path.join(save_path))

        test_losses = []
        preds_list: list = []
        labels_list: list = []
        sample_ids1_list: list = []
        sample_ids2_list: list = []
        logits_list: list = []
        for (
            input_ids1,
            input_ids2,
            attn_mask1,
            attn_mask2,
            labels,
            protein_ids1,
            protein_ids2,
        ) in tqdm(test_dataloader):

            outputs = self.model(
                input_ids1=input_ids1.to(device=self.device, dtype=self.dtype),
                input_ids2=input_ids2.to(device=self.device, dtype=self.dtype),
                attention_mask1=attn_mask1.to(device=self.device, dtype=self.dtype),
                attention_mask2=attn_mask2.to(device=self.device, dtype=self.dtype),
                labels=labels.to(device=self.device, dtype=self.dtype),
            )
            test_loss = outputs.loss
            test_losses.append(test_loss.detach())

            labels = labels.squeeze(-1).long()
            # Get predictions
            preds = (outputs.logits.squeeze(-1) > 0).long()
            preds_list.extend(preds.cpu().detach().tolist())
            labels_list.extend(labels.cpu().detach().tolist())
            logits_list.extend(outputs.logits.squeeze(-1).cpu().detach().tolist())
            sample_ids1_list.extend(protein_ids1)
            sample_ids2_list.extend(protein_ids2)

        all_preds = np.array(preds_list)
        all_labels = np.array(labels_list)
        all_logits = np.array(logits_list)
        test_accuracy = accuracy_score(all_labels, all_preds)
        test_f1_w = f1_score(all_labels, all_preds, average="weighted")
        test_f1_mac = f1_score(all_labels, all_preds, average="macro")
        test_f1_mic = f1_score(all_labels, all_preds, average="micro")
        test_roc_auc = roc_auc_score(all_labels, all_logits)
        test_conf_matrix = confusion_matrix(all_labels, all_preds)
        print(
            f"TEST Accuracy: {test_accuracy:.4f}, F1 Score (weighted): {test_f1_w:.4f}, "
            + f"F1 Score (macro): {test_f1_mac:.4f}, Validation Loss: {torch.stack(test_losses).mean().item():.4f} "
            + f"F1 Score (micro): {test_f1_mic:.4f}, ROC AUC: {test_roc_auc:.4f}, Confusion Matrix: \n{test_conf_matrix}"
        )

        results_df = pd.DataFrame(
            {
                "protein_id1": sample_ids1_list,
                "protein_id2": sample_ids2_list,
                "predicted": preds_list,
                "label": labels_list,
                "logit": logits_list,
            }
        )
        results_df.to_csv(
            os.path.join(
                save_path, f"{self.model_params['model_name']}_predictions.csv"
            ),
            index=False,
        )

        self.model.train()
        return torch.stack(test_losses).cpu()

    def load_model_from_file(
        self, model_path: str, model_params: dict, device: str | None = None
    ) -> Module:
        """
        Load a pretrained model from file.

        Parameters
        ----------
        model_path: string
            Path to the file which is model saved.
        model_params: dictionary
            Parameters of the model is needed to initialize.

        Returns
        -------
        model: pytorch Module
            Pretrained model ready for inference, or continue training.
        """
        model_load_path = os.path.join(model_path, "model.pt")
        config = EsmConfig()
        config.update({"hidden_size": model_params["hidden_size"], "num_labels": 1})
        model: Module
        if self.embeddings == "prott5":
            model = Attention1dPoolingProjection(config)
        elif self.embeddings == "aascales":
            model = EmbeddingsForPPIPrediction(config)
        else:
            raise ValueError(
                f"Invalid embeddings type: {self.embeddings}. Choose from 'prott5' or 'aascales'."
            )
        state: dict[str, Tensor] = torch.load(
            model_load_path, map_location=device, weights_only=True
        )
        model.load_state_dict(state)
        model.to(device)  # type: ignore[arg-type]
        return model


if __name__ == "__main__":
    target_model_name = (
        "aascales_zscale_bilinear_stringnegatome_phys_conf950_lr1e4_seqlength1024"
    )
    model_path = os.path.join("models", target_model_name)
    model_params_path = os.path.join("models", f"{target_model_name}_params.json")
    with open(model_params_path, encoding="utf-8") as f:
        model_params = json.load(f)
    print(f"Loaded model parameters: {model_params}")
    inferer = BaseInferer(
        dataset="string-negatome",
        min_confidence_pos=950,
        # min_confidence_infer=400,
        # max_confidence_infer=700,
        val_fraction=0.1,
        test_fraction=0.4,
        interaction_type="physical",
        model_path=model_path,
        model_params=model_params,
        device="cuda:1" if torch.cuda.is_available() else "cpu",
        embeddings="aascales",
    )
    avg_test_loss = inferer.run(mode="test")
    print(f"Average test loss: {avg_test_loss.mean().item():.4f}")
