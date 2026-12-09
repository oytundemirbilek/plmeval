"""Module for inference and testing scripts."""

from __future__ import annotations

import json
import os
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.nn import Module
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import EsmForSequenceClassification, EsmTokenizer

from plmeval.dataset import DeepLocDataset, batch_collate_tokenize

DATASETS = {"deeploc": DeepLocDataset}


class BaseInferer:
    """Inference loop for a trained model. Run the testing scheme."""

    def __init__(
        self,
        dataset: str,
        model: Module | None = None,
        model_path: str | None = None,
        model_params: dict[str, Any] | None = None,
        out_path: str | None = None,
        metric_name: str = "mock_loss",
        random_seed: int = 0,
        device: str | None = None,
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
        self.device = device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        self.model_path = model_path
        self.out_path = out_path
        self.random_seed = random_seed
        self.model_params = model_params
        self.model: Module
        self.tokenizer: Module
        if model is None:
            if model_params is None:
                raise ValueError("Specify a model or model params and its path.")
            if model_path is None:
                raise ValueError("Specify a model or model params and its path.")
            self.model, self.tokenizer = self.load_model_from_file(
                model_path=model_path, model_params=model_params, device=device
            )

        else:
            self.model = model

        self.dataset = dataset

    @torch.no_grad()
    def run(self, mode: str = "test", current_fold: int = 0) -> Tensor:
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
            path_to_data="./datasets/deeploc_dataset_uniref50_check.csv",
            mode=mode,  # either 'test' or 'inference'
            test_fold=current_fold + 1,
            current_fold=current_fold,
            random_seed=self.random_seed,
            device=self.device,
            in_memory=True,  # Load all data into memory for faster training
        )
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=partial(
                batch_collate_tokenize,
                tokenizer=self.tokenizer,
                max_length=self.model_params["token_length"],
            ),
        )

        save_path = os.path.join("results")
        if not os.path.exists(os.path.join(save_path)):
            os.makedirs(os.path.join(save_path))

        test_losses = []
        preds_list: list = []
        labels_list: list = []
        sample_ids_list: list = []
        for batch in tqdm(test_dataloader):
            input_ids, attention_mask, labels, sample_ids = [
                b.to(self.device) if isinstance(b, Tensor) else b for b in batch
            ]

            outputs = self.model(
                input_ids=input_ids, attention_mask=attention_mask, labels=labels
            )
            if mode == "test":
                test_loss = outputs.loss
                test_losses.append(test_loss.detach())

            # Get predictions
            preds = torch.argmax(outputs.logits, dim=1)
            preds_list.extend(preds.cpu().detach().tolist())
            labels_list.extend(labels.cpu().detach().tolist()[0])
            sample_ids_list.extend(sample_ids)

        results_df = pd.DataFrame(
            {
                "ACC": sample_ids_list,
                "SolublePredicted": preds_list,
                "SolubleLabel": labels_list,
            }
        )
        results_df.to_csv(os.path.join(save_path, f"deeploc_predictions.csv"))

        self.model.train()
        return torch.stack(test_losses).cpu()

    @staticmethod
    def load_model_from_file(
        model_path: str, model_params: dict[str, Any], device: str | None = None
    ) -> tuple[Module, Module]:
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
        tokenizer = EsmTokenizer.from_pretrained(model_params["pretrained_model"])
        model = EsmForSequenceClassification.from_pretrained(model_path, num_labels=2)
        model.to(device)  # type: ignore[arg-type]
        return model, tokenizer


if __name__ == "__main__":
    with open("models/esm2_t30_150M_UR50D_params.json", encoding="utf-8") as f:
        model_params = json.load(f)
    print(f"Loaded model parameters: {model_params}")
    inferer = BaseInferer(
        dataset="deeploc",
        model_path="./models/esm2_t30_150M_UR50D/fold0_model",
        model_params=model_params,
        device="cuda:2" if torch.cuda.is_available() else "cpu",
    )
    inferer.run(mode="test", current_fold=0)
