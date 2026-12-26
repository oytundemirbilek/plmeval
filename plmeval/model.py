"""Module containing the ESM2-based protein pair interaction prediction model."""

import math
from typing import Any

from torch import LongTensor, Tensor
from torch.nn import BCEWithLogitsLoss, Bilinear, Module
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.models.esm.configuration_esm import EsmConfig
from transformers.models.esm.modeling_esm import EsmModel, EsmPreTrainedModel
from transformers.utils.generic import can_return_tuple

from plmeval.pooling import Attention1dPooling, Attention1dPoolingProjection


class PPIPredictionHead(Module):
    """Protein pair interaction prediction head."""

    def __init__(self, config: EsmConfig) -> None:
        super().__init__()
        self.classifier = Attention1dPoolingProjection(config)
        self.pooling = Attention1dPooling(config)

    def forward(
        self, x1: Tensor, x2: Tensor, mask1: Tensor, mask2: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        # print(f"x1 shape: {x1.shape}, x2 shape: {x2.shape}")
        # print(f"mask1 shape: {mask1.shape}, mask2 shape: {mask2.shape}")
        pooled1, residue_weights1 = self.pooling(x1, mask1.unsqueeze(-1))
        pooled2, residue_weights2 = self.pooling(x2, mask2.unsqueeze(-1))
        logits = self.classifier(pooled1, pooled2)
        return logits, residue_weights1, residue_weights2


class EmbeddingsForPPIPrediction(Module):
    """Protein pair interaction prediction head."""

    def __init__(self, config: EsmConfig) -> None:
        super().__init__()
        self.predictor = PPIPredictionHead(config)

    @can_return_tuple
    def forward(
        self,
        input_ids1: LongTensor,
        input_ids2: LongTensor,
        attention_mask1: Tensor,
        attention_mask2: Tensor,
        labels: Tensor | None = None,
    ) -> tuple | SequenceClassifierOutput:
        logits, residue_weights1, residue_weights2 = self.predictor(
            input_ids1,
            input_ids2,
            attention_mask1.squeeze(-1),
            attention_mask2.squeeze(-1),
        )
        if labels is None:
            return SequenceClassifierOutput(
                loss=None,
                logits=logits,
                # hidden_states=outputs1.hidden_states,
                attentions=residue_weights1,
            )
        else:
            loss_fct = BCEWithLogitsLoss()
            loss = loss_fct(logits, labels)
            return SequenceClassifierOutput(
                loss=loss,
                logits=logits,
                # hidden_states=outputs1.hidden_states,
                attentions=residue_weights2,
            )


class EsmForPPIPrediction(EsmPreTrainedModel):
    """Protein pair classifier model based on ESM2."""

    def __init__(self, config: EsmConfig) -> None:
        super().__init__(config)
        self.num_labels = config.num_labels
        self.config = config

        self.esm = EsmModel(config, add_pooling_layer=False)
        # self.esm.requires_grad_(False)  # Freeze ESM model parameters
        # self.esm.eval()  # Set ESM model to evaluation mode
        # self.classifier = EsmClassificationHead(config)
        self.predictor = PPIPredictionHead(config)

        self.post_init()

    def _init_weights(self, module: Module) -> None:
        if isinstance(module, Bilinear):
            bound = 1 / math.sqrt(module.weight.size(1))
            module.weight.data.uniform_(-bound, bound)
            if module.bias is not None:
                module.bias.data.uniform_(-bound, bound)
        else:
            super()._init_weights(module)

    @can_return_tuple
    def forward(
        self,
        input_ids1: LongTensor,
        input_ids2: LongTensor,
        attention_mask1: Tensor,
        attention_mask2: Tensor,
        position_ids1: LongTensor | None = None,
        position_ids2: LongTensor | None = None,
        inputs_embeds1: Tensor | None = None,
        inputs_embeds2: Tensor | None = None,
        labels: LongTensor | None = None,
        **kwargs: Any,
    ) -> tuple | SequenceClassifierOutput:
        outputs1 = self.esm(
            input_ids1,
            attention_mask=attention_mask1,
            position_ids=position_ids1,
            inputs_embeds=inputs_embeds1,
            **kwargs,
        )
        outputs2 = self.esm(
            input_ids2,
            attention_mask=attention_mask2,
            position_ids=position_ids2,
            inputs_embeds=inputs_embeds2,
            **kwargs,
        )

        logits, _, _ = self.predictor(
            outputs1[0], outputs2[0], attention_mask1, attention_mask2
        )

        if labels is None:
            return SequenceClassifierOutput(
                loss=None,
                logits=logits,
                hidden_states=outputs1.hidden_states,
                attentions=outputs1.attentions,
            )
        else:
            loss_fct = BCEWithLogitsLoss()
            loss = loss_fct(logits, labels)
            return SequenceClassifierOutput(
                loss=loss,
                logits=logits,
                hidden_states=outputs1.hidden_states,
                attentions=outputs1.attentions,
            )


if __name__ == "__main__":
    from transformers import EsmTokenizer

    tokenizer = EsmTokenizer.from_pretrained("facebook/esm2_t30_150M_UR50D")
    model = EsmForPPIPrediction.from_pretrained(
        "facebook/esm2_t30_150M_UR50D", num_labels=1
    )

    seq1 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
    seq2 = "GILFVRDGVVRVYQG"
    seq3 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQGILFVRDGVVRVYQG"
    seq4 = "MRSLLILVLCFLPLAALG"
    inputs1 = tokenizer([seq1, seq2], return_tensors="pt", padding=True)
    inputs2 = tokenizer([seq3, seq4], return_tensors="pt", padding=True)

    inputs_single1 = tokenizer([seq2], return_tensors="pt")
    inputs_single2 = tokenizer([seq4], return_tensors="pt")

    outputs = model(
        input_ids1=inputs1["input_ids"],
        input_ids2=inputs2["input_ids"],
        attention_mask1=inputs1["attention_mask"],
        attention_mask2=inputs2["attention_mask"],
        labels=Tensor([[1.0], [0.0]]),
    )
    outputs_single = model(
        input_ids1=inputs_single1["input_ids"],
        input_ids2=inputs_single2["input_ids"],
        attention_mask1=inputs_single1["attention_mask"],
        attention_mask2=inputs_single2["attention_mask"],
    )
    print(outputs)
    print(outputs_single)

    max_difference = (outputs_single.logits[0] - outputs.logits[1]).abs().max().item()
    print(f"Max difference between single and batch tokenization: {max_difference:.2e}")
