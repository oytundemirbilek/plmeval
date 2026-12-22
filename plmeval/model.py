""""""

from typing import Any

from torch import LongTensor, Tensor
from torch.nn import BCEWithLogitsLoss, Module
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.models.esm.configuration_esm import EsmConfig
from transformers.models.esm.modeling_esm import (
    EsmClassificationHead,
    EsmModel,
    EsmPreTrainedModel,
)
from transformers.utils.generic import can_return_tuple

from plmeval.pooling import (
    Attention1dPooling,
    Attention1dPoolingProjection,
    PetaHeadConfig,
)

# BaseModelOutputWithCrossAttentions,
# BaseModelOutputWithPoolingAndCrossAttentions,
# MaskedLMOutput,


# class Attention1dPoolingHead(nn.Module):
#     """Single-sequence path (non-PPI)."""

#     def __init__(self, config: PetaHeadConfig) -> None:
#         super().__init__()
#         self.attention1d = Attention1dPooling(config)
#         self.attention1d_projection = Attention1dPoolingProjection(config)

#     def forward(self, x: Tensor, attention_mask: Tensor) -> Tensor:
#         mask = attention_mask.unsqueeze(-1)
#         pooled = self.attention1d(x, input_mask=mask)
#         return self.attention1d_projection(pooled)


# class Attention1dPPIHead(nn.Module):
#     """PPI path: pool each protein, sum pair embeddings, then project."""

#     def __init__(self, config: PetaHeadConfig) -> None:
#         super().__init__()
#         self.pooling = Attention1dPooling(config)
#         self.projection = Attention1dPoolingProjection(config)

#     def forward(self, x: Tensor, attention_mask: Tensor) -> Tensor:
#         mask = attention_mask.unsqueeze(-1)
#         pooled = self.pooling(x, input_mask=mask)
#         batch_pairs = pooled.size(0) // 2
#         pair_repr = pooled.view(batch_pairs, 2, -1).sum(dim=1)
#         return self.projection(pair_repr)


class ProteinPairClassifier(EsmPreTrainedModel):
    """Protein pair classifier model based on ESM2."""

    def __init__(self, esmconfig: EsmConfig, petaconfig: PetaHeadConfig) -> None:
        super().__init__(esmconfig)
        self.num_labels = esmconfig.num_labels
        self.config = esmconfig

        self.esm = EsmModel(esmconfig, add_pooling_layer=False)
        self.classifier = EsmClassificationHead(esmconfig)
        # self.classifier = Attention1dPoolingProjection(petaconfig)
        self.pooling = Attention1dPooling(petaconfig)

        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids1: LongTensor | None = None,
        input_ids2: LongTensor | None = None,
        attention_mask1: Tensor | None = None,
        attention_mask2: Tensor | None = None,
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
        # CLS token representation is at index 0
        sequence_output = outputs1[0] + outputs2[0]
        # Attention pooling
        pooled1, residue_weights1 = self.pooling(outputs1[0], attention_mask1)
        pooled2, residue_weights2 = self.pooling(outputs2[0], attention_mask2)
        sequence_output = pooled1 + pooled2

        logits = self.classifier(sequence_output)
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
