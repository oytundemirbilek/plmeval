"""Module containing the D-SCRIPT model and its components."""

import torch
from torch import Tensor
from torch.nn import (
    BatchNorm2d,
    Conv2d,
    Dropout,
    Linear,
    MaxPool2d,
    Module,
    Parameter,
    ReLU,
    Sigmoid,
)


class FullyConnected(Module):
    """
    Part 1 of the contact prediction module.

    Combines two projected embeddings of dimension ``d`` into a ``2d`` input
    ``[|z0 - z1| ; z0 * z1]`` and convolves it into a broadcast tensor.

    Parameters
    ----------
    embed_dim : int
        Dimension ``d`` of each input embedding.
    hidden_dim : int
        Hidden dimension ``h`` of the broadcast tensor.
    """

    def __init__(self, embed_dim: int, hidden_dim: int) -> None:
        super().__init__()

        self.D = embed_dim
        self.H = hidden_dim
        self.conv = Conv2d(2 * self.D, self.H, 1)
        self.batchnorm = BatchNorm2d(self.H)
        self.activation = ReLU()

    def forward(self, z0: Tensor, z1: Tensor) -> Tensor:
        """
        Build the broadcast tensor from two projected embeddings.

        Parameters
        ----------
        z0 : Tensor
            Projected embedding of shape ``(b, N, d)``.
        z1 : Tensor
            Projected embedding of shape ``(b, M, d)``.

        Returns
        -------
        Tensor
            Broadcast tensor of shape ``(b, h, N, M)``.
        """

        # z0 is (b,N,d), z1 is (b,M,d)
        """
        z0 = self.proj(z0)
        z1 = self.proj(z1)
        """

        z0 = z0.transpose(1, 2)
        z1 = z1.transpose(1, 2)

        # z0 is (b,d,N), z1 is (b,d,M)

        z_dif = torch.abs(z0.unsqueeze(3) - z1.unsqueeze(2))  # (b, d, N)
        z_mul = z0.unsqueeze(3) * z1.unsqueeze(2)
        z_cat = torch.cat([z_dif, z_mul], 1)

        c = self.conv(z_cat)
        c = self.activation(c)
        c = self.batchnorm(c)

        return c


class ContactCNN(Module):
    """
    Residue contact prediction module.

    Turns two projected embeddings into a contact map.

    Parameters
    ----------
    embed_dim : int
        Dimension ``d`` of each input embedding.
    hidden_dim : int, default=50
        Hidden dimension ``h`` of the broadcast tensor.
    width : int, default=7
        Width of the convolutional filter.
    """

    def __init__(self, embed_dim: int, hidden_dim: int = 50, width: int = 7) -> None:
        super().__init__()

        self.hidden = FullyConnected(embed_dim, hidden_dim)

        self.conv = Conv2d(hidden_dim, 1, width, padding=width // 2)
        self.batchnorm = BatchNorm2d(1)
        self.activation = Sigmoid()
        self.clip()

    def clip(self) -> None:
        """
        Force the convolutional layer to be transpose invariant.

        :meta private:
        """
        w = self.conv.weight
        self.conv.weight.data[:] = 0.5 * (w + w.transpose(2, 3))

    def forward(self, z0: torch.Tensor, z1: torch.Tensor) -> torch.Tensor:
        """
        Predict the contact map from two projected embeddings.

        Parameters
        ----------
        z0 : Tensor
            Projected embedding of shape ``(b, N, d)``.
        z1 : Tensor
            Projected embedding of shape ``(b, M, d)``.

        Returns
        -------
        Tensor
            Contact map of shape ``(b, 1, N, M)``.
        """
        C = self.cmap(z0, z1)
        return self.predict(C)

    def cmap(self, z0: Tensor, z1: Tensor) -> Tensor:
        """
        Compute the broadcast tensor via ``FullyConnected``.

        Parameters
        ----------
        z0 : Tensor
            Projected embedding of shape ``(b, N, d)``.
        z1 : Tensor
            Projected embedding of shape ``(b, M, d)``.

        Returns
        -------
        Tensor
            Broadcast tensor of shape ``(b, h, N, M)``.
        """
        C = self.hidden(z0, z1)
        return C

    def predict(self, C: Tensor) -> Tensor:
        """
        Predict the contact map from the broadcast tensor.

        Parameters
        ----------
        C : Tensor
            Broadcast tensor of shape ``(b, h, N, M)``.

        Returns
        -------
        Tensor
            Contact map of shape ``(b, 1, N, M)``.
        """

        # S is (b,N,M)
        s = self.conv(C)
        s = self.batchnorm(s)
        s = self.activation(s)
        return s


class FullyConnectedEmbed(Module):
    """
    Protein projection module.

    Projects a language model embedding down to a low-dimensional,
    interaction-aware representation.

    Parameters
    ----------
    nin : int
        Size of the language model output.
    nout : int
        Dimension of the projection.
    dropout : float, default=0.5
        Proportion of weights to drop out.
    """

    def __init__(self, nin: int, nout: int, dropout: float = 0.5) -> None:
        super().__init__()
        self.nin = nin
        self.nout = nout
        self.dropout_p = dropout

        self.transform = Linear(nin, nout)
        self.drop = Dropout(p=self.dropout_p)
        self.activation = ReLU()

    def forward(self, x: Tensor) -> Tensor:
        """
        Project a language model embedding.

        Parameters
        ----------
        x : Tensor
            Language model embedding of shape ``(b, N, d0)``.

        Returns
        -------
        Tensor
            Projected embedding of shape ``(b, N, d)``.
        """
        t = self.transform(x)
        t = self.activation(t)
        t = self.drop(t)
        return t


class ModelInteraction(Module):
    def __init__(
        self,
        embedding: FullyConnectedEmbed,
        contact: ContactCNN,
        pool_size: int = 9,
        gamma_init: float = 0,
    ) -> None:
        """
        Main D-SCRIPT model.

        Holds the projection and contact modules, and pools the contact map
        into an interaction probability.

        Parameters
        ----------
        embedding : FullyConnectedEmbed
            Projection module.
        contact : ContactCNN
            Contact prediction module.
        pool_size : int, default=9
            Width of the max-pool.
        gamma_init : float, default=0
            Initial value of ``gamma`` for the global pooling threshold.
        """
        super().__init__()
        self.activation = Sigmoid()

        self.embedding = embedding
        self.contact = contact

        self.pool_size = pool_size
        self.maxPool = MaxPool2d(pool_size, padding=pool_size // 2)

        self.gamma = Parameter(torch.FloatTensor([gamma_init]))
        # self.xx = Parameter(torch.arange(2000), requires_grad=False)

        self.clip()

    def clip(self) -> None:
        """
        Clamp model values.

        :meta private:
        """
        self.contact.clip()
        self.gamma.data.clamp_(min=0)

    def cpred(self, z0: Tensor, z1: Tensor) -> Tensor:
        """
        Project both embeddings and predict their contact map.

        Parameters
        ----------
        z0 : Tensor
            Language model embedding of shape ``(b, N, d0)``.
        z1 : Tensor
            Language model embedding of shape ``(b, M, d0)``.

        Returns
        -------
        Tensor
            Contact map of shape ``(b, 1, N, M)``.
        """
        e0 = self.embedding(z0)
        e1 = self.embedding(z1)

        B = self.contact.cmap(e0, e1)
        C = self.contact.predict(B)
        return C

    def map_predict(self, z0: Tensor, z1: Tensor) -> tuple[Tensor, Tensor]:
        """
        Predict the pooled contact map and the interaction probability.

        Parameters
        ----------
        z0 : Tensor
            Language model embedding of shape ``(b, N, d0)``.
        z1 : Tensor
            Language model embedding of shape ``(b, M, d0)``.

        Returns
        -------
        yhat : Tensor
            Max-pooled contact map.
        phat : Tensor
            Scalar probability of interaction.
        """
        yhat = self.cpred(z0, z1)

        # if self.do_w:
        #     N, M = C.shape[2:]

        #     x1 = -1 * torch.square(
        #         (self.xx[:N] + 1 - ((N + 1) / 2)) / (-1 * ((N + 1) / 2))
        #     )

        #     x2 = -1 * torch.square(
        #         (self.xx[:M] + 1 - ((M + 1) / 2)) / (-1 * ((M + 1) / 2))
        #     )

        #     x1 = torch.exp(self.lambda_ * x1)
        #     x2 = torch.exp(self.lambda_ * x2)

        #     W = x1.unsqueeze(1) * x2
        #     W = (1 - self.theta) * W + self.theta
        #     yhat = C * W

        yhat = self.maxPool(yhat)

        # Mean of contact predictions where p_ij > mu + gamma*sigma
        mu = torch.mean(yhat)
        sigma = torch.var(yhat)
        # Q = torch.relu(yhat - mu)
        Q = torch.relu(yhat - mu - (self.gamma * sigma))
        phat = torch.sum(Q) / (torch.sum(torch.sign(Q)) + 1)
        phat = self.activation(phat).squeeze()
        return yhat, phat

    def forward(self, z0: Tensor, z1: Tensor) -> Tensor:
        """
        Predict the probability that two proteins interact.

        Parameters
        ----------
        z0 : Tensor
            Language model embedding of shape ``(b, N, d0)``.
        z1 : Tensor
            Language model embedding of shape ``(b, M, d0)``.

        Returns
        -------
        Tensor
            Scalar probability of interaction.
        """
        _, phat = self.map_predict(z0, z1)
        return phat


class DSCRIPTModel(Module):
    """
    D-SCRIPT model built from its hyperparameters.

    Parameters
    ----------
    emb_nin : int
        Size of the language model output.
    emb_nout : int
        Dimension of the projection.
    emb_dropout : float
        Proportion of weights to drop out in the projection.
    con_embed_dim : int
        Dimension ``d`` of the contact module input.
    con_hidden_dim : int
        Hidden dimension ``h`` of the broadcast tensor.
    con_width : int
        Width of the convolutional filter.
    pool_size : int, default=9
        Width of the max-pool.
    gamma_init : float, default=0
        Initial value of ``gamma`` for the global pooling threshold.
    """

    def __init__(
        self,
        emb_nin: int,
        emb_nout: int,
        emb_dropout: float,
        con_embed_dim: int,
        con_hidden_dim: int,
        con_width: int,
        pool_size: int = 9,
        gamma_init: float = 0,
    ) -> None:
        embedding = FullyConnectedEmbed(emb_nin, emb_nout, emb_dropout)
        contact = ContactCNN(con_embed_dim, con_hidden_dim, con_width)
        self.interaction = ModelInteraction(
            embedding=embedding,
            contact=contact,
            pool_size=pool_size,
            gamma_init=gamma_init,
        )

    def forward(self, z0: Tensor, z1: Tensor) -> Tensor:
        """
        Predict the probability that two proteins interact.

        Parameters
        ----------
        z0 : Tensor
            Language model embedding of shape ``(b, N, d0)``.
        z1 : Tensor
            Language model embedding of shape ``(b, M, d0)``.

        Returns
        -------
        Tensor
            Scalar probability of interaction.
        """
        return self.interaction(z0, z1)
