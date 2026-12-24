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
    Performs part 1 of Contact Prediction Module. Takes embeddings from Projection module and produces broadcast tensor.

    Input embeddings of dimension :math:`d` are combined into a :math:`2d` length MLP input :math:`z_{cat}`, where :math:`z_{cat} = [z_0 \\ominus z_1 | z_0 \\odot z_1]`

    :param embed_dim: Output dimension of `dscript.models.embedding <#module-dscript.models.embedding>`_ model :math:`d` [default: 100]
    :type embed_dim: int
    :param hidden_dim: Hidden dimension :math:`h` [default: 50]
    :type hidden_dim: int
    :param activation: Activation function for broadcast tensor [default: torch.ReLU()]
    :type activation: torch.Module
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
        :param z0: Projection module embedding :math:`(b \\times N \\times d)`
        :type z0: torch.Tensor
        :param z1: Projection module embedding :math:`(b \\times M \\times d)`
        :type z1: torch.Tensor
        :return: Predicted broadcast tensor :math:`(b \\times N \\times M \\times h)`
        :rtype: torch.Tensor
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
    Residue Contact Prediction Module. Takes embeddings from Projection module and produces contact map, output of Contact module.

    :param embed_dim: Output dimension of `dscript.models.embedding <#module-dscript.models.embedding>`_ model :math:`d` [default: 100]
    :type embed_dim: int
    :param hidden_dim: Hidden dimension :math:`h` [default: 50]
    :type hidden_dim: int
    :param width: Width of convolutional filter :math:`2w+1` [default: 7]
    :type width: int
    :param activation: Activation function for final contact map [default: torch.Sigmoid()]
    :type activation: torch.Module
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
        :param z0: Projection module embedding :math:`(b \\times N \\times d)`
        :type z0: torch.Tensor
        :param z1: Projection module embedding :math:`(b \\times M \\times d)`
        :type z1: torch.Tensor
        :return: Predicted contact map :math:`(b \\times N \\times M)`
        :rtype: torch.Tensor
        """
        C = self.cmap(z0, z1)
        return self.predict(C)

    def cmap(self, z0: Tensor, z1: Tensor) -> Tensor:
        """
        Calls `dscript.models.contact.FullyConnected <#module-dscript.models.contact.FullyConnected>`_.

        :param z0: Projection module embedding :math:`(b \\times N \\times d)`
        :type z0: torch.Tensor
        :param z1: Projection module embedding :math:`(b \\times M \\times d)`
        :type z1: torch.Tensor
        :return: Predicted contact broadcast tensor :math:`(b \\times N \\times M \\times h)`
        :rtype: torch.Tensor
        """
        C = self.hidden(z0, z1)
        return C

    def predict(self, C: Tensor) -> Tensor:
        """
        Predict contact map from broadcast tensor.

        :param B: Predicted contact broadcast :math:`(b \\times N \\times M \\times h)`
        :type B: torch.Tensor
        :return: Predicted contact map :math:`(b \\times N \\times M)`
        :rtype: torch.Tensor
        """

        # S is (b,N,M)
        s = self.conv(C)
        s = self.batchnorm(s)
        s = self.activation(s)
        return s


class FullyConnectedEmbed(Module):
    """
    Protein Projection Module. Takes embedding from language model and outputs low-dimensional interaction aware projection.

    :param nin: Size of language model output
    :type nin: int
    :param nout: Dimension of projection
    :type nout: int
    :param dropout: Proportion of weights to drop out [default: 0.5]
    :type dropout: float
    :param activation: Activation for linear projection model
    :type activation: torch.Module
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
        :param x: Input language model embedding :math:`(b \\times N \\times d_0)`
        :type x: torch.Tensor
        :return: Low dimensional projection of embedding
        :rtype: torch.Tensor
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
        Main D-SCRIPT model. Contains an embedding and contact model and offers access to those models. Computes pooling operations on contact map to generate interaction probability.

        :param embedding: Embedding model
        :type embedding: dscript.models.embedding.FullyConnectedEmbed
        :param contact: Contact model
        :type contact: dscript.models.contact.ContactCNN
        :param use_cuda: Whether the model should be run on GPU
        :type use_cuda: bool
        :param do_w: whether to use the weighting matrix [default: True]
        :type do_w: bool
        :param do_sigmoid: whether to use a final sigmoid activation [default: True]
        :type do_sigmoid: bool
        :param do_pool: whether to do a local max-pool prior to the global pool
        :type do_pool: bool
        :param pool_size: width of max-pool [default 9]
        :type pool_size: bool
        :param theta_init: initialization value of :math:`\\theta` for weight matrix [default: 1]
        :type theta_init: float
        :param lambda_init: initialization value of :math:`\\lambda` for weight matrix [default: 0]
        :type lambda_init: float
        :param gamma_init: initialization value of :math:`\\gamma` for global pooling [default: 0]
        :type gamma_init: float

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
        Clamp model values

        :meta private:
        """
        self.contact.clip()
        self.gamma.data.clamp_(min=0)

    def cpred(self, z0: Tensor, z1: Tensor) -> Tensor:
        """
        Project down input language model embeddings into low dimension using projection module

        :param z0: Language model embedding :math:`(b \\times N \\times d_0)`
        :type z0: torch.Tensor
        :param z1: Language model embedding :math:`(b \\times N \\times d_0)`
        :type z1: torch.Tensor
        :return: Predicted contact map :math:`(b \\times N \\times M)`
        :rtype: torch.Tensor
        """
        e0 = self.embedding(z0)
        e1 = self.embedding(z1)

        B = self.contact.cmap(e0, e1)
        C = self.contact.predict(B)
        return C

    def map_predict(self, z0: Tensor, z1: Tensor) -> tuple[Tensor, Tensor]:
        """
        Project down input language model embeddings into low dimension using projection module

        :param z0: Language model embedding :math:`(b \\times N \\times d_0)`
        :type z0: torch.Tensor
        :param z1: Language model embedding :math:`(b \\times N \\times d_0)`
        :type z1: torch.Tensor
        :return: Predicted contact map, predicted probability of interaction :math:`(b \\times N \\times d_0), (1)`
        :rtype: torch.Tensor, torch.Tensor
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
        _, phat = self.map_predict(z0, z1)
        return phat


class DSCRIPTModel(Module):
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
        return self.interaction(z0, z1)
