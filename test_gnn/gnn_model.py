from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv


class DelayGNN(nn.Module):
    """
    Class for a Graph Neural Network (GNN) model to predict network delays.
    Parameters
    ----------
    in_channels : int
        Number of input features per node.
    hidden_channels : int, optional
        Number of hidden units in each GNN layer. Default is 64.
    num_layers : int, optional
        Number of GNN layers. Default is 2.
    num_classes : int, optional
        Number of output classes. Default is 2.
    dropout : float, optional
        Dropout rate between layers. Default is 0.2.
    Returns
    -------
    torch.nn.Module
        The GNN model.
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_layers: int = 2,
        num_classes: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.dropout = dropout
        self.actual_hidden = hidden_channels

        self.convs = nn.ModuleList()
        for layer in range(num_layers):
            in_c = in_channels if layer == 0 else self.actual_hidden
            out_c = self.actual_hidden
            self.convs.append(SAGEConv(in_c, out_c))
        self.classifier = nn.Linear(self.actual_hidden, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        logits = self.classifier(x)
        return logits
