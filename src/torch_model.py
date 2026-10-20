import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import SAGEConv, HeteroConv


class RGCNLayer(nn.Module):
    def __init__(self, in_channels, out_channels, metadata):
        super(RGCNLayer, self).__init__()

        conv_dict = {}
        for edge_type in metadata[1]:
            conv_dict[edge_type] = SAGEConv(
                in_channels=(in_channels, in_channels),
                out_channels=out_channels,
                bias=True,
                aggr="mean",
                root_weight=False)
        
        self.conv = HeteroConv(conv_dict, aggr="sum")

    def forward(self, x_dict, edge_index_dict):
        return self.conv(x_dict, edge_index_dict)
        

class HeteroRGCN(nn.Module):
    """
        Trainable embedding for each non target node type
    """
    def __init__(self, num_node_per_type, metadata, in_channels, hidden_channels=16, out_channels=1, num_layers=3, embedding_dim=360, dropout=0.0):
        """
            num_node_per_type: dict of node type to number of nodes, excluding target node type
            metadata: metadata of the heterogenous graph, i.e. (node_types, edge_types)
            in_channels: dimension of input features for target node type
            hidden_channels: dimension of hidden layer
            out_channels: dimension of output layer (1 for binary classification)
            num_layers: number of GNN layers
            embedding_dim: dimension of trainable embedding for non target node types
            dropout: dropout rate applied to hidden representations between GNN layers
        """

        super(HeteroRGCN, self).__init__()
        self.dropout = dropout

        self.node_embeddings = nn.ModuleDict()
        for node_type, count in num_node_per_type.items():
            if node_type == "Target":
                continue
            self.node_embeddings[node_type] = nn.Embedding(count, embedding_dim)
            nn.init.xavier_uniform_(self.node_embeddings[node_type].weight)

        self.non_target_node_types = list(self.node_embeddings.keys())

        self.target_projection = (
            nn.Linear(in_channels, embedding_dim, bias=False)
            if in_channels != embedding_dim
            else nn.Identity()
        )

        self.layers = nn.ModuleList()
        self.layers.append(RGCNLayer(embedding_dim, hidden_channels, metadata))
        for _ in range(num_layers - 1):
            self.layers.append(RGCNLayer(hidden_channels, hidden_channels, metadata))

        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, data):
        x_dict = {}
        for node_type in data.node_types:
            if node_type == "Target":
                x_dict[node_type] = self.target_projection(data[node_type].x)
            else:
                x_dict[node_type] = self.node_embeddings[node_type](data[node_type].n_id) # n_id to fetch correct global node id for embedding lookup ( for NeighborLoader)

        for i, layer in enumerate(self.layers):
            if i != 0:
                x_dict = {
                    k: F.dropout(F.leaky_relu(v), p=self.dropout, training=self.training)
                    for k, v in x_dict.items()
                }
            x_dict = layer(x_dict, data.edge_index_dict)

        return self.classifier(x_dict["Target"]).squeeze(-1)


