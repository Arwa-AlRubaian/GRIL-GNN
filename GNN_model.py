import torch.nn as nn
from torch_geometric.nn import GCNConv, global_mean_pool, GATConv, BatchNorm, LayerNorm, GraphNorm, SAGEConv, GINConv, EdgeConv
import torch.nn.functional as F
import torch
from torch_geometric.utils import add_self_loops
from copy import deepcopy



class GNNWithVICReg(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_dim,
        num_classes,
        num_layers=3,
        conv_type="gin",   # 'sage' | 'gcn' | 'gat' | 'gin'
        proj_hidden_dim=512,
        proj_output_dim=128,
        dropout=0.1,
        use_bn=True,
        use_vicreg: bool = True,
    ):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.use_bn = use_bn
        self.use_skip_conn = False
        self.dropout = dropout
        self.conv_type = conv_type.lower()
        self.use_vicreg = bool(use_vicreg)

        # Input layer
        self.convs.append(self._make_conv(self.conv_type, in_channels, hidden_dim))
        if use_bn:
            self.bns.append(LayerNorm(hidden_dim))

        # Hidden layers
        for _ in range(num_layers - 1):
            self.convs.append(self._make_conv(self.conv_type, hidden_dim, hidden_dim))
            if use_bn:
                self.bns.append(LayerNorm(hidden_dim))


        # Classification head
        self.classifier = nn.Linear(hidden_dim, num_classes)


        if self.use_vicreg:
            self.proj_short_nodes = nn.Sequential(
                nn.Linear(hidden_dim, proj_hidden_dim),
                nn.LayerNorm(proj_hidden_dim),
                nn.ReLU(),
                nn.Linear(proj_hidden_dim, proj_output_dim),
                nn.LayerNorm(proj_output_dim),
            )
            self.proj_long_nodes = nn.Sequential(
                nn.Linear(hidden_dim, proj_hidden_dim),
                nn.LayerNorm(proj_hidden_dim),
                nn.ReLU(),
                nn.Linear(proj_hidden_dim, proj_output_dim),
                nn.LayerNorm(proj_output_dim),
            )

            # BYOL predictor on the student branch
            self.predictor_short = nn.Sequential(
                nn.Linear(proj_output_dim, proj_output_dim),
                nn.ReLU(inplace=True),
                nn.Linear(proj_output_dim, proj_output_dim),
            )

            self.predictor_long = nn.Sequential(
                nn.Linear(proj_output_dim, proj_output_dim),
                nn.ReLU(inplace=True),
                nn.Linear(proj_output_dim, proj_output_dim),
            )

            self.proj_short_nodes_teacher = deepcopy(self.proj_short_nodes)
            self.proj_long_nodes_teacher = deepcopy(self.proj_long_nodes)
            for p in list(self.proj_short_nodes_teacher.parameters()) + list(self.proj_long_nodes_teacher.parameters()):
                p.requires_grad = False
            self.proj_short_nodes_teacher.eval()

            ## Global projectors for graph-level VICReg
            self.proj_global_short = nn.Sequential(
                nn.Linear(hidden_dim, proj_hidden_dim),
                nn.LayerNorm(proj_hidden_dim),
                nn.ReLU(),
                nn.Linear(proj_hidden_dim, proj_output_dim),
                nn.LayerNorm(proj_output_dim),
            )
            self.proj_global_long = nn.Sequential(
                nn.Linear(hidden_dim, proj_hidden_dim),
                nn.LayerNorm(proj_hidden_dim),
                nn.ReLU(),
                nn.Linear(proj_hidden_dim, proj_output_dim),
                nn.LayerNorm(proj_output_dim),
            )

        else:
            self.proj_short_nodes = None
            self.proj_long_nodes = None
            self.predictor_short = None
            self.predictor_long = None
            self.proj_short_nodes_teacher = None
            self.proj_long_nodes_teacher = None
            self.proj_global_short = None
            self.proj_global_long = None

    def _make_conv(self, conv_type, in_channels, out_channels):
        if conv_type == "gcn":
            return GCNConv(in_channels, out_channels)
        elif conv_type == "sage":
            return SAGEConv(in_channels, out_channels)
        elif conv_type == "gat":
            return GATConv(in_channels, out_channels)
        elif conv_type == "edge":
            mlp = nn.Sequential(
                nn.Linear(2*in_channels, out_channels),
                nn.ReLU(),
                nn.Linear(out_channels, out_channels),
            )
            return EdgeConv(mlp)
        elif conv_type == "gin":
            mlp = nn.Sequential(
                nn.Linear(in_channels, out_channels),
                nn.ReLU(),
                nn.Linear(out_channels, out_channels),
            )
            return GINConv(mlp)
        else:
            raise ValueError(f"Unknown conv type: {conv_type}")

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        # Manually add self-loops for GIN
        if self.conv_type == "gin" and not data.has_self_loops():
            edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))

        layer_nodes = []  # node embeddings after each layer
        for i, conv in enumerate(self.convs):
            if self.use_skip_conn and i>0 :
                x = x + conv(x, edge_index)
            else:
                x = conv(x, edge_index)
            if self.use_bn:
                x = self.bns[i](x)
            x = F.relu(x)
            layer_nodes.append(x)

        # Graph-level representation
        graph_repr = global_mean_pool(x, batch)

        logits = self.classifier(graph_repr)

        return logits, layer_nodes

    @torch.no_grad()
    def update_teacher(self, m: float = 0.996):
        if not self.use_vicreg:
            return
        """EMA update: θ_t ← m·θ_t + (1−m)·θ_s"""
        for p_t, p_s in zip(self.proj_short_nodes_teacher.parameters(), self.proj_short_nodes.parameters()):
            p_t.data.mul_(m).add_(p_s.data, alpha=1.0 - m)
        for p_t, p_s in zip(self.proj_long_nodes_teacher.parameters(), self.proj_long_nodes.parameters()):
            p_t.data.mul_(m).add_(p_s.data, alpha=1.0 - m)