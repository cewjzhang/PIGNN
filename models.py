from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


def _init_final_linear(layer: nn.Linear, bias_value: float) -> None:
    nn.init.zeros_(layer.weight)
    nn.init.constant_(layer.bias, bias_value)


def sign_aware_normalize(
    rho: torch.Tensor, tau: torch.Tensor, eps: float = 1e-12
) -> torch.Tensor:
    q_tilde = tau * torch.abs(rho)
    return q_tilde / (torch.mean(torch.abs(q_tilde)) + eps)


class ForceFindingPINN(nn.Module):

    def __init__(self, hidden_dim: int = 176):
        super().__init__()
        self.fc1 = nn.Linear(1, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)
        _init_final_linear(self.out, bias_value=1.0)

    def forward(self, s_in: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(s_in))
        h = F.relu(self.fc2(h))
        rho = self.out(h).squeeze(-1)
        return sign_aware_normalize(rho, tau)


class ForceFindingPIGNN(nn.Module):

    def __init__(
        self,
        in_dim: int = 3,
        hidden1: int = 96,
        hidden2: int = 128,
        gate_hidden: int = 8,
        dec_hidden: int = 10,
    ):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden1, aggr="mean", normalize=False, root_weight=True, project=False, bias=True)
        self.conv2 = SAGEConv(hidden1, hidden2, aggr="mean", normalize=False, root_weight=True, project=False, bias=True)

        self.gate = nn.Sequential(
            nn.Linear(hidden2, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, 1),
        )

        self.decoder_fc1 = nn.Linear(4 * hidden2, dec_hidden)
        self.decoder_fc2 = nn.Linear(dec_hidden, dec_hidden)
        self.decoder_out = nn.Linear(dec_hidden, 1)
        _init_final_linear(self.decoder_out, bias_value=1.0)

    def forward(
        self,
        z: torch.Tensor,
        edge_index: torch.Tensor,
        member_endpoints: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        h = F.relu(self.conv1(z, edge_index))
        h = F.relu(self.conv2(h, edge_index))


        omega = torch.sigmoid(self.gate(h))
        h_hat = omega * h


        h_i = h_hat[member_endpoints[:, 0]]
        h_j = h_hat[member_endpoints[:, 1]]
        g = torch.cat([h_i, h_j, torch.abs(h_i - h_j), h_i * h_j], dim=-1)


        d = F.relu(self.decoder_fc1(g))
        d = F.relu(self.decoder_fc2(d))
        rho = self.decoder_out(d).squeeze(-1)
        return sign_aware_normalize(rho, tau)


class ForceFindingMeanPoolingPIGNN(nn.Module):

    def __init__(
        self,
        in_dim: int = 3,
        hidden1: int = 96,
        hidden2: int = 128,
        dec_hidden: int = 10,
    ):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden1, aggr="mean", normalize=False, root_weight=True, project=False, bias=True)
        self.conv2 = SAGEConv(hidden1, hidden2, aggr="mean", normalize=False, root_weight=True, project=False, bias=True)

        self.decoder_fc1 = nn.Linear(hidden2, dec_hidden)
        self.decoder_fc2 = nn.Linear(dec_hidden, dec_hidden)
        self.decoder_out = nn.Linear(dec_hidden, 1)
        _init_final_linear(self.decoder_out, bias_value=1.0)

    def forward(
        self,
        z: torch.Tensor,
        edge_index: torch.Tensor,
        member_endpoints: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        h = F.relu(self.conv1(z, edge_index))
        h = F.relu(self.conv2(h, edge_index))

        h_i = h[member_endpoints[:, 0]]
        h_j = h[member_endpoints[:, 1]]
        g = 0.5 * (h_i + h_j)

        d = F.relu(self.decoder_fc1(g))
        d = F.relu(self.decoder_fc2(d))
        rho = self.decoder_out(d).squeeze(-1)
        return sign_aware_normalize(rho, tau)


class FormFindingPINN(nn.Module):

    def __init__(
        self,
        in_dim: int = 3,
        hidden_dim: int = 404,
        s_u: float = 250.0,
        activation: str = "tanh",
    ):
        super().__init__()
        self.s_u = s_u
        self.activation = activation.lower()
        if self.activation not in ("relu", "tanh"):
            raise ValueError(f"Unsupported activation: {activation}")
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, in_dim)
        _init_final_linear(self.out, bias_value=0.0)

    def forward(
        self, z: torch.Tensor, X_init: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        act = torch.tanh if self.activation == "tanh" else F.relu
        h = act(self.fc1(z))
        h = act(self.fc2(h))
        U_tilde = self.out(h)
        U = self.s_u * mask * torch.tanh(U_tilde)
        return X_init + U


class FormFindingPIGNN(nn.Module):

    def __init__(
        self,
        in_dim: int = 3,
        hidden1: int = 112,
        hidden2: int = 224,
        hidden3: int = 224,
        dec_hidden: int = 64,
        s_u: float = 250.0,
        encoder_activation: str = "relu",
        decoder_activation: str = "tanh",
    ):
        super().__init__()
        self.s_u = s_u
        self.encoder_activation = encoder_activation.lower()
        self.decoder_activation = decoder_activation.lower()
        if self.encoder_activation not in ("relu", "tanh"):
            raise ValueError(f"Unsupported encoder_activation: {encoder_activation}")
        if self.decoder_activation not in ("relu", "tanh"):
            raise ValueError(f"Unsupported decoder_activation: {decoder_activation}")
        self.conv1 = SAGEConv(in_dim, hidden1, aggr="mean", normalize=False, root_weight=True, project=False, bias=True)
        self.conv2 = SAGEConv(hidden1, hidden2, aggr="mean", normalize=False, root_weight=True, project=False, bias=True)
        self.conv3 = SAGEConv(hidden2, hidden3, aggr="mean", normalize=False, root_weight=True, project=False, bias=True)

        self.decoder_fc1 = nn.Linear(hidden3, dec_hidden)
        self.decoder_out = nn.Linear(dec_hidden, in_dim)
        _init_final_linear(self.decoder_out, bias_value=0.0)

    def forward(
        self,
        z: torch.Tensor,
        edge_index: torch.Tensor,
        X_init: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        enc_act = torch.tanh if self.encoder_activation == "tanh" else F.relu
        dec_act = torch.tanh if self.decoder_activation == "tanh" else F.relu
        h = enc_act(self.conv1(z, edge_index))
        h = enc_act(self.conv2(h, edge_index))
        h = enc_act(self.conv3(h, edge_index))

        d = dec_act(self.decoder_fc1(h))
        U_tilde = self.decoder_out(d)
        U = self.s_u * mask * torch.tanh(U_tilde)
        return X_init + U


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def verify_parameter_counts() -> Dict[str, int]:
    expected = {
        "ForceFindingPINN": 31681,
        "ForceFindingPIGNN": 31668,
        "ForceFindingMeanPoolingPIGNN": 26787,
        "FormFindingPINN": 166451,
        "FormFindingPIGNN": 166355,
    }
    actual = {
        "ForceFindingPINN": count_parameters(ForceFindingPINN()),
        "ForceFindingPIGNN": count_parameters(ForceFindingPIGNN()),
        "ForceFindingMeanPoolingPIGNN": count_parameters(ForceFindingMeanPoolingPIGNN()),
        "FormFindingPINN": count_parameters(FormFindingPINN()),
        "FormFindingPIGNN": count_parameters(FormFindingPIGNN()),
    }
    for k, exp in expected.items():
        assert actual[k] == exp, f"{k}: expected {exp}, got {actual[k]}"
    return actual
