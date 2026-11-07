import torch
import torch.nn as nn


# todo: implement these temporary mocks
class StockEncoder(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 128, num_heads: int = 8, dropout: float = 0.3, num_gru_layers: int = 1):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)

    def forward(self, stock_sequence: torch.Tensor) -> torch.Tensor:
        return self.proj(stock_sequence)


class MacroEncoder(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 128, dropout: float = 0.3, num_lstm_layers: int = 1):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)

    def forward(self, macro_sequence: torch.Tensor) -> torch.Tensor:
        return self.proj(macro_sequence)
