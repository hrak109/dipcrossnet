from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

DIPCROSSNET_D_MODEL = 128
DIPCROSSNET_NUM_HEADS = 8
DIPCROSSNET_DROPOUT = 0.35
DIPCROSSNET_DEPTH = 3


def build_dipcrossnet(
    stock_dim: int, macro_dim: int, d_model: int = DIPCROSSNET_D_MODEL,
    num_heads: int = DIPCROSSNET_NUM_HEADS, dropout: float = DIPCROSSNET_DROPOUT,
    depth: int = DIPCROSSNET_DEPTH, use_macro: bool = True, use_film: bool = False,
) -> nn.Module:
    return DipCrossNet(
        stock_dim=stock_dim, macro_dim=macro_dim, d_model=d_model, num_heads=num_heads,
        dropout=dropout, num_gru_layers=depth, num_lstm_layers=depth, num_cross_layers=depth,
        deep_heads=(depth > 1), use_macro=use_macro, use_film=use_film,
    )


def build_dipcrossnet_lite(stock_dim: int, macro_dim: int) -> nn.Module:
    return DipCrossNetLite(stock_dim=stock_dim, macro_dim=macro_dim, d_model=48, num_heads=4, dropout=0.30)


def build_prediction_head(
    input_dim: int, hidden_dim: int, dropout: float, deep_heads: bool, out_dim: int = 1
) -> nn.Sequential:
    if deep_heads:
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, out_dim),
        )
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, out_dim))


def pool_temporal_sequence(sequence_tensor: torch.Tensor) -> torch.Tensor:
    return torch.cat([sequence_tensor[:, -1, :], sequence_tensor.mean(dim=1)], dim=-1)


class Conv1DBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.norm = nn.LayerNorm(out_channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        hidden = self.norm(self.conv(input_tensor).transpose(1, 2)).transpose(1, 2)
        return self.dropout(self.act(hidden))


class StockEncoder(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 128, num_heads: int = 8, dropout: float = 0.3, num_gru_layers: int = 1):
        super().__init__()
        self.conv1 = Conv1DBlock(in_dim, d_model // 2, kernel_size=3, dropout=dropout)
        self.conv2 = Conv1DBlock(d_model // 2, d_model, kernel_size=5, dropout=dropout)
        self.gru = nn.GRU(d_model, d_model // 2, num_layers=num_gru_layers, batch_first=True, bidirectional=True, dropout=dropout if num_gru_layers > 1 else 0.0)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, stock_sequence: torch.Tensor) -> torch.Tensor:
        hidden = self.conv2(self.conv1(stock_sequence.permute(0, 2, 1))).permute(0, 2, 1)
        gru_output, _ = self.gru(hidden)
        hidden = self.norm1(hidden + self.dropout(gru_output))
        attn_output, _ = self.self_attn(hidden, hidden, hidden)
        return self.norm2(hidden + self.dropout(attn_output))


class MacroEncoder(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 128, dropout: float = 0.3, num_lstm_layers: int = 1):
        super().__init__()
        self.conv = Conv1DBlock(in_dim, d_model, kernel_size=3, dropout=dropout)
        self.lstm = nn.LSTM(d_model, d_model // 2, num_layers=num_lstm_layers, batch_first=True, bidirectional=True, dropout=dropout if num_lstm_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, macro_sequence: torch.Tensor) -> torch.Tensor:
        hidden = self.conv(macro_sequence.permute(0, 2, 1)).permute(0, 2, 1)
        lstm_output, _ = self.lstm(hidden)
        return self.norm(hidden + self.dropout(lstm_output))


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int = 128, num_heads: int = 8, dropout: float = 0.3):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model), nn.Dropout(dropout),
        )

    def forward(self, query: torch.Tensor, key_value: torch.Tensor, return_attn: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, attn_weights = self.cross_attn(self.norm1(query), key_value, key_value, need_weights=return_attn)
        hidden = query + self.dropout1(attn_out)
        return hidden + self.ffn(self.norm2(hidden)), attn_weights


class DipCrossNet(nn.Module):
    def __init__(
        self, stock_dim: int = 23, macro_dim: int = 14, d_model: int = 128, num_heads: int = 8,
        dropout: float = 0.35, num_gru_layers: int = 3, num_lstm_layers: int = 3,
        num_cross_layers: int = 3, deep_heads: bool = True, use_macro: bool = True, use_film: bool = False,
    ):
        super().__init__()
        self.use_macro = use_macro
        self.stock_encoder = StockEncoder(stock_dim, d_model, num_heads, dropout, num_gru_layers)
        self.macro_encoder = MacroEncoder(macro_dim, d_model, dropout, num_lstm_layers) if use_macro else None
        self.cross_layers = (
            nn.ModuleList([CrossAttentionBlock(d_model, num_heads, dropout) for _ in range(num_cross_layers)])
            if use_macro else nn.ModuleList()
        )
        self.cross_attn = self.cross_layers[0].cross_attn if len(self.cross_layers) > 0 else None

        pooled_dim = d_model * 2
        self.film_gate = (
            nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, pooled_dim * 2))
            if (use_film and use_macro) else None
        )
        self.classifier_head = build_prediction_head(pooled_dim, d_model, dropout, deep_heads)

    def forward(self, x_stock: torch.Tensor, x_macro: torch.Tensor, return_attn: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        fused = self.stock_encoder(x_stock)
        last_attn, macro_hidden = None, None

        if self.use_macro and self.macro_encoder is not None:
            macro_hidden = self.macro_encoder(x_macro)
            for idx, layer in enumerate(self.cross_layers):
                fused, attn = layer(fused, macro_hidden, return_attn=return_attn)
                if idx == 0 or return_attn:
                    last_attn = attn

        pooled = pool_temporal_sequence(fused)
        if self.film_gate is not None and macro_hidden is not None:
            gamma, beta = torch.chunk(self.film_gate(macro_hidden[:, -1, :]), 2, dim=-1)
            pooled = (1.0 + 0.5 * torch.tanh(gamma)) * pooled + 0.5 * beta

        return self.classifier_head(pooled), last_attn


class DipCrossNetLite(nn.Module):
    def __init__(self, stock_dim: int = 23, macro_dim: int = 14, d_model: int = 48, num_heads: int = 4, dropout: float = 0.30):
        super().__init__()
        self.stock_conv = nn.Conv1d(stock_dim, d_model, kernel_size=3, padding=0)
        self.stock_ln = nn.LayerNorm(d_model)
        self.stock_gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.macro_encoder = nn.Linear(macro_dim, d_model)
        self.macro_ln = nn.LayerNorm(d_model)
        self.macro_gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.attn_ln_q = nn.LayerNorm(d_model)
        self.attn_ln_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.ffn_ln = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.temp_attn = nn.Linear(d_model, 1)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.classifier_head = build_prediction_head(d_model * 2, d_model, dropout, deep_heads=False)

    def forward(self, x_stock: torch.Tensor, x_macro: torch.Tensor, return_attn: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        padded = F.pad(x_stock.transpose(1, 2), (2, 0))
        stock_h, _ = self.stock_gru(self.act(self.stock_ln(self.stock_conv(padded).transpose(1, 2))))
        macro_h, _ = self.macro_gru(self.act(self.macro_ln(self.macro_encoder(x_macro))))
        attn_out, attn_weights = self.cross_attn(
            self.attn_ln_q(stock_h), self.attn_ln_kv(macro_h), self.attn_ln_kv(macro_h), need_weights=return_attn
        )
        seq = stock_h + self.drop(attn_out)
        seq = seq + self.drop(self.ffn(self.ffn_ln(seq)))
        weights = torch.softmax(self.temp_attn(seq), dim=1)
        fused = torch.cat([stock_h[:, -1, :], torch.sum(seq * weights, dim=1)], dim=-1)
        return self.classifier_head(fused), attn_weights
