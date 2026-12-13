import math

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


def sinusoidal_positional_encoding(
    max_len: int,
    d_model: int,
) -> torch.Tensor:
    if max_len < 1 or d_model < 1:
        raise ValueError("max_len and d_model must be positive")

    positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    dimensions = torch.arange(0, d_model, 2, dtype=torch.float32)
    angles = positions * torch.exp(-math.log(10000) * dimensions / d_model)

    encoding = torch.empty(max_len, d_model, dtype=angles.dtype)
    encoding[:, 0::2] = angles.sin()
    encoding[:, 1::2] = angles[:, : d_model // 2].cos()
    return encoding


class LearnablePositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, d_model: int) -> None:
        super().__init__()
        if max_len < 1 or d_model < 1:
            raise ValueError("max_len and d_model must be positive")

        self.max_len = max_len
        self.embedding = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.max_len:
            raise ValueError("Sequence length exceeds max_len")

        return x + self.embedding.weight[:seq_len]


def collate_fn(
    sequences: list[list[int]],
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not sequences:
        raise ValueError("Cannot collate an empty batch")

    tokens = [torch.as_tensor(seq, dtype=torch.long) for seq in sequences]
    input_ids = pad_sequence(tokens, batch_first=True, padding_value=pad_id)
    lengths = torch.tensor([len(seq) for seq in sequences])
    positions = torch.arange(input_ids.size(1))
    attention_mask = positions < lengths.unsqueeze(1)
    return input_ids, attention_mask


class TokenEmbeddingPipeline(nn.Module):
    _VALID_PE_TYPES = ("sinusoidal", "learnable")

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_len: int,
        pos_encoding: str = "sinusoidal",
        dropout: float = 0.1,
        layer_norm: bool = True,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        if pos_encoding not in self._VALID_PE_TYPES:
            raise ValueError(f"Unknown positional encoding: {pos_encoding}")

        self.max_len = max_len
        self.scale = math.sqrt(d_model)
        self.token_embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=pad_idx
        )
        self.pos_encoding = pos_encoding
        if pos_encoding == "sinusoidal":
            self.register_buffer(
                "position_encoding",
                sinusoidal_positional_encoding(max_len, d_model),
                persistent=False,
            )
        else:
            self.position_embedding = LearnablePositionalEmbedding(
                max_len, d_model
            )

        self.layer_norm = (
            nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        if seq_len > self.max_len:
            raise ValueError("Sequence length exceeds max_len")

        hidden = self.token_embedding(input_ids) * self.scale
        if self.pos_encoding == "sinusoidal":
            hidden = hidden + self.position_encoding[:seq_len]
        else:
            hidden = self.position_embedding(hidden)
        return self.dropout(self.layer_norm(hidden))
