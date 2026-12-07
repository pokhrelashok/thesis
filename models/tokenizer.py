from typing import Any

import torch.nn as nn
import torch
from dataclasses import dataclass

@dataclass
class ModelConfig():
  vocab_size: int = 256
  embed_dim: int = 256
  hidden_dim: int = 256
  n_layers: int = 4
  n_heads: int = 8
  dropout: float = 0.1
  device: torch.device = torch.device("mps")
  dtype: torch.dtype = torch.float32
  seq_len: int = 64



class ByteEncoder(nn.Module):
  def __init__(self, config:ModelConfig) -> None:
    super().__init__()
    self.embedding = nn.Embedding(config.vocab_size, config.embed_dim, device=config.device, dtype=config.dtype)
    self.layers
  def forward(self, x):
    x = self.embedding(x)
    return 

class ByteDecoder(nn.Module):
  def __init__(self, config:ModelConfig) -> None:
    super().__init__()
    self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, device=config.device, dtype=config.dtype)


  def forward(self, x):
    return self.lm_head(x)


class MainLayer(nn.Module):
  def __init__(self, config: ModelConfig) -> None:
    super().__init__()
    self.embedding = nn.Embedding(config.vocab_size, config.embed_dim, device=config.device, dtype=config.dtype)
    layer = nn.TransformerEncoderLayer(
      d_model=config.hidden_dim,
      nhead= config.n_heads,
      batch_first=True, 
      dropout= config.dropout,
      dim_feedforward=4*config.hidden_dim,
      device=config.device,
      dtype= config.dtype,
    )

    self.register_buffer(
      "causal_mask",
      nn.Transformer.generate_square_subsequent_mask(config.seq_len),
    ) 

    self.layers = nn.TransformerEncoder(
      layer,
      num_layers=config.n_layers,
    )

    self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, device=config.device, dtype=config.dtype)

  def forward(self, x):
    x = self.embedding(x)
    seq_len = x.size(1)
    mask = self.get_buffer('causal_mask')[:seq_len, :seq_len]
    x = self.layers(x, mask=mask, is_causal=True)
    return self.lm_head(x)

class HChunking(nn.Module):
  def __init__(self, config: ModelConfig):
    super().__init__()
    # self.encoder = ByteEncoder(
    #   config=config
    # )
    self.main_layer = MainLayer(
      config=config
    )
    # self.decoder = MainLayer(
    #   config=config
    # )

  def forward(self, x):
    return self.main_layer(x)