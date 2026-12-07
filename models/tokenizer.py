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
      num_layers=2,
    )

  def forward(self, x):
    # TODO: Add positional embedding
    x = self.embedding(x)
    seq_len = x.shape[1]
    mask = self.get_buffer('causal_mask')[:seq_len, :seq_len]
    x = self.layers(x, mask=mask, is_causal = True)
    # return every 4rd item, dummy downsampling
    return x[:, ::4, :], x

class ByteDecoder(nn.Module):
  def __init__(self, config:ModelConfig) -> None:
    super().__init__()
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
      num_layers=2,
    )

    self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, device=config.device, dtype=config.dtype)


  def forward(self, x):
    seq_len = x.shape[1]
    mask = self.get_buffer('causal_mask')[:seq_len, :seq_len]
    x = self.layers(x, mask=mask, is_causal = True)
    return self.lm_head(x)


class MainLayer(nn.Module):
  def __init__(self, config: ModelConfig) -> None:
    super().__init__()
    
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
      nn.Transformer.generate_square_subsequent_mask(config.seq_len // 4),
    ) 

    self.layers = nn.TransformerEncoder(
      layer,
      num_layers=config.n_layers,
    )

  def forward(self, x):
    seq_len = x.size(1)
    mask = self.get_buffer('causal_mask')[:seq_len, :seq_len]
    return self.layers(x, mask=mask, is_causal=True)

class HChunking(nn.Module):
  def __init__(self, config: ModelConfig):
    super().__init__()
    self.encoder = ByteEncoder(
      config=config
    )
    self.main_layer = MainLayer(
      config=config
    )
    self.proj = nn.Linear(config.embed_dim, config.hidden_dim)
    self.decoder = ByteDecoder(
      config=config
    )

  def forward(self, x):
    down_sampled, full = self.encoder(x)
    processed = self.main_layer(down_sampled)
    up_sampled = torch.repeat_interleave(processed, 4, dim=1)[:,:full.shape[1],:]
    return self.decoder(up_sampled + self.proj(full))