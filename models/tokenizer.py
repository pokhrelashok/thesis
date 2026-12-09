from typing import Any

import torch.nn as nn
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from utils import pack_and_pad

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
  batch_size:int = 32
  boundry_prob = 0.5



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
    return self.layers(x, mask=mask, is_causal = True)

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

class RoutingModule(nn.Module):
  def __init__(self, config: ModelConfig) -> None:
    super().__init__()
    self.config = config
    self.Q = nn.Linear(config.embed_dim, config.embed_dim)
    self.K = nn.Linear(config.embed_dim, config.embed_dim)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # B, T, E
    q = self.Q(x)
    k = self.K(x)

    k = k[:, :-1, :]
    q = q[:, 1:, :]

    similarity = F.cosine_similarity(k, q, dim=-1)
    difference = (1 - similarity)/2
    difference = torch.cat((torch.ones((difference.shape[0], 1), device=x.device), difference), dim=-1)
    return difference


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
    self.config = config
    self.encoder = ByteEncoder(
      config=config
    )
    self.router = RoutingModule(config=config)
    self.main_layer = MainLayer(
      config=config
    )
    self.proj = nn.Linear(config.embed_dim, config.hidden_dim)
    self.decoder = ByteDecoder(
      config=config
    )

  def forward(self, x, debug=False) -> tuple[torch.Tensor, torch.Tensor]:
    enc_out = self.encoder(x)
    B, T, C = enc_out.shape
    p = self.router(enc_out)
    b = p > self.config.boundry_prob

    if debug:
      print(p[0])

    # downsample to B, M, C for the batch
    downsampled_x, _ = pack_and_pad(enc_out, b)

    # return new_x, x, new_boundry
    main_out = self.main_layer(downsampled_x)

    # TODO: Smooth using EMA
    smoothed = main_out

    # upsample back to B, T, C
    chunk_idx = torch.cumsum(b.long(), dim=1) - 1
    idx = chunk_idx.unsqueeze(-1).expand(-1, -1, C)
    upsampled_x = torch.gather(smoothed, dim=1, index=idx)
    
    return self.decoder(upsampled_x + self.proj(enc_out)), b