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
  seq_len: int = 256
  batch_size:int = 32
  boundry_prob = 0.5
  target_token_length: int = 6

class RMSNorm(nn.Module):
  def __init__(self, dim: int, eps:float = 1e-5) -> None:
    super().__init__()
    self.weight = nn.Parameter(torch.ones(dim))
    self.eps = eps

  def forward(self, x):
    out =  x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
    return out * self.weight


class ByteEncoder(nn.Module):
  def __init__(self, config:ModelConfig, has_embedding = True) -> None:
    super().__init__()
    self.embedding = nn.Embedding(config.vocab_size, config.embed_dim, device=config.device, dtype=config.dtype) if has_embedding else None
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
    x = self.embedding(x) if self.embedding is not None else x
    seq_len = x.shape[1]
    mask = self.get_buffer('causal_mask')[:seq_len, :seq_len]
    return self.layers(x, mask=mask, is_causal = True)

class ByteDecoder(nn.Module):
  def __init__(self, config:ModelConfig, has_lm_head = True) -> None:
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

    self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, device=config.device, dtype=config.dtype) if has_lm_head else None


  def forward(self, x):
    seq_len = x.shape[1]
    mask = self.get_buffer('causal_mask')[:seq_len, :seq_len]
    x = self.layers(x, mask=mask, is_causal = True)
    return self.lm_head(x) if self.lm_head is not None else x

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
      nn.Transformer.generate_square_subsequent_mask(config.seq_len),
    ) 

    self.layers = nn.TransformerEncoder(
      layer,
      num_layers=config.n_layers,
    )

  def forward(self, x, valid):
    seq_len = x.size(1)
    mask = self.get_buffer('causal_mask')[:seq_len, :seq_len]
    return self.layers(x, mask=mask, is_causal=True), 0.0, None

class HChunking(nn.Module):
  def __init__(self, config: ModelConfig, is_recursive=False):
    super().__init__()
    self.config = config
    self.is_recursive = is_recursive
    self.encoder = ByteEncoder(
      config=config,
      has_embedding = True if is_recursive else False
    )
    self.rms_e = RMSNorm(dim=config.embed_dim)
    self.router = RoutingModule(config=config)
    
    if not is_recursive:
      self.main_layer = MainLayer(
        config=config,
      ) 
    else:
      self.main_layer = HChunking(config=config, is_recursive=False)
    self.rms_m = RMSNorm(dim=config.hidden_dim)
    self.proj = nn.Linear(config.embed_dim, config.hidden_dim)
    self.decoder = ByteDecoder(
      config=config,
      has_lm_head = True if is_recursive else False
    )
    self.rms_d = RMSNorm(dim=config.embed_dim) if is_recursive else None

  def forward(self, x, valid_chunks = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    enc_out = self.rms_e(self.encoder(x))
    B, T, C = enc_out.shape
    
    if valid_chunks is None:
      valid_chunks = torch.ones((B, T), device=x.device, dtype=torch.bool)
    

    p = self.router(enc_out) * valid_chunks
    b = (p > self.config.boundry_prob) * valid_chunks

    # downsample to B, M, C for the batch
    downsampled_x, current_valid, new_probs= pack_and_pad(enc_out, p, self.config.boundry_prob)
    main_out, inner_ratio_loss, _ = self.main_layer(downsampled_x, current_valid)
    main_out = self.rms_m(main_out)
    
    # Smooth using EMA
    last = main_out[:, 0, :]
    smoothed = [last]

    for j in range(1, main_out.shape[1]):
        p_j = new_probs[:, j].unsqueeze(-1)
        last = p_j * main_out[:, j, :] + (1.0 - p_j) * last
        smoothed.append(last)

    smoothed = torch.stack(smoothed, dim=1)

    # upsample back to B, T, C
    conf = torch.where(p >= 0.5, p, 1-p)
    ste_weight = conf + torch.detach(1.0 - conf)
    chunk_idx = torch.cumsum(b.long(), dim=1) - 1
    idx = chunk_idx.unsqueeze(-1).expand(-1, -1, C)
    upsampled_x = torch.gather(smoothed, dim=1, index=idx) * ste_weight.unsqueeze(-1)


    # ratio loss
    F = torch.mean(b[valid_chunks].float())
    G = torch.mean(p[valid_chunks])
    N = self.config.target_token_length
    ratio_loss = (N / (N - 1.0)) * ((N - 1.0) * F * G + (1.0 - F) * (1.0 - G)) + inner_ratio_loss
    
    decoded = self.decoder(upsampled_x + self.proj(enc_out))
    if self.rms_d is not None:
      decoded = self.rms_d(decoded)

    return decoded, ratio_loss, b