import torch.nn as nn
import torch
import torch.nn.functional as F
from dataclasses import dataclass, replace
from typing import Optional
from transformers.models.mamba2.configuration_mamba2 import Mamba2Config
from transformers.models.mamba2.modeling_mamba2 import Mamba2Block
from utils import pack_and_pad

@dataclass
class ModelConfig():
  vocab_size: int = 256
  embed_dim: int = 128
  hidden_dim: int = 128
  n_layers: int = 4
  n_heads: int = 8
  dropout: float = 0.1
  device: torch.device = torch.device("mps")
  dtype: torch.dtype = torch.float32
  seq_len: int = 256
  batch_size:int = 32
  boundry_prob = 0.5
  stage_dims: tuple[int, ...] = (256, )
  stage_target_lens: tuple[int, ...] = (4,)

class RMSNorm(nn.Module):
  def __init__(self, dim: int, eps:float = 1e-5) -> None:
    super().__init__()
    self.weight = nn.Parameter(torch.ones(dim))
    self.eps = eps

  def forward(self, x):
    out =  x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
    return out * self.weight


def rotary(x, base=10000.0):
  # x: B, H, T, D -> rotate pairs of dims by position dependent angle
  T, D = x.shape[-2], x.shape[-1]
  inv = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device).float() / D))
  freqs = torch.outer(torch.arange(T, device=x.device).float(), inv)
  cos, sin = freqs.cos().to(x.dtype), freqs.sin().to(x.dtype)
  x1, x2 = x[..., 0::2], x[..., 1::2]
  return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)

class RoPELayer(nn.Module):
  def __init__(self, config: ModelConfig) -> None:
    super().__init__()
    self.n_heads = config.n_heads
    self.dropout = config.dropout
    self.norm1 = RMSNorm(config.hidden_dim)
    self.qkv = nn.Linear(config.hidden_dim, 3 * config.hidden_dim)
    self.out = nn.Linear(config.hidden_dim, config.hidden_dim)
    self.norm2 = RMSNorm(config.hidden_dim)
    self.ff = nn.Sequential(nn.Linear(config.hidden_dim, 4 * config.hidden_dim), nn.GELU(), nn.Linear(4 * config.hidden_dim, config.hidden_dim))
    self.drop = nn.Dropout(config.dropout)

  def forward(self, x):
    B, T, C = x.shape
    q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
    q, k = rotary(q), rotary(k)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
    x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, T, C)))
    return x + self.drop(self.ff(self.norm2(x)))

class RoPEEncoder(nn.Module):
  def __init__(self, config: ModelConfig, num_layers: int) -> None:
    super().__init__()
    self.layers = nn.ModuleList([RoPELayer(config) for _ in range(num_layers)])

  def forward(self, x):
    for layer in self.layers:
      x = layer(x)
    return x

class Mamba2Encoder(nn.Module):
  def __init__(self, dim: int, num_layers: int, head_dim: int = 64, state_size: int = 64, expand: int = 2) -> None:
    super().__init__()
    assert (expand * dim) % head_dim == 0, f"expand*dim ({expand * dim}) must be divisible by head_dim ({head_dim})"
    cfg = Mamba2Config(
      hidden_size=dim,
      num_heads=(expand * dim) // head_dim,
      head_dim=head_dim,
      state_size=state_size,
      expand=expand,
      conv_kernel=4,
      n_groups=1,
    )
    self.layers = nn.ModuleList([Mamba2Block(cfg, layer_idx=i) for i in range(num_layers)])

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    for layer in self.layers:
      x = layer(x)
    return x


class ByteEncoder(nn.Module):
  def __init__(self, config: ModelConfig, has_embedding: bool = True) -> None:
    super().__init__()
    self.embedding = nn.Embedding(config.vocab_size, config.embed_dim, device=config.device, dtype=config.dtype) if has_embedding else None
    self.layers = Mamba2Encoder(config.embed_dim, num_layers=2)

  def forward(self, x):
    x = self.embedding(x) if self.embedding is not None else x
    return self.layers(x)


class ByteDecoder(nn.Module):
  def __init__(self, config: ModelConfig, has_lm_head: bool = True) -> None:
    super().__init__()
    self.layers = Mamba2Encoder(config.hidden_dim, num_layers=2)

    self.norm = RMSNorm(config.hidden_dim) if has_lm_head else None
    self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, device=config.device, dtype=config.dtype) if has_lm_head else None

  def forward(self, x):
    x = self.layers(x)
    return self.lm_head(self.norm(x)) if self.lm_head is not None and self.norm is not None else x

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


class SwiGLU(nn.Module):
  def __init__(self, dim: int) -> None:
    super().__init__()
    hidden = ((int(8 * dim / 3) + 63) // 64) * 64
    self.w_gate = nn.Linear(dim, hidden, bias=False)
    self.w_up = nn.Linear(dim, hidden, bias=False)
    self.w_down = nn.Linear(hidden, dim, bias=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class MainBlock(nn.Module):
  def __init__(self, config: ModelConfig) -> None:
    super().__init__()
    self.n_heads = config.n_heads
    self.dropout = config.dropout
    self.norm1 = RMSNorm(config.hidden_dim)
    self.qkv = nn.Linear(config.hidden_dim, 3 * config.hidden_dim, bias=False)
    self.out = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
    self.norm2 = RMSNorm(config.hidden_dim)
    self.ff = SwiGLU(config.hidden_dim)
    self.drop = nn.Dropout(config.dropout)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    B, T, C = x.shape
    q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
    q, k = rotary(q), rotary(k)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
    x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, T, C)))
    return x + self.drop(self.ff(self.norm2(x)))


class MainLayer(nn.Module):
  def __init__(self, config: ModelConfig) -> None:
    super().__init__()
    self.layers = nn.ModuleList([MainBlock(config) for _ in range(config.n_layers)])
    self.norm = RMSNorm(config.hidden_dim)

  def forward(self, x, valid, return_hierarchy: bool = False):
    for layer in self.layers:
      x = layer(x)
    x = self.norm(x) * valid.unsqueeze(-1)
    return x, 0.0, ([] if return_hierarchy else None)

class HChunking(nn.Module):
  def __init__(self, config: ModelConfig, has_io: bool = True, stage_idx: int = 0):
    super().__init__()
    assert len(config.stage_dims) >= 1, "stage_dims must have at least 1 level"
    assert len(config.stage_dims) == len(config.stage_target_lens), (
      f"stage_dims ({len(config.stage_dims)}) and stage_target_lens ({len(config.stage_target_lens)}) must match"
    )
    d_stage = config.stage_dims[stage_idx]
    self.target_len = config.stage_target_lens[stage_idx]
    stage_cfg = replace(config, embed_dim=d_stage, hidden_dim=d_stage)

    self.config = stage_cfg
    self.stage_idx = stage_idx
    self.encoder = ByteEncoder(
      config=stage_cfg,
      has_embedding=has_io
    )
    self.rms_e = RMSNorm(dim=stage_cfg.embed_dim)
    self.router = RoutingModule(config=stage_cfg)

    if stage_idx + 1 < len(config.stage_dims):
      d_next = config.stage_dims[stage_idx + 1]
      self.up_proj = nn.Linear(d_stage, d_next) if d_next != d_stage else None
      self.down_proj = nn.Linear(d_next, d_stage) if d_next != d_stage else None
      self.main_layer = HChunking(config, has_io=False, stage_idx=stage_idx + 1)
    else:
      self.up_proj = None
      self.down_proj = None
      self.main_layer = MainLayer(config=stage_cfg)
    self.rms_m = RMSNorm(dim=stage_cfg.hidden_dim)
    self.proj = nn.Linear(stage_cfg.embed_dim, stage_cfg.hidden_dim)
    self.decoder = ByteDecoder(
      config=stage_cfg,
      has_lm_head=has_io
    )
    self.rms_d = RMSNorm(dim=stage_cfg.embed_dim) if not has_io else None

  def forward(self, x, valid_chunks = None, return_hierarchy: bool = False):
    enc_out = self.rms_e(self.encoder(x))
    B, T, C = enc_out.shape

    if valid_chunks is None:
      valid_chunks = torch.ones((B, T), device=x.device, dtype=torch.bool)

    p = self.router(enc_out) * valid_chunks
    b = (p > self.config.boundry_prob) * valid_chunks

    # downsample to B, M, C for the batch
    downsampled_x, current_valid, new_probs = pack_and_pad(enc_out, p, self.config.boundry_prob)
    main_in = self.up_proj(downsampled_x) if self.up_proj is not None else downsampled_x
    main_out, inner_ratio_loss, inner_b = self.main_layer(main_in, current_valid, return_hierarchy=return_hierarchy)
    if self.down_proj is not None:
      main_out = self.down_proj(main_out)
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
    N = self.target_len
    ratio_loss = (N / (N - 1.0)) * ((N - 1.0) * F * G + (1.0 - F) * (1.0 - G)) + inner_ratio_loss
    
    decoded = self.decoder(upsampled_x + self.proj(enc_out))
    if self.rms_d is not None:
      decoded = self.rms_d(decoded)

    return decoded, ratio_loss, ([b] + inner_b if return_hierarchy else b)