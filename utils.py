import torch

def pack_and_pad(x: torch.Tensor, probs: torch.Tensor, threshold: float):
    mask = probs >= threshold
    B, T, C = x.shape
    mask = mask.bool()

    counts = mask.sum(dim=1)                 
    M = int(counts.max().item())             

    out = x.new_zeros((B, M, C))
    pos = mask.cumsum(dim=1) - 1           
    b_idx, t_idx = mask.nonzero(as_tuple=True)
    out[b_idx, pos[b_idx, t_idx]] = x[b_idx, t_idx]
    new_mask = torch.arange(M, device=x.device).unsqueeze(0) < counts.unsqueeze(1)

    new_prob = probs.new_zeros((B, M))
    new_prob[b_idx, pos[b_idx, t_idx]] = probs[b_idx, t_idx]

    return out, new_mask, new_prob
