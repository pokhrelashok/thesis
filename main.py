from typing import Any

from models import HChunking, ModelConfig
from torch.utils.data import (DataLoader, Dataset)
import torch

class NepaliDataset(Dataset):
  def __init__(self, config:ModelConfig) -> None:
    super().__init__()
    self.config = config
    with open("./dataset/nepali.txt", "r", encoding="utf-8") as f:
      text = f.read()
      self.data = torch.tensor(list(text.encode("utf-8")))

  def __len__(self):
    return (len(self.data) // self.config.seq_len)

  def __getitem__(self, index) -> Any:
    return self.data[index*self.config.seq_len:(index+1)*self.config.seq_len], self.data[(index*self.config.seq_len)+1:(index+1)*self.config.seq_len+1]


def generate(model: HChunking, config: ModelConfig, temperature=1.0):
  with torch.no_grad():
    model.eval()
    generated = torch.tensor(list("From".encode("utf-8")))
    generated = generated.unsqueeze(0).to(config.device)
    while generated.shape[-1] < config.seq_len:
      predictions, _, boundries = model(generated)
      logits = predictions[:, -1, :]/temperature
      top_k_vals, top_k_indices = torch.topk(logits, 24, dim=-1)
      filtered_logits = torch.full_like(logits, float("-inf"))
      filtered_logits.scatter_(dim=-1, index=top_k_indices, src=top_k_vals)
      probs = torch.nn.functional.softmax(filtered_logits, dim=-1)
      next_token = torch.multinomial(probs, num_samples=1)
      # best = torch.argmax(predictions[:, -1, :], dim=-1)
      generated = torch.concat((generated, next_token), dim=-1)
    boundries = boundries[0].tolist() #type: ignore
    boundries.append(False)
    print_with_boundries(generated[0].tolist(), boundries)

def log_and_print(text: str, log_file: str = "generation_log_np_re.txt"):
    print(text)
    with open(log_file, "a", encoding="utf-8") as f:
      f.write(text + "\n\n")

def print_with_boundries(byte:list, boundries: list):
    new_bytes=[]
    for i in range(len(boundries)):
      if boundries[i]:
        new_bytes.append(ord("_"))
      new_bytes.append(byte[i])
    log_and_print(bytes(byte).decode("utf-8", errors="replace"))
    log_and_print(bytes(new_bytes).decode("utf-8", errors="replace"))

def main():
  config = ModelConfig(stage_dims=(256, 512, 768), stage_target_lens=(8, 8, 8))
  train_ds = NepaliDataset(config)
  train_dl = DataLoader(dataset=train_ds, batch_size=config.batch_size, shuffle=True)
  model = HChunking(config)

  model = model.to(config.device)
  epochs = 500
  optim = torch.optim.AdamW(
    model.parameters(),
    lr = 3e-4,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01,
  )
  for i in range(epochs):
    epoch_loss = 0
    model.train()
    for x, y in train_dl:
      x = x.to(config.device)
      y = y.to(config.device)
      optim.zero_grad()
      predictions, ratio_loss, _ = model(x)
      loss = torch.nn.functional.cross_entropy(predictions.view(-1, config.vocab_size), y.view(-1)) + 0.03 * ratio_loss
      epoch_loss += loss.item()
      loss.backward()
      optim.step()

    if i%5==0:
      print(f"At epoch {i} loss is {epoch_loss/len(train_dl)}")
      generate(model, config)
    
main()
