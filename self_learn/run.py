import math
from importlib import import_module
from pathlib import Path

import torch 
import torch.nn as nn

from loguru import logger
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

from config import CFG

from v1_vec_mhsa.bigram_model_v9 import BigramModelV9
from v2_glu.bigram_model_v10_swiglu import BigramModelV10_swiglu
from v2_glu.bigram_model_v10_glu_diffs import BigramModelV10_GLU


torch.manual_seed(1337)
"""
    Init tensorBoard:
        * Loss
        * Perplexity
        * generalization gap
        * Мониторинг градиентов
        * распределение весов и градиентов
"""
run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
writer = SummaryWriter(
    #log_dir=f"runs/BigramModelV9_without_ResNetConnections/{run_name}",
    log_dir=f"runs/BigramModelV10_GLU/{run_name}",
    flush_secs=10
)



with (Path(__file__).parent / "data" / "input.txt").open(encoding="utf-8") as f:
    text = f.read()


"""
    создание словаря
"""
# here are all the unique chars that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)
# create a mapping from chars to int
stoi = {ch:i for i, ch in enumerate(chars)} #
itos = {i:ch for i, ch in enumerate(chars)} #

encode = lambda s:[stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join(itos[i] for i in l) # decoder: take a list of integers, output a string

# Tran and test splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x bigram_model_v8and targets y
    data = train_data if split == "train" else val_data

    ix = torch.randint(len(data) - CFG.CONTEXT_SIZE, (CFG.BATCH_SIZE,))

    x = torch.stack([data[i : i+CFG.CONTEXT_SIZE] for i in ix])
    y = torch.stack([data[i+1 : i+CFG.CONTEXT_SIZE+1] for i in ix])

    x, y = x.to(CFG.DEVICE), y.to(CFG.DEVICE)

    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(CFG.EVAL_ITERS)

        for k in range(CFG.EVAL_ITERS):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


#model = BigramModelV10_swiglu(vocab_size).to(CFG.DEVICE)
model = BigramModelV10_GLU(vocab_size).to(CFG.DEVICE)
# create optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=CFG.LEARNING_RATE,
    weight_decay= 0.01, # 0.01
)

for iter in range(CFG.MAX_ITERS):
    if iter % CFG.EVAL_INTERVAL == 0:
        losses = estimate_loss()

        """
            1) Write Loss
        """
        writer.add_scalars(
            "Loss",
            {
                "train": losses["train"].item(),
                "val": losses["val"].item(),
            },
            iter
        )
        """
            2) Write Perplexity
        """
        writer.add_scalars(
            "Perplexity",
            {
                "train": math.exp(losses["train"].item()),
                "val": math.exp(losses["val"].item()),
            },
            iter
        )
        """
            3) Write Metrics/generalization_gap
        """
        writer.add_scalar(
            "Metrics/generalization_gap",
            (losses["val"] -  losses["train"]).item(),
            iter
        )



        logger.info(f"step: {iter}: train_loss: {losses['train']:.4f}, val_loss: {losses['val']:.4f}")

    #sample a batch data
    xb, yb = get_batch("train")

    #evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()


    """
        Мониторинг градиентов
    """
    if iter % 10 == 0:
        grad_norm = torch.linalg.vector_norm(
            torch.stack(
                [
                    p.grad.detach().norm(2)
                    for p in model.parameters()
                    if p.grad is not None
                ]
            )
        )

        writer.add_scalar(
            "Gradients/global_norm",
            grad_norm.item(),
            iter
        )
        writer.add_scalar(
            "Loss/batch",
            loss.item(),
            iter
        )
        writer.add_scalar(
            "Optimizer/lr",
            optimizer.param_groups[0]["lr"],
            iter
        )

    if iter % 500 == 0:
        for name, param in model.named_parameters():
            writer.add_histogram(
                f"Weights/{name}",
                param.detach(),
                iter
            )

            if param.grad is not None:
                writer.add_histogram(
                    f"Gradients/{name}",
                    param.grad.detach(),
                    iter
                )


    optimizer.step()

writer.close()

# generate from the model
context = torch.zeros(
    (1,1),
    dtype=torch.long,
    device=CFG.DEVICE,
)
print(f"GPT context 🤖: {decode(model.generate(context, max_new_tokens=500)[0].tolist())}")
