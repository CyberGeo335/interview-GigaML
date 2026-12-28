import torch 
import torch.nn as nn

from loguru import logger

from model.config import CFG

from model.bigram_model_v8 import BigramModelV8 

torch.manual_seed(1337)

with open("../data/input.txt", "r") as f:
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
    # generate a small batch of data of inputs x and targets y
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


model = BigramModelV8(vocab_size).to(CFG.DEVICE)

# create optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=CFG.LEARNING_RATE,
)

for iter in range(CFG.MAX_ITERS):
    if iter % CFG.EVAL_INTERVAL == 0:
        losses = estimate_loss()
        logger.info(f"step: {iter}: train_loss: {losses['train']:.4f}, val_loss: {losses['val']:.4f}")

    #sample a batch data
    xb, yb = get_batch("train")

    #evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# generate from the model
context = torch.zeros(
    (1,1),
    dtype=torch.long,
    device=CFG.DEVICE,
)
print(f"GPT context 🤖: {decode(model.generate(context, max_new_tokens=500)[0].tolist())}")
