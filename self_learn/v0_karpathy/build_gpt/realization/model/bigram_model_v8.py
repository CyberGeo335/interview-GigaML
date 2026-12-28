import torch
import torch.nn as nn
from torch.nn import functional as F

from model.config import CFG


class Head(nn.Module):
    """
        Class Head:
            * 
    """
    def __init__(self, head_size):
        super().__init__()
        # create key
        self.key = nn.Linear(CFG.N_EMBED, head_size, bias=False)
        # create query
        self.query = nn.Linear(CFG.N_EMBED, head_size, bias=False)
        # create value
        self.value = nn.Linear(CFG.N_EMBED, head_size, bias=False)
        
        self.register_buffer(
            'tril',
            torch.tril(
                torch.ones(CFG.CONTEXT_SIZE, CFG.CONTEXT_SIZE)
            )
        )
        self.dropout = nn.Dropout(CFG.DROPOUT)

    def forward(self, x):
        B, T, C = x.shape 
        k = self.key(x)
        q = self.query(x)
        """
        Compute attention Scores:
            * (Q @ K^T) / sqrt(D)
        """
        wei = q @ k.transpose(-2, -1) * k.size(-1) ** -0.5

        wei = wei.masked_fill(
            self.tril[:T, :T] == 0, float("-inf") # (B,T,T)
        ) 

        wei = F.softmax(wei, dim=-1) # (B, T, T)
        wei = self.dropout(wei)

        v = self.value(x)

        out = wei @ v

        return out


class MultiHeadAttention(nn.Module):
    """
        Multiple heads of self-attention in parallel:
            * In V8 мы:
                * 
    """
    def __init__(self, head_size):
        super().__init__()

        self.heads = nn.ModuleList(
            [Head(head_size) for _ in range(CFG.N_HEAD)]
        )
        self.proj = nn.Linear(CFG.N_EMBED, CFG.N_EMBED)
        self.dropout = nn.Dropout(CFG.DROPOUT)

    def forward(self, x):
        out = torch.cat(
            [h(x) for h in self.heads], dim=-1
        )
        out = self.dropout(self.proj(out))
        return out


class FeedForwardNetwork(nn.Module):
    """
        FeedForwardNetwork:
            *
    """

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(CFG.N_EMBED, 4 * CFG.N_EMBED),
            nn.GELU(), # ReLU -> GELU
            nn.Linear(4 * CFG.N_EMBED, CFG.N_EMBED),
            nn.Dropout(CFG.DROPOUT)
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """
        Transformer block:
            *
    """
    def __init__(self):
        super().__init__()

        assert CFG.N_EMBED % CFG.N_HEAD == 0

        head_size = CFG.N_EMBED // CFG.N_HEAD #TODO: N_EMBED // N_HEAD = 384 // 6 = 64
        
        self.mhsa = MultiHeadAttention(head_size)
        self.ffwd = FeedForwardNetwork()
        self.ln_1 = nn.LayerNorm(CFG.N_EMBED)
        self.ln_2 = nn.LayerNorm(CFG.N_EMBED)

    def forward(self, x):
        x = x + self.mhsa(self.ln_1(x))
        x = x + self.ffwd(self.ln_2(x))
        return x


class BigramModelV8(nn.Module):
    """
        Version 8:
            * 
    """
    def __init__(self, vocab_size):
        super().__init__()

        self.token_embedding_table = nn.Embedding(vocab_size, CFG.N_EMBED)  
        self.position_embedding_table = nn.Embedding(CFG.CONTEXT_SIZE, CFG.N_EMBED)

        self.blocks = nn.Sequential(
            *[Block() for _ in range(CFG.N_LAYER)]
        ) 

        self.ln_f = nn.LayerNorm(CFG.N_EMBED)
        self.llm_head = nn.Linear(CFG.N_EMBED, vocab_size)

    def forward(self, idx, targets=None):
        # idx and targets are both (B,T) tensor of integers
        # idx — целочисленный тензор формы (B, T) с ID входных токенов.
        # targets, если передан, содержит ID ожидаемых следующих токенов той же формы.
        # B — число последовательностей в батче, T — длина каждой последовательности
        B, T = idx.shape

        token_embed = self.token_embedding_table(idx) # (BATCH, TIME, C -> N_EMBED)
        position_embed = self.position_embedding_table(torch.arange(T, device=CFG.DEVICE))
        x = token_embed + position_embed
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.llm_head(x) # (BATCH, TIME, VOCAB_SIZE)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)

            targets = targets.view(B * T)
            # считаем loss между логитами и таргетами
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last context_size tokens
            idx_cond = idx[:, -CFG.CONTEXT_SIZE:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :]  # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1)  # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx




    