import torch
import torch.nn as nn
from torch.nn import functional as F

from config import CFG


class VectorizedMultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()

        self.num_heads = CFG.N_HEAD
        self.head_size = CFG.N_EMBED // CFG.N_HEAD
        self.n_embed = CFG.N_EMBED

        self.qkv = nn.Linear(
            CFG.N_EMBED,
            3 * CFG.N_EMBED,
            bias=False
        )

        self.proj = nn.Linear(
            self.n_embed,
            self.n_embed,
        )

        self.register_buffer(
            "tril",
            torch.tril(
                torch.ones(CFG.CONTEXT_SIZE, CFG.CONTEXT_SIZE)
            )
        )

        self.dropout = nn.Dropout(CFG.DROPOUT)

    def forward(self, x):
        B, T, C = x.shape
        H = self.num_heads
        D = self.head_size

        # 1) Получаем Q, K, V для всех голов
        qkv = self.qkv(x) # [B, T, 3*C]

        # 2) Разделяем Q, K, V
        q, k, v = qkv.chunk(3, dim=-1)

        # 3) Выделяем отдельную размерность голов
        q = q.reshape(B, T, H, D).transpose(1, 2)
        k = k.reshape(B, T, H, D).transpose(1, 2)
        v = v.reshape(B, T, H, D).transpose(1, 2)

        # q, k, v: [B, H, T, D]
        
        # 4) Attention для всех голов одновременно 
        wei = q @ k.transpose(-2, -1) * D ** -0.5
        # [B, H, T, T]

        # 5) Casual mask
        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        out = wei @ v
        out = out.transpose(1, 2).reshape(B, T, C)

        return self.dropout(self.proj(out))




class GatedFeedForward(nn.Module):
    def __init__(self, variant="swiglu"):
        super().__init__()

        dim_ff = CFG.N_EMBED

        hidden_dim = 8 * dim_ff // 3

        activations = {
            "bilinear": nn.Identity(),
            "glu": nn.Sigmoid(),
            "reglu": nn.ReLU(),
            "geglu": nn.GELU(),
            "swiglu": nn.SiLU(),
        }

        self.activations = activations[variant]

        self.gate = nn.Linear(dim_ff, hidden_dim, bias=False)
        self.up = nn.Linear(dim_ff, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim_ff, bias=False)

        self.dropout = nn.Dropout(CFG.DROPOUT)

    def forward(self, x):
        gate = self.activations(self.gate(x))

        up = self.up(x)

        x = gate * up
        x = self.down(x)
        
        return self.dropout(x)


class Block(nn.Module):
    """
        Transformer block:
            *
    """
    def __init__(self):
        super().__init__()

        assert CFG.N_EMBED % CFG.N_HEAD == 0

        self.vmhsa = VectorizedMultiHeadAttention()
        
        self.ffwd = GatedFeedForward(
            variant="swiglu" #TODO: check variants from comments
        )
        
        self.ln_1 = nn.LayerNorm(CFG.N_EMBED)
        self.ln_2 = nn.LayerNorm(CFG.N_EMBED)

    def forward(self, x):
        x = x + self.vmhsa(self.ln_1(x))
        x = x + self.ffwd(self.ln_2(x))
        return x


class BigramModelV10_GLU(nn.Module):
    """
        Version 9:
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




    