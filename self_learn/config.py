import torch 

class CFG:
    """
    Config:
        * 

    """
    VOCAB_SIZE: int | None = None 
    BATCH_SIZE = 32 # 64
    CONTEXT_SIZE = 256
    MAX_ITERS = 5_000
    EVAL_INTERVAL = 500
    LEARNING_RATE = 3e-4
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    EVAL_ITERS = 200 # 200
    N_EMBED = 384 # TO
    N_HEAD = 6
    N_LAYER = 6
    DROPOUT = 0.2

    FROM_ZERO = False # True
