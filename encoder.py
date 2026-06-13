import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

class Encoder(nn.Module):
    def __init__(self, embed_size=768, num_heads=3, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_size)
        self.attention = nn.MultiheadAttention(embed_size, num_heads, dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(embed_size)
        self.ff = nn.Sequential(
            nn.Linear(embed_size, 4 * embed_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * embed_size, embed_size),
            nn.Dropout(dropout)
        )
        self.dropout = nn.Dropout(dropout)

    # def gelu(x):
    #     return 0.5 * x (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.0447715 * x**3)))

    def forward(self, x):
        x = self.ln1(x)
        x = x + self.attention(x, x, x)[0]
        x = x + self.ff(self.ln2(x))
        return x
    
class MHAtt(nn.Module):
    def __init(
            self, 
            x: int, 
            n_head: int, 
            attn,
            batch_first:bool=False
        ) -> None :
        if x % n_head != 0 :
            raise ValueError('x dim must be divisible by n_heads')
        
        self.embedDim = x
        self.num_heads = n_head
        self.batch_fis
        return 0

    def attention(self, q, k, v, mask):
        tmp = np.matmul(    q, np.transpose(k))
        attention = np.matmul(self.softmax(tmp / np.sqrt(mask)), v)

        return attention
    
    def teacher_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask):
        return self.softmax(q @ k.T / np.sqrt(q.shape[-1]) + mask) @ v
    
    #activation
    def softmax(self, z: np.array):
        # Python Loop Version
        # exps = [np.exp(exp) for exp in z]
        # return [ exp / np.sum(exps) for exp in exps ]
        
        # Numpy Version
        exps = np.exp(z)
        return exps / np.sum(exps)
