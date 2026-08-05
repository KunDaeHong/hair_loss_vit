import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.linear import NonDynamicallyQuantizableLinear

import math
import numpy as np
from concurrent.futures import ThreadPoolExecutor as tpl

class Encoder(nn.Module):
    def __init__(self, embed_size=768, num_heads=3, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_size)
        #self.attention = nn.MultiheadAttention(embed_size, num_heads, dropout, batch_first=True)
        self.attention = MHAtt(embed_size, num_heads, batch_first=True, dropout=dropout)
        self.ln2 = nn.LayerNorm(embed_size)
        self.ff = nn.Sequential(
            nn.Linear(embed_size, 4 * embed_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * embed_size, embed_size),
            nn.Dropout(dropout)
        )
        # self.dropout = nn.Dropout(dropout)

    # def gelu(x):
    #     return 0.5 * x (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.0447715 * x**3)))

    def forward(self, x):
        norm_x = self.ln1(x)
        # x = x + self.attention(norm_x, norm_x, norm_x)[0] #Use it if you used torch MultiheadAttention 
        x = x + self.attention(norm_x, norm_x, norm_x)
        x = x + self.ff(self.ln2(x))
        return x
    
class MHAtt(nn.Module):
    def __init__(
            self, 
            x: int, #embed_size
            n_heads: int, #헤드 갯수
            batch_first:bool=False,
            dropout:float=0.0,
            bias:bool=True,
            add_bias_kv:bool=False,
            add_zero_attn:bool=False,
            kdim=None,
            vdim=None,
        ) -> None :
        super().__init__()
        if x % n_heads != 0 :
            raise ValueError('x dim must be divisible by n_heads')
        
        self.embedDim = x
        self.dropout = dropout
        self.kdim = kdim if kdim is not None else x
        self.vdim = vdim if vdim is not None else x
        self.qkv_same_embed_dim = self.kdim == x and self.vdim == x

        self.num_heads = n_heads
        self.batch_first = batch_first #현재 이게 기본값으로 계산되도록 되어 있음.

        self.head_dim = self.embedDim // n_heads
        assert self.head_dim * self.num_heads == self.embedDim, "x must be divisible by n_head"

        if not self.qkv_same_embed_dim:
            self.q_proj_weight = nn.Parameter(torch.empty(self.embedDim, self.embedDim))
            self.k_proj_weight = nn.Parameter(torch.empty(kdim, kdim))
            self.v_proj_weight = nn.Parameter(torch.empty(vdim, vdim))
            self.register_parameter('in_proj_weight', None)
        else:
            self.in_proj_weight = nn.Parameter(torch.empty(3 * self.embedDim, self.embedDim))
            self.register_parameter('q_proj_weight', None)
            self.register_parameter('k_proj_weight', None)
            self.register_parameter('v_proj_weight', None)
        
        if bias:
            self.in_proj_bias = nn.Parameter(torch.empty(3 * self.embedDim))
        else :
            self.register_parameter('in_proj_bias', None)
        
        self.out_proj = NonDynamicallyQuantizableLinear(x, x, bias=bias)

        if add_bias_kv: 
            self.bias_k = nn.Parameter(torch.empty((1, 1, self.embedDim)))
            self.bias_v = nn.Parameter(torch.empty((1, 1, self.embedDim)))
        else:
            self.bias_k = self.bias_v = None

        if self.in_proj_weight is not None:
            nn.init.xavier_uniform_(self.in_proj_weight)

        if self.q_proj_weight is not None and self.k_proj_weight is not None and self.v_proj_weight is not None:
            nn.init.xavier_uniform_(self.q_proj_weight)
            nn.init.xavier_uniform_(self.k_proj_weight)
            nn.init.xavier_uniform_(self.v_proj_weight)

        if self.bias_k is not None and self.bias_v is not None:
            nn.init.zeros_(self.bias_k)
            nn.init.zeros_(self.bias_v)
    
    def attention(
            self, 
            q: torch.Tensor, 
            k: torch.Tensor, 
            v: torch.Tensor, 
            #mask,
            dropout: float = 0.0,
        ):
        tmp = torch.matmul(q, k.transpose(-2, -1))
        attn = self.softmax(tmp / math.sqrt(q.shape[-1])) #mask뺌

        if not dropout <= 0.0:
            attn = F.dropout(attn, dropout, self.training)

        attention = torch.matmul(attn, v)

        return attention
    
    # def teacher_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask):
    #     return self.softmax(q @ k.T / np.sqrt(q.shape[-1]) + mask) @ v
    
    #activation
    def softmax(self, z: np.array):
        # Python Loop Version
        # exps = [np.exp(exp) for exp in z]
        # return [ exp / np.sum(exps) for exp in exps ]
        
        # Torch version
        max_threshold = torch.max(z, dim=-1, keepdim=True)[0]
        max_tensor = z - max_threshold
        exps = torch.exp(max_tensor)
        return exps / (torch.sum(exps, dim=-1, keepdim=True) + 1e-9)
    
    #Private
    # def _forward_hook(
    #         self,
    #         q: torch.Tensor, 
    #         k: torch.Tensor, 
    #         v: torch.Tensor, 
    #         embed_dim: int,
    #         head_dim: int,
    #         in_proj_weight: torch.Tensor,
    # ):

    #     return head
    
    def num_heads_tpl(
            self, 
            n_heads: int,
            q: torch.Tensor, 
            k: torch.Tensor, 
            v: torch.Tensor, 
            embed_dim: int,
            head_dim: int,
            in_proj_weight: torch.Tensor,
        ):

        #input proj
        if not self.qkv_same_embed_dim:
            n_q_proj_weight = self.q_proj_weight[:]
            n_k_proj_weight = self.k_proj_weight[:]
            n_v_proj_weight = self.v_proj_weight[:]
        else:
            n_q_proj_weight = in_proj_weight[:embed_dim, :]
            n_k_proj_weight = in_proj_weight[embed_dim : embed_dim * 2, :]
            n_v_proj_weight = in_proj_weight[embed_dim * 2 :, :]

        """
        *in_proj_weight를 헤드에 따라 연산을 안한 이유:
        한번에 matmul를 하여 학습하는 것이 속도가 빠름. 
        in_proj_weight는 **torch.empty(3 * self.embedDim, self.embedDim)**이기에 q, k, v가 linear형태로 순차 배열되어 있음.
        그래서 아래 코드처럼 슬라이스가 필요함.
        1. 처음 - embed_dim (q의 가중치) [embed_dim 갯수 (q)(현재 부분) + embed_dim 갯수 (k) + embed_dim 갯수 (v)]
        2. embed_dim - embed_dim*2 (k의 가중치) [embed_dim 갯수 (q) + embed_dim 갯수 (k)(현재 부분) + embed_dim 갯수 (v)]
        3. embed_dim*2 - 마지막 (v의 가중치) [embed_dim 갯수 (q) + embed_dim 갯수 (k) + embed_dim 갯수 (v)(현재 부분)]
        ``
        n_q_proj_weight = in_proj_weight[:embed_dim, :]
        n_k_proj_weight = in_proj_weight[embed_dim : embed_dim * 2, :]
        n_v_proj_weight = in_proj_weight[embed_dim * 2 :, :]
        ``
        
        *n_q matmul 계산에서 가중치 n_q(k,v)_weight를 Transpose 해주는 이유:
        예)
        (원본상태)
        nquery = [
            [ q0,  q1,  q2,  q3 ], - [행 0]: 0번 토큰 (각질)
            [ q4,  q5,  q6,  q7 ], - [행 1]: 1번 토큰 (홍반)
            [ q8,  q9, q10, q11 ]  - [행 2]: 2번 토큰 (모낭)
        ]
        n_q_weight = [
            [ qw0,  qw1,  qw2,  qw3 ], - [행 0]: 0번 가중치 (각질)
            [ qw4,  qw5,  qw6,  qw7 ], - [행 1]: 1번 가중치 (홍반)
            [ qw8,  qw9, qw10, qw11 ]  - [행 2]: 2번 가중치 (모낭)
        ]
        
        이기에 서로를 matmul(행렬곱) 시 가로줄과 세로줄을 곱하기에
        q0(각질) * qw0(각질가중치) -> q1(각질) * qw4(홍반가중치)??
        엉뚱한 것과 곱하게 됨.
        그래서 아래와 같이 weight를 Transpose 시 세로는 모두 각질이 되어 서로 맞는 가중치와 결합하게 됨.
                열 0 (각질)   열 1 (홍반)   열 2 (모낭)
        [행 0]: [    qw0,          qw4,          qw8    ]
        [행 1]: [    qw1,          qw5,          qw9    ]
        [행 2]: [    qw2,          qw6,          qw10   ]
        [행 3]: [    qw3,          qw7,          qw11   ]
        q0(각질) * qw0(각질가중치) -> q1 * qw1 ... 이런식으로 맞게 계산
        """
        n_q = torch.matmul(q, n_q_proj_weight.T)
        n_k = torch.matmul(k, n_k_proj_weight.T)
        n_v = torch.matmul(v, n_v_proj_weight.T)

        B, N, C = n_q.shape #batch, sequence_length, embed_dim
        heads: torch.Tensor = []

        n_q_head = n_q.reshape(B, N, n_heads, head_dim).transpose(1, 2)
        n_k_head = n_k.reshape(B, N, n_heads, head_dim).transpose(1, 2)
        n_v_head = n_v.reshape(B, N, n_heads, head_dim).transpose(1, 2)
        attn = self.attention(n_q_head, n_k_head, n_v_head)

        return attn.transpose(1, 2).reshape(B, N, C)

        # for n in n_heads :
        #     n_q_head = n_q[:, : head_dim * n : head_dim * (n+ 1)]
        #     n_k_head = n_k[:, : head_dim * n : head_dim * (n+ 1)]
        #     n_v_head = n_v[:, : head_dim * n : head_dim * (n+ 1) ]
        #     head = self.attention(n_q_head, n_k_head, n_v_head)
        #     heads = torch.cat(heads, head)

        

        # def worker(idx):
        #     return self._forward_hook(
        #         idx, 
        #         q, 
        #         k, 
        #         v,
        #         embed_dim,
        #         head_dim,
        #         in_proj_weight,
        #     )

        # with tpl(max_workers=n_heads) as p:
        #     results = list(p.map(worker,allocate_idx))

        # return torch.concatenate(heads, axis=-1)
    
    def forward(
            self, 
            q: torch.Tensor, 
            k: torch.Tensor, 
            v: torch.Tensor, 
    ):
        concat_heads = self.num_heads_tpl(
            self.num_heads,
            q, 
            k, 
            v, 
            self.embedDim, 
            self.head_dim, 
            self.in_proj_weight,
        )

        multi_att = self.out_proj(concat_heads)

        return multi_att
