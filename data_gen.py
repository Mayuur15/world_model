import torch
import torch.nn as nn
import dataclasses as dataclass
from torch.nn import functional as F
import math
import time

device = 'cpu'
if torch.cuda.is_available():
    device = 'cuda'

def simulate(n_traj=10000, T=300, dt=0.05, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = torch.rand(n_traj, 1, generator=g) * 8.0 + 2.0     
    c = torch.rand(n_traj, 1, generator=g) * 1.9 + 0.1     

    state = torch.zeros(T + 1, n_traj, 4)                  
    action = torch.zeros(T, n_traj, 2)                      

    a = c / m
    decay = torch.exp(-a * dt)
    one_minus_decay = -torch.expm1(-a * dt)

    for t in range(T):
        F = (torch.rand(n_traj, 2, generator=g) * 2 - 1) * 10.0
        x, v = state[t, :, :2], state[t, :, 2:]
        v_inf = F / c
        state[t + 1, :, :2] = x + v_inf * dt + (v - v_inf) / a * one_minus_decay
        state[t + 1, :, 2:] = v_inf + (v - v_inf) * decay
        action[t] = F
    return state.transpose(0,1), action.transpose(0,1), m, c

class train_loader():
    def __init__(self,B,T):
        self.B = B
        self.T = T
        self.current_posn = 0
        self.state,self.action,_,_ = simulate()
    def next_batch(self):
        s = self.state[self.current_posn]


@dataclass
class Config:
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4

class CasualSelfAttention(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.c_attn = self.Linear(config.n_embd , 3*config.n_embd)
        self.c_prof = self.Linear(config.n_embd , config.n_embd)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
    def forward(self,x):
        B,T,C = x.size()
        qkv = self.c_attn(x)
        q,k,v = qkv.split(self.n_embd,dim = 2)
        q = q.view(B,T,self.n_head, C/self.n_head).tanspose(1,2)
        k = k.view(B,T,self.n_head, C/self.n_head).tanspose(1,2)
        v = v.view(B,T,self.n_head, C/self.n_head).tanspose(1,2)
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        y = y.transpose(1,2).contiguous().view(B,T,C)
        y = self.c_proj(y)
        return y



class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(config.n_embd * 4, config.n_embd)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x
class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CasualSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.state_proj = nn.Linear(4, 128)
        self.action_proj = nn.Linear(2, 128)
        self.time_emb = nn.Embedding(8, 128)
        self.type_emb = nn.Embedding(2, 128)
        self.transformer = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, 4)

    def forward(self, s,a,targets = None):
        B,T = s.size()
        te = self.time_emb(torch.arange(T, device=s.device))
        s_tok = self.state_proj(s) + te + self.type_emb.weight[0]
        a_tok = self.action_proj(a) + te + self.type_emb.weight[1]
        emb = torch.stack([s_tok, a_tok], dim=2).reshape(B, 2 * T, -1)
        x = self.transformer(emb)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy

max_lr = 6e-4
min_lr = max_lr/10
warmup_steps = 10
max_steps = 50
def get_lr(step):
    if step <  warmup_steps:
        return max_lr * step / warmup_steps
    if step > max_steps:
        return min_lr
    return min_lr + (max_lr - min_lr) * (1 + math.cos(math.pi * (step - warmup_steps) / (max_steps - warmup_steps))) / 2

model = GPT(Config())
model.to(device)
model = torch.compile(model)

optimizer = torch.optim.AdamW(model.parameters(),lr = 3e-4,betas=(0.9,0.95),eps=1e-8)
for step in range(max_steps):
    t0 = time.time()
    optimizer.zero_grad()
    s , a , y = train_loader.next_batch()
    s , a , y = s.to(device) , a.to(device) , y.to(device)
    logits, loss = model(s,a,y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    optimizer.step()
    torch.cuda.synchronize()
    t1 = time.time()
    dt = (t1-t0)*1000
    tok_sec = (train_loader.B * train_loader.T)/(t1-t0)
    print(f"step {step} loss is {loss.item()} time is {dt} tok per sec is {tok_sec} norm is {norm}")
    


