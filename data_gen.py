import torch
import torch.nn as nn
from dataclasses import dataclass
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
    return state.transpose(0,1).contiguous(), action.transpose(0,1).contiguous(), m, c

class train_loader1():
    def __init__(self,Bs,Bt,T):
        self.Bs = Bs
        self.Bt = Bt
        self.T = T
        self.current_s_posn = 0
        self.current_t_posn = 0
        self.state,self.action,_,_ = simulate()
    def next_batch(self):
        s = self.state[self.current_s_posn:self.current_s_posn+self.Bs , self.current_t_posn:self.current_t_posn+self.Bt*self.T , :].reshape(self.Bs*self.Bt,self.T,4)
        y = self.state[self.current_s_posn:self.current_s_posn+self.Bs , 1+self.current_t_posn:self.current_t_posn+self.Bt*self.T+1 , :].reshape(self.Bs*self.Bt,self.T,4)
        a = self.action[self.current_s_posn:self.current_s_posn+self.Bs , self.current_t_posn:self.current_t_posn+self.Bt*self.T , :].reshape(self.Bs*self.Bt,self.T,2)
        self.current_s_posn += self.Bs
        self.current_t_posn += self.Bt*self.T
        if self.current_t_posn + self.Bt*self.T + 1 >= self.state.size(1):
            self.current_t_posn = 0
        if self.current_s_posn + self.Bs >= self.state.size(0):
            self.current_s_posn = 0
        return s,a,y

@dataclass
class Config:
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4

class CasualSelfAttention(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.c_attn = nn.Linear(config.n_embd , 3*config.n_embd)
        self.c_proj = nn.Linear(config.n_embd , config.n_embd)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
    def forward(self,x):
        B,T,C = x.size()
        qkv = self.c_attn(x)    
        q,k,v = qkv.split(self.n_embd,dim = 2)
        q = q.view(B,T,self.n_head, C//self.n_head).transpose(1,2)
        k = k.view(B,T,self.n_head, C//self.n_head).transpose(1,2)
        v = v.view(B,T,self.n_head, C//self.n_head).transpose(1,2)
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
        self.state_proj = nn.Linear(4, config.n_embd)
        self.action_proj = nn.Linear(2, config.n_embd)
        self.time_emb = nn.Embedding(8, config.n_embd)
        self.type_emb = nn.Embedding(2, config.n_embd)
        self.transformer = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, 4)

    def forward(self, s,a,targets = None):
        B,T,_ = s.size()
        te = self.time_emb(torch.arange(T, device=s.device))
        s_tok = self.state_proj(s) + te + self.type_emb.weight[0]
        a_tok = self.action_proj(a) + te + self.type_emb.weight[1]
        emb = torch.stack([s_tok, a_tok], dim=2).reshape(B, 2 * T, -1)
        x = self.transformer(emb)
        x = self.ln_f(x)
        pred = self.head(x[:,1::2])
        loss = None
        if targets is not None:
            loss = F.mse_loss(pred, targets)
        return pred,loss
@torch.no_grad()
def rollout(model, s_ctx, a_all, H):
    """
    s_ctx: (B, K, 4)      real states s_t ... s_{t+K-1}
    a_all: (B, K+H-1, 2)  actions a_t ... a_{t+K+H-2}
    returns: (B, H, 4)    predicted s_{t+K} ... s_{t+K+H-1}
    """
    model.eval()
    K = s_ctx.size(1)
    s_win = s_ctx
    preds = []
    for i in range(H):
        a_win = a_all[:, i:i + K]                 # actions aligned with the current state window
        pred, _ = model(s_win, a_win)             # (B, K, 4), output j predicts the state after s_win[:, j]
        nxt = pred[:, -1]                         # prediction for the state after the last one
        preds.append(nxt)
        s_win = torch.cat([s_win[:, 1:], nxt[:, None]], dim=1)   # slide the window, using the model's own output
    return torch.stack(preds, dim=1)

max_lr = 6e-4
min_lr = max_lr/10
warmup_steps = 10
max_steps = 1000
def get_lr(step):
    if step <  warmup_steps:
        return max_lr * step / warmup_steps
    if step > max_steps:
        return min_lr
    return min_lr + (max_lr - min_lr) * (1 + math.cos(math.pi * (step - warmup_steps) / (max_steps - warmup_steps))) / 2

model = GPT(Config())
model.to(device)
model = torch.compile(model)
train_loader = train_loader1(200,2,8)


optimizer = torch.optim.AdamW(model.parameters(),lr = 3e-4,betas=(0.9,0.95),eps=1e-8)
for step in range(max_steps):
    t0 = time.time()
    optimizer.zero_grad()
    s , a , y = train_loader.next_batch()
    s , a , y = s.to(device) , a.to(device) , y.to(device)
    pred, loss = model(s,a,y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
    lr = get_lr(step+1)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    optimizer.step()
    torch.cuda.synchronize()
    t1 = time.time()
    dt = (t1-t0)*1000
    tok_sec = (2 * train_loader.Bs * train_loader.Bt * train_loader.T)/(t1-t0)
    if(step % 100 == 0):
        print(f"step {step} loss is {loss.item()} time is {dt} tok per sec is {tok_sec} norm is {norm}")
    

state, action, m, c = simulate(n_traj=200, seed=123)   # (200,301,4), (200,300,2)
K, H, t0 = 8, 32, 50

s_ctx = state[:, t0:t0 + K]
a_all = action[:, t0:t0 + K + H - 1]
truth = state[:, t0 + K:t0 + K + H]

pred = rollout(model, s_ctx.to(device), a_all.to(device), H).cpu()

err      = ((pred - truth) ** 2).mean(dim=(0, 2))                 # error at each horizon step
baseline = ((s_ctx[:, -1:] - truth) ** 2).mean(dim=(0, 2))        # "nothing moves" baseline
print(err[[0, 4, 9, 19, 31]], baseline[[0, 4, 9, 19, 31]])
