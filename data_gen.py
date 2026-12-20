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
        delta = self.state[:, 1:] - self.state[:, :-1]               # (N, T, 4)
        self.s_mean, self.s_std = self.state.mean((0, 1)), self.state.std((0, 1)) + 1e-8
        self.a_std = self.action.std((0, 1)) + 1e-8
        self.d_mean, self.d_std = delta.mean((0, 1)), delta.std((0, 1)) + 1e-8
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
        y = ((y - s) - self.d_mean) / self.d_std     # normalized change
        s = (s - self.s_mean) / self.s_std
        a = a / self.a_std
        return s, a, y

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
def rollout(model, s_ctx, a_all, H, stats):
    s_mean, s_std, a_std, d_mean, d_std = [t.to(s_ctx.device) for t in stats]
    model.eval()
    K = s_ctx.size(1)
    s_win = s_ctx                                            # raw units
    preds = []
    for i in range(H):
        a_win = a_all[:, i:i + K]
        pred, _ = model((s_win - s_mean) / s_std, a_win / a_std)
        nxt = s_win[:, -1] + pred[:, -1] * d_std + d_mean    # undo delta normalization
        preds.append(nxt)
        s_win = torch.cat([s_win[:, 1:], nxt[:, None]], dim=1)
    return torch.stack(preds, dim=1)



max_lr = 6e-4
min_lr = max_lr/10
warmup_steps = 10
max_steps = 10000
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
    

state, action, m, c = simulate(n_traj=200, seed=123)
K, H, t0 = 8, 32, 50

s_ctx = state[:, t0:t0 + K]
a_all = action[:, t0:t0 + K + H - 1]
truth = state[:, t0 + K:t0 + K + H]

stats = (train_loader.s_mean, train_loader.s_std, train_loader.a_std,
         train_loader.d_mean, train_loader.d_std)
pred = rollout(model, s_ctx.to(device), a_all.to(device), H, stats).cpu()

err      = ((pred - truth) ** 2).mean(dim=(0, 2))
baseline = ((s_ctx[:, -1:] - truth) ** 2).mean(dim=(0, 2))
print(err[[0, 4, 9, 19, 31]], baseline[[0, 4, 9, 19, 31]])


import matplotlib.pyplot as plt

H_plot, t0 = 64, 50                       # rollout length for the plot
state, action, m, c = simulate(n_traj=200, seed=123)

s_ctx = state[:, t0:t0 + K]
a_all = action[:, t0:t0 + K + H_plot - 1]
truth = state[:, t0 + K:t0 + K + H_plot]
pred  = rollout(model, s_ctx.to(device), a_all.to(device), H_plot, stats).cpu()

# pick two random trajectories with clearly different masses
g = torch.Generator().manual_seed(1)
while True:
    i, j = torch.randint(0, 200, (2,), generator=g).tolist()
    if abs(m[i].item() - m[j].item()) > 3:
        break

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for row, idx in enumerate([i, j]):
    ctx, tr, pr = s_ctx[idx], truth[idx], pred[idx]

    # left: path in the x-y plane
    ax = axes[row, 0]
    ax.plot(ctx[:, 0], ctx[:, 1], 'k.-', label='context (real)')
    ax.plot(tr[:, 0], tr[:, 1], 'g-', label='actual')
    ax.plot(pr[:, 0], pr[:, 1], 'r--', label='predicted')
    ax.set_title(f"mass {m[idx].item():.1f}, drag {c[idx].item():.2f}")
    ax.set_xlabel('x'); ax.set_ylabel('y')
    ax.set_aspect('equal', adjustable='datalim')
    ax.legend()

    # right: x and y against rollout step
    ax = axes[row, 1]
    steps = range(H_plot)
    ax.plot(steps, tr[:, 0], 'g-',  label='x actual')
    ax.plot(steps, pr[:, 0], 'g--', label='x predicted')
    ax.plot(steps, tr[:, 1], 'b-',  label='y actual')
    ax.plot(steps, pr[:, 1], 'b--', label='y predicted')
    ax.set_xlabel('rollout step'); ax.set_ylabel('position')
    ax.legend()

plt.tight_layout()
plt.savefig('rollout.png', dpi=150)
plt.show()