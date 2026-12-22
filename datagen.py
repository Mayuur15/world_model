import torch


def simulate(n_traj=10000, T=400, dt=0.05, seed=0):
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

def collisions(n_traj=10000, T=300, dt=0.05, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = torch.rand(n_traj , 1  ,generator = g) * 8.0 + 2.0
    state = torch.zeros(n_traj,T+1,4)
    action = torch.zeros(n_traj,T,2)

    g = 9.81




    