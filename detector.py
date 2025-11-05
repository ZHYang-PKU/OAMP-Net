import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt


# MMSE去噪器
class MMSEdenoiser(nn.Module):
    def __init__(self, N_t):
        super(MMSEdenoiser, self).__init__()
        self.N_t = N_t

    def forward(self, r, tau_sq):
        constellation = torch.tensor([1 / np.sqrt(2), -1 / np.sqrt(2)], device=r.device)

        batch_size = r.shape[0]
        r_reshaped = r.view(batch_size, 2, self.N_t)
        tau_sq_reshaped = tau_sq.view(batch_size, 1, 1)

        x_hat = torch.zeros_like(r_reshaped)

        for i in range(2):
            r_expanded = r_reshaped[:, i, :].unsqueeze(-1)  # [batch, N_t, 1]
            # 计算每个符号的可能性
            probs = torch.exp(-0.5 * (r_expanded - constellation) ** 2 / tau_sq_reshaped)

            # 计算后验均值
            denominator = torch.sum(probs, dim=-1, keepdim=True)
            numerator = torch.sum(probs * constellation, dim=-1, keepdim=True)
            x_hat[:, i, :] = (numerator / denominator).squeeze(-1)

        x_hat = x_hat.view(batch_size, -1)
        return x_hat


# OAMP-Net层
class OAMPLayer(nn.Module):
    def __init__(self, N_t, N_r):
        super(OAMPLayer, self).__init__()
        self.gamma = nn.Parameter(torch.tensor(1.0))
        self.theta = nn.Parameter(torch.tensor(1.0))
        self.N_t = N_t
        self.N_r = N_r
        self.denoiser = MMSEdenoiser(N_t)

    def forward(self, x_hat, H, y, noise_power):
        batch_size = x_hat.shape[0]

        # 计算H^T H
        HTH = torch.bmm(H.transpose(1, 2), H)  # [batch, 2*N_t, 2*N_t]

        # 计算残差和v_sq
        Hx = torch.bmm(H, x_hat.unsqueeze(-1)).squeeze(-1)  # [batch, 2*N_r]
        H_residual = y - Hx
        numerator = torch.norm(H_residual, dim=1) ** 2 - 2 * self.N_r * noise_power

        # 迹计算
        trace_HTH = torch.diagonal(HTH, dim1=-2, dim2=-1).sum(dim=1)  # [batch]
        v_sq = numerator / trace_HTH
        v_sq = torch.clamp(v_sq, min=1e-9)

        # 计算W_tilde (LMMSE矩阵)
        HHT = torch.bmm(H, H.transpose(1, 2))  # [batch, 2*N_r, 2*N_r]

        # 修改：确保矩阵求逆维度正确
        I_N = torch.eye(2 * self.N_r, device=H.device).unsqueeze(0).repeat(batch_size, 1, 1)
        matrix_to_inv = v_sq.view(-1, 1, 1) * HHT + 0.5 * noise_power * I_N

        # 使用伪逆
        try:
            W_tilde = v_sq.view(-1, 1, 1) * torch.bmm(H.transpose(1, 2), torch.linalg.pinv(matrix_to_inv))
        except:
            # 如果伪逆失败，使用正则化
            reg = 1e-6 * torch.eye(2 * self.N_r, device=H.device).unsqueeze(0)
            matrix_to_inv_reg = matrix_to_inv + reg
            W_tilde = v_sq.view(-1, 1, 1) * torch.bmm(H.transpose(1, 2), torch.linalg.pinv(matrix_to_inv_reg))

        # 计算W_t
        W_tilde_H = torch.bmm(W_tilde, H)  # [batch, 2*N_t, 2*N_t]
        trace_WtH = torch.diagonal(W_tilde_H, dim1=-2, dim2=-1).sum(dim=1)  # [batch]
        W_t = (2 * self.N_t / trace_WtH).view(-1, 1, 1) * W_tilde

        # 计算r_t
        residual = y - torch.bmm(H, x_hat.unsqueeze(-1)).squeeze(-1)
        W_t_residual = torch.bmm(W_t, residual.unsqueeze(-1)).squeeze(-1)
        r_t = x_hat + self.gamma * W_t_residual

        # 计算tau_sq
        I_M = torch.eye(2 * self.N_t, device=H.device).unsqueeze(0).repeat(batch_size, 1, 1)
        B_t = I_M - self.theta * torch.bmm(W_t, H)
        BBt = torch.bmm(B_t, B_t.transpose(1, 2))
        trace_BBt = torch.diagonal(BBt, dim1=-2, dim2=-1).sum(dim=1)

        WWt = torch.bmm(W_t, W_t.transpose(1, 2))
        trace_WWt = torch.diagonal(WWt, dim1=-2, dim2=-1).sum(dim=1)

        tau_sq = (1 / (2 * self.N_t)) * trace_BBt * v_sq + (self.theta ** 2 * noise_power / (4 * self.N_t)) * trace_WWt

        # MMSE去噪
        x_hat_next = self.denoiser(r_t, tau_sq.unsqueeze(1))

        return x_hat_next, v_sq


# OAMP-Net
class OAMPNet(nn.Module):
    def __init__(self, num_layers, N_t, N_r):
        super(OAMPNet, self).__init__()
        self.num_layers = num_layers
        self.N_t = N_t
        self.N_r = N_r
        self.layers = nn.ModuleList([OAMPLayer(N_t, N_r) for _ in range(num_layers)])

    def forward(self, H, y, noise_power):
        batch_size = H.shape[0]
        x_hat = torch.zeros(batch_size, 2 * self.N_t, device=H.device)

        for layer in self.layers:
            x_hat, v_sq = layer(x_hat, H, y, noise_power)

        return x_hat