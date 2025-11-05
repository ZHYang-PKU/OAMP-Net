import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from data_generation import *


# 参数设置
N_t = 4  # 发射天线数
N_r = 8  # 接收天线数
SNR_dB = 10
num_layers = 4
batch_size = 128
num_epochs = 100
learning_rate = 0.001
num_train = 10000
num_val = 2000
mod_type = 'QPSK'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 训练函数
def train_model(model, num_epochs, learning_rate, batch_size, N_r, N_t, SNR_dB):
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    train_losses = []
    val_losses = []

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        num_batches = max(1, num_train // batch_size)

        for _ in range(num_batches):
            try:
                x, H, y, noise_power = generate_data(batch_size, N_r, N_t, SNR_dB, mod_type)
                x, H, y = x.to(device), H.to(device), y.to(device)
                noise_power = noise_power.to(device)

                optimizer.zero_grad()
                output = model(H, y, noise_power)
                loss = criterion(output, x)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
            except Exception as e:
                print(f"训练错误: {e}")
                continue

        model.eval()
        val_loss = 0
        num_val_batches = max(1, num_val // batch_size)

        with torch.no_grad():
            for _ in range(num_val_batches):
                try:
                    x, H, y, noise_power = generate_data(batch_size, N_r, N_t, SNR_dB, mod_type)
                    x, H, y = x.to(device), H.to(device), y.to(device)
                    noise_power = noise_power.to(device)

                    output = model(H, y, noise_power)
                    loss = criterion(output, x)
                    val_loss += loss.item()
                except Exception as e:
                    print(f"验证错误: {e}")
                    continue

        if num_batches > 0:
            train_loss /= num_batches
        if num_val_batches > 0:
            val_loss /= num_val_batches

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if (epoch + 1) % 5 == 0:
            print(f'Epoch [{epoch + 1}/{num_epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')

    return train_losses, val_losses


# 测试函数
def validate_model(model, batch_size, N_r, N_t, SNR_dB):
    model.eval()
    with torch.no_grad():
        x, H, y, noise_power = generate_data(batch_size, N_r, N_t, SNR_dB, mod_type)
        x, H, y = x.to(device), H.to(device), y.to(device)
        noise_power = noise_power.to(device)

        output = model(H, y, noise_power)

        # 计算误符号率
        x_hard = torch.sign(x)
        output_hard = torch.sign(output)

        ser = torch.mean((x_hard != output_hard).float())

        return ser.item()