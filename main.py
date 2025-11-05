import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from data_generation import *
from detector import *
from train_validate import *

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


# 主函数
def main():

    # 创建模型
    model = OAMPNet(num_layers, N_t, N_r).to(device)

    print("开始训练...")
    train_losses, val_losses = train_model(model, num_epochs, learning_rate, batch_size, N_r, N_t, SNR_dB)

    print("开始测试...")
    ser = validate_model(model, 1000, N_r, N_t, SNR_dB)
    print(f"误符号率 (SER): {ser:.6f}")

    # 绘制训练曲线
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.savefig('training_curve.png')
    plt.show()

    print("测试不同SNR下的性能...")
    snrs = range(0, 20, 2)
    sers = []

    for snr in snrs:
        ser = validate_model(model, 500, N_r, N_t, snr)
        sers.append(ser)
        print(f"SNR: {snr} dB, SER: {ser:.6f}")

    plt.figure(figsize=(10, 5))
    plt.semilogy(snrs, sers, 'o-')
    plt.xlabel('SNR (dB)')
    plt.ylabel('SER')
    plt.title('SER vs SNR')
    plt.grid(True)
    plt.savefig('ser_vs_snr.png')
    plt.show()


if __name__ == "__main__":
    main()