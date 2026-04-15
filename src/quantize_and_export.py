import torch
import torch.nn as nn
import numpy as np
import os


# 量化配置（方便你手动扫描不同 frac）
CONV1_FRAC = 6  # Conv1 权重使用 Q2.6
FC1_FRAC   = 7  # FC1 权重使用 Q1.7
FC2_FRAC   = 7  # FC2 权重使用 Q1.7（你可以尝试改成 6 或 5 再观察结果）


class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(in_features=6 * 12 * 12, out_features=84)
        self.fc2 = nn.Linear(in_features=84, out_features=num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(-1, 6 * 12 * 12)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


def quantize_and_save(tensor, filename, total_bits, fractional_bits):
    scale_factor = 2**fractional_bits
    np_tensor = tensor.detach().cpu().numpy()
    quantized_tensor = np.round(np_tensor * scale_factor)
    
    if total_bits == 8:
        min_val, max_val = -128, 127
        dtype, hex_fmt = np.int8, '%02x'
    elif total_bits == 16:
        min_val, max_val = -32768, 32767
        dtype, hex_fmt = np.int16, '%04x'
    else:
        raise ValueError("只支持 8 或 16-bit")
        
    clamped_tensor = np.clip(quantized_tensor, min_val, max_val)
    
    # 溢出探针：精准计算并拦截灾难性的量化溢出
    clip_ratio = np.mean(quantized_tensor != clamped_tensor) * 100
    if clip_ratio > 0:
        print(f"  [⚠️ 致命警告] {filename} 中有 {clip_ratio:.2f}% 的参数超出物理位宽被强行截断！硬件计算将发生严重失真。")
    
    int_tensor = clamped_tensor.astype(dtype)
    flattened_tensor = int_tensor.flatten()

    if total_bits == 8:
        uint_tensor = flattened_tensor.astype(np.uint8)
    else:
        uint_tensor = flattened_tensor.astype(np.uint16)
        
    np.savetxt(filename, uint_tensor, fmt=hex_fmt)
    print(f"  ✅ 成功导出 {filename} (共 {len(flattened_tensor)} 个值)")

def main():
    num_classes = 47
    model_path = 'emnist_cnn_model_phase1.pth'
    
    output_dir = "verilog_weights"
    os.makedirs(output_dir, exist_ok=True)
    
    print("加载已训练的模型...")
    model = SimpleCNN(num_classes)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()

    # （当前版本）先不做自动缩放，只用上面的 FRAC 配置控制小数位

    print("\n开始量化和导出权重...")
    
    print("\n量化 8-bit 权重：Conv1 / FC1 / FC2 使用当前 FRAC 配置 ...")
    # Conv1: 使用 CONV1_FRAC；FC1/FC2: 使用各自 FRAC
    quantize_and_save(model.conv1.weight, os.path.join(output_dir, 'conv1_weights.txt'), 8, CONV1_FRAC)
    quantize_and_save(model.fc1.weight, os.path.join(output_dir, 'fc1_weights.txt'), 8, FC1_FRAC)
    quantize_and_save(model.fc2.weight, os.path.join(output_dir, 'fc2_weights.txt'), 8, FC2_FRAC)

    print("\n量化 16-bit 偏置 (Q5.11 格式)...")
    quantize_and_save(model.conv1.bias, os.path.join(output_dir, 'conv1_bias.txt'), 16, 11)
    quantize_and_save(model.fc1.bias, os.path.join(output_dir, 'fc1_bias.txt'), 16, 11)
    quantize_and_save(model.fc2.bias, os.path.join(output_dir, 'fc2_bias.txt'), 16, 11)
    
    print("\n--- 全量参数导出完成 ---")

if __name__ == '__main__':
    main()