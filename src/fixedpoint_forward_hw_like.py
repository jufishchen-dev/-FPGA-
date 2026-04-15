import torch
import torch.nn as nn
import cv2
import numpy as np

from test_single_image import SimpleCNN, EMNIST_MAPPING  # 直接复用你的结构和映射

# 当前配置：8bit 权重 Q2.6（fractional_bits=6），16bit bias Q5.11（fractional_bits=11）
W_FRAC = 6
B_FRAC = 11


def quantize_weight(t: torch.Tensor, frac: int) -> torch.Tensor:
    scale = 2 ** frac
    q = torch.round(t * scale)
    q = torch.clamp(q, -128, 127)  # int8 范围
    return q.to(torch.int16)       # 用 int16 累加更安全


def quantize_bias(t: torch.Tensor, frac: int) -> torch.Tensor:
    scale = 2 ** frac
    q = torch.round(t * scale)
    q = torch.clamp(q, -32768, 32767)  # int16
    return q.to(torch.int16)


def hw_conv1(x_float: torch.Tensor, model: SimpleCNN) -> torch.Tensor:
    """
    模拟 conv1_wrapper + conv2d_core + ReLU + 不改变 Q 标度。
    x_float: (1,1,28,28)，已经做了硬件归一化的浮点
    返回: (1,6,24,24) 的浮点特征图（从定点还原回 float，便于后续和 PyTorch 层串接）
    """
    device = x_float.device
    N, C, H, W = x_float.shape  # 1,1,28,28
    assert (N, C, H, W) == (1, 1, 28, 28)

    # 量化输入到 Q2.6 整数（和权重同一 frac，方便乘法后 >>>6）
    x_q = torch.round(x_float * (2 ** W_FRAC)).to(torch.int16)  # (1,1,28,28)

    # 量化 conv1 权重和 bias
    w = model.conv1.weight.data.clone()  # (6,1,5,5)
    b = model.conv1.bias.data.clone()    # (6,)
    w_q = quantize_weight(w, W_FRAC)     # int16, Q2.6
    b_q = quantize_bias(b, B_FRAC)       # int16, Q5.11

    out = torch.zeros((1, 6, 24, 24), dtype=torch.int32, device=device)

    # 硬件等效: 对每个 out_ch,row,col 做 5x5 卷积 + bias(Q5.11) + ReLU
    for oc in range(6):
        for oh in range(24):
            for ow in range(24):
                acc = 0
                for kh in range(5):
                    for kw in range(5):
                        ih = oh + kh
                        iw = ow + kw
                        x_v = int(x_q[0, 0, ih, iw])
                        w_v = int(w_q[oc, 0, kh, kw])
                        # Verilog: (window * weight) >>> 6
                        acc += (x_v * w_v) >> W_FRAC
                # 此时 acc 约为 Q(2*W_FRAC - W_FRAC) = QW_FRAC; 再加 bias(Q5.11) 前要对齐标度
                # 简化：先把 acc 提升到 Q5.11（左移 (B_FRAC-W_FRAC)）
                acc_q511 = acc << (B_FRAC - W_FRAC)
                acc_q511 += int(b_q[oc])
                # ReLU
                if acc_q511 < 0:
                    acc_q511 = 0
                out[0, oc, oh, ow] = acc_q511

    # out 当前在 Q5.11，转回 float 便于后续 FC 处理
    out_float = out.to(torch.float32) / (2 ** B_FRAC)
    return out_float


def hw_fc_layer(x_float: torch.Tensor, weight: nn.Linear, bias: nn.Linear) -> torch.Tensor:
    """
    模拟 fc_layer：输入 x_float 视为 Q5.11，权重 Q2.6，bias Q5.11，乘法 >>>6 后累加，再加 bias + ReLU。
    x_float: (1, in_features)
    """
    device = x_float.device
    in_features = x_float.shape[1]
    out_features = weight.weight.shape[0]

    # 量化
    x_q = torch.round(x_float * (2 ** B_FRAC)).to(torch.int32)    # Q5.11
    w_q = quantize_weight(weight.weight.data.clone(), W_FRAC)     # (out,in), Q2.6
    b_q = quantize_bias(bias.bias.data.clone(), B_FRAC)           # (out,), Q5.11

    out = torch.zeros((1, out_features), dtype=torch.int32, device=device)

    for o in range(out_features):
        acc = 0
        for i in range(in_features):
            xv = int(x_q[0, i])           # Q5.11
            wv = int(w_q[o, i])           # Q2.6
            # (Q5.11 * Q2.6) ≈ Q(5+2).(11+6) = Q7.17，右移 6 位 → Q7.11
            acc += (xv * wv) >> W_FRAC
        acc += int(b_q[o])                # bias Q5.11
        if acc < 0:
            acc = 0
        out[0, o] = acc                   # Q5.11

    return out.to(torch.float32) / (2 ** B_FRAC)  # 转回 float 继续算


def hw_forward(image_path: str, model_path: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 加载浮点模型参数
    model = SimpleCNN(num_classes=47).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 读图 + 28x28 + 自动反色（与 img2hex/test_single_image 一致）
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("❌ 无法读取图像:", image_path)
        return

    img_resized = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)
    corners_mean = np.mean([
        img_resized[0, 0],
        img_resized[0, 27],
        img_resized[27, 0],
        img_resized[27, 27],
    ])
    if corners_mean > 127:
        img_resized = cv2.bitwise_not(img_resized)

    pixels = img_resized.astype(np.uint8)
    # 硬件归一化：pixel_out = pixel_in - 128
    x_hw = (pixels.astype(np.int16) - 128) / 128.0          # 约 [-1,1)
    x_hw = torch.from_numpy(x_hw).float().unsqueeze(0).unsqueeze(0).to(device)  # (1,1,28,28)

    # 1) conv1 + pool（全部用“硬件等价”的算子）
    conv1_out = hw_conv1(x_hw, model)                       # (1,6,24,24)
    # MaxPool2d 2x2, stride 2 —— 与硬件 maxpool2d 的映射一致
    pool = nn.MaxPool2d(kernel_size=2, stride=2)
    pooled = pool(conv1_out)                                # (1,6,12,12)

    # 2) 展平输入到 FC1
    x_fc1_in = pooled.view(1, -1)                           # (1, 6*12*12 = 864)

    # 3) FC1（硬件等价）
    fc1_out = hw_fc_layer(x_fc1_in, model.fc1, model.fc1)   # 这里第二个 bias 参数其实只用 .bias

    # 4) ReLU（和硬件一样）
    fc1_out_relu = torch.relu(fc1_out)

    # 5) FC2（硬件等价）
    fc2_out = hw_fc_layer(fc1_out_relu, model.fc2, model.fc2)

    logits = fc2_out[0].cpu().numpy()
    print("\n--- 硬件定点前向的 47 维 logits ---")
    print(logits)
    idx = int(np.argmax(logits))
    ch = EMNIST_MAPPING[idx]

    print("\n========== 硬件等价定点前向 结果 ==========")
    print(f"Index: {idx} (hex: {hex(idx)})")
    print(f"Char : '{ch}'")
    print("==========================================")


if __name__ == "__main__":
    hw_forward(
        image_path=r"D:\My_AI_Project\test2.jpg",
        model_path=r"D:\My_AI_Project\emnist_cnn_model_phase1.pth",
    )