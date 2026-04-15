import torch
import torch.nn as nn
import cv2
import numpy as np
import torchvision.transforms as transforms

# 1. 必须把你的模型结构原封不动地放进来，否则 PyTorch 不知道怎么加载权重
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

# EMNIST Balanced 官方的 47 个类别映射表
# 索引 0-9: 数字 0-9
# 索引 10-35: 大写字母 A-Z
# 索引 36-46: 小写字母 (剔除了容易跟大写混淆的，如 c, i, j 等)
EMNIST_MAPPING = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"

def predict_image(image_path, model_path):
    print("加载模型中...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # EMNIST balanced 有 47 个分类
    model = SimpleCNN(num_classes=47).to(device)
    
    # 加载你训练好的权重参数
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except Exception as e:
        print(f"❌ 错误：无法加载模型权重 {model_path}。请确认文件路径是否正确。")
        return
        
    model.eval() # 切换到评估模式 (非常重要)

    print(f"读取图片: {image_path}")
    # 使用 numpy 绕过 cv2 的中文路径问题
    img_data = np.fromfile(image_path, dtype=np.uint8)
    if img_data.size == 0:
        print("❌ 错误：图片读取失败")
        return
    img = cv2.imdecode(img_data, cv2.IMREAD_GRAYSCALE)
    img_resized = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)

    # 自动反色逻辑 (确保黑底白字)
    corners_mean = np.mean([img_resized[0,0], img_resized[0,27], img_resized[27,0], img_resized[27,27]])
    if corners_mean > 127:
        img_resized = cv2.bitwise_not(img_resized)

    # 预处理：必须和训练时保持绝对一致！
    # 注意：训练代码里把 EMNIST 进行了旋转，那是因为 EMNIST 数据本身是倒着的。
    # 我们自己画的图是正的，所以【不需要】旋转，只需要 ToTensor 和 Normalize。
    transform = transforms.Compose([
        transforms.ToTensor(), # 把 0~255 的像素变成 0.0~1.0 的张量
        transforms.Normalize((0.5,), (0.5,)) # 归一化到 -1.0 ~ 1.0
    ])

    # 增加一个 batch 维度 (变成 1, 1, 28, 28)
    input_tensor = transform(img_resized).unsqueeze(0).to(device)

    # 推理
    with torch.no_grad():
        outputs = model(input_tensor)
        
        # 打印部分原始输出，方便和 FPGA 的 fc2_out 对比
        print("\n--- FC2 层原始输出 (Logits) 前 5 个值 ---")
        print(outputs[0][:5].cpu().numpy())
        
        # 获取最大值的索引
        _, predicted = torch.max(outputs.data, 1)
        pred_idx = predicted.item()

    # 解析结果
    pred_char = EMNIST_MAPPING[pred_idx]
    
    print("\n================ 预测结果 ================")
    print(f"网络输出的最大索引 (Index): {pred_idx}")
    print(f"转换为十六进制是: {hex(pred_idx)}")
    print(f"映射的实际字符是: '{pred_char}'")
    print("==========================================")

if __name__ == "__main__":
    # 【请修改为你的真实路径】
    # 你桌面上那个 '3' 的图片路径
    test_image_path = r"C:\Users\Administrator\Desktop\test2.jpg" 
    
    # 你刚刚训练出来的模型权重文件路径
    trained_model_path = r"D:\My_AI_Project\emnist_cnn_model_phase1.pth"
    
    predict_image(test_image_path, trained_model_path)