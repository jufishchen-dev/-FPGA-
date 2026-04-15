# eval_cnn.py —— 只加载并评估已训练好的 EMNIST CNN 模型

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

MODEL_PATH = 'emnist_cnn_model_phase1.pth'  # 确保路径和 train 时一致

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

def main():
    print("开始评估已训练好的 EMNIST CNN 模型...")

    # 1. 数据预处理（与 train_cnn.py 完全一致）
    transform = transforms.Compose([
        transforms.Lambda(lambda img: transforms.functional.rotate(img, -90)),
        transforms.Lambda(lambda img: transforms.functional.hflip(img)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # 2. 加载测试集
    testset = torchvision.datasets.EMNIST(
        root='./data',
        split='balanced',
        train=False,
        download=True,
        transform=transform
    )
    testloader = DataLoader(testset, batch_size=64, shuffle=False)

    num_classes = len(testset.classes)
    print(f"测试集中检测到 {num_classes} 个分类。")

    # 3. 构建模型并加载权重
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    model = SimpleCNN(num_classes=num_classes).to(device)

    print(f"从 {MODEL_PATH} 加载模型权重...")
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)

    # 4. 在测试集上评估
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    final_accuracy = 100.0 * correct / total
    print(f"\n已保存模型在测试集上的准确率: {final_accuracy:.2f}% ({correct}/{total})")


if __name__ == "__main__":
    main()