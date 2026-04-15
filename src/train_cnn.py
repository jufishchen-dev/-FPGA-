# train_cnn.py (阶段一: EMNIST - 数字和字母)

# 1. 导入所有必要的库
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

print("PyTorch 和 Torchvision 导入成功！")

# 2. 定义你的 CNN 模型 (可配置版本)
#    这个模型架构可以被复用，无论你有10个类还是100个类
class SimpleCNN(nn.Module):
    # (修改点!) 让 'init' 函数接收一个 num_classes 参数
    def __init__(self, num_classes, conv_channels=6, fc_hidden=84, dropout_p=0.4):
        super(SimpleCNN, self).__init__()
        # 我们的模型很简单: Conv -> ReLU -> Pool -> FC1 -> ReLU -> FC2
        
        # 卷积层: 1个输入通道(黑白图片), 6个输出通道, 5x5的卷积核
        self.conv_channels = conv_channels
        self.fc_hidden = fc_hidden
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=conv_channels, kernel_size=5)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_p)
        # 池化层: 2x2最大池化
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # 第一个全连接层 (维度计算)
        # EMNIST 图片也是 28x28
        # 经过 5x5 Conv -> (28-5+1) = 24x24
        # 经过 2x2 Pool -> 12x12
        # 我们有 6 个通道, 所以 6 * 12 * 12 = 864
        self.fc1 = nn.Linear(in_features=conv_channels * 12 * 12, out_features=fc_hidden)
        
        # (修改点!) 最终输出层: 使用传入的 num_classes
        self.fc2 = nn.Linear(in_features=fc_hidden, out_features=num_classes)

    def forward(self, x):
        # 定义数据“前向传播”的流程
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        
        # 展平数据，以送入全连接层
        x = x.view(-1, self.conv_channels * 12 * 12)
        
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# 3. 准备数据 (E-MNIST)
print("正在准备 E-MNIST 数据...")

# 可复现与日志
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

REPO_ROOT = Path(__file__).resolve().parent
LOG_CSV = REPO_ROOT / "train_emnist_log.csv"

# (修改点!) EMNIST 的数据转换 (这是修复旋转与增强的关键)
train_transform = transforms.Compose([
    # 1. (关键!) 将图片“转正”
    #    EMNIST 数据集中的图像是逆时针旋转90度并且水平翻转的
    transforms.Lambda(lambda img: transforms.functional.rotate(img, -90)), # 顺时针转90度 (即-90度)
    transforms.Lambda(lambda img: transforms.functional.hflip(img)),      # 水平翻转
    transforms.RandomRotation(degrees=10),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    
    # 2. 将图片转为Tensor
    transforms.ToTensor(),
    
    # 3. 归一化 (使用0.5作为均值和标准差)
    transforms.Normalize((0.5,), (0.5,))
])

eval_transform = transforms.Compose([
    transforms.Lambda(lambda img: transforms.functional.rotate(img, -90)),
    transforms.Lambda(lambda img: transforms.functional.hflip(img)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# (修改点!) 下载并加载“训练集” (使用 EMNIST)
# 我们使用 'balanced' 版本, 它包含了数字和字母 (47类)
train_full = torchvision.datasets.EMNIST(root='./data', 
                                         split='balanced', 
                                         train=True,
                                         download=True, # 如果本地没有, download=True 会自动下载
                                         transform=train_transform)
# 验证集仅做归一化，不做增强
val_full = torchvision.datasets.EMNIST(root='./data',
                                       split='balanced',
                                       train=True,
                                       download=True,
                                       transform=eval_transform)

val_ratio = 0.1
val_size = int(len(train_full) * val_ratio)
train_size = len(train_full) - val_size
perm = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(SEED))
train_indices = perm[:train_size].tolist()
val_indices = perm[train_size:].tolist()
train_subset = Subset(train_full, train_indices)
val_subset_eval = Subset(val_full, val_indices)

trainloader = DataLoader(train_subset, batch_size=64, shuffle=True)
valloader = DataLoader(val_subset_eval, batch_size=64, shuffle=False)

# (修改点!) 下载并加载“测试集” (使用 EMNIST)
testset = torchvision.datasets.EMNIST(root='./data', 
                                        split='balanced', 
                                        train=False,
                                        download=True, 
                                        transform=eval_transform)
testloader = DataLoader(testset, batch_size=64,
                                         shuffle=False)

# (修改点!) 自动获取分类数量
num_classes = len(train_full.classes)
print(f"数据准备完毕！检测到 {num_classes} 个分类。")

# 4. 实例化模型、损失函数和优化器
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"将使用 {device} 进行训练...")

# (修改点!) 实例化模型时, 把 num_classes 传进去
model = SimpleCNN(num_classes=num_classes, conv_channels=6, fc_hidden=84, dropout_p=0.4).to(device) 
criterion = nn.CrossEntropyLoss() # 损失函数: 交叉熵
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4) # 优化器：提高初始学习率，添加权重衰减

# 添加学习率调度器：当验证准确率不再提升时降低学习率
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=True)

# 5. 训练模型
print("开始训练 (阶段一：EMNIST)...")
print("目标准确率: 95% 以上")
num_epochs = 50  # 增加训练轮数到50轮
target_accuracy = 0.95  # 目标准确率95%

best_accuracy = 0.0
best_model_state = None
early_stop_patience = 10
bad_epochs = 0

# 记录每一轮的训练/验证准确率，方便后续画图
epoch_stats = []  # 每个元素为 (epoch_index, train_accuracy, val_accuracy)

for epoch in range(num_epochs):
    # 训练阶段
    model.train()
    running_loss = 0.0
    train_correct = 0
    train_total = 0
    
    for i, data in enumerate(trainloader, 0):
        # data 是一个 [inputs, labels] 的列表
        inputs, labels = data[0].to(device), data[1].to(device)

        # 梯度清零
        optimizer.zero_grad()

        # 正向传播 -> 计算损失 -> 反向传播 -> 优化
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # 统计训练准确率
        _, predicted = torch.max(outputs.data, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()

        # 打印统计信息
        running_loss += loss.item()
        if i % 200 == 199:    # 每200个小批次打印一次
            print(f'[{epoch + 1}, {i + 1:5d}] 损失: {running_loss / 200:.3f}, 训练准确率: {100 * train_correct / train_total:.2f}%')
            running_loss = 0.0
    
    train_accuracy = train_correct / train_total
    
    # 验证阶段（在验证集上评估）
    model.eval()
    correct = 0
    total = 0
    val_loss = 0.0
    
    with torch.no_grad(): # 评估时不需要计算梯度
        for data in valloader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            
            # 找到概率最高的那个分类
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    val_accuracy = correct / total
    avg_val_loss = val_loss / len(valloader)
    
    # 保存本轮的统计信息
    epoch_stats.append((epoch + 1, train_accuracy, val_accuracy))
    
    # 打印每个epoch的结果
    print(f'Epoch [{epoch + 1}/{num_epochs}] - 训练准确率: {100 * train_accuracy:.2f}%, '
          f'验证准确率: {100 * val_accuracy:.2f}%, 验证损失: {avg_val_loss:.4f}, '
          f'学习率: {optimizer.param_groups[0]["lr"]:.6f}')
    
    # 更新学习率调度器
    scheduler.step(val_accuracy)
    
    # 保存最佳模型
    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy
        best_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        bad_epochs = 0
        print(f'  *** 新的最佳验证准确率: {100 * best_accuracy:.2f}% ***')
    else:
        bad_epochs += 1
        if bad_epochs >= early_stop_patience:
            print(f'\n验证集 {early_stop_patience} 轮未提升，提前停止。')
            break
    
    # 如果达到目标准确率，提前停止
    if val_accuracy >= target_accuracy:
        print(f'\n达到目标准确率 {target_accuracy * 100:.1f}%！提前停止训练。')
        break

print('\n训练完成！')

# 输出每一轮的训练/验证准确率，方便画图
print('\n每一轮的训练/验证准确率（可复制到 Excel 作图）：')
print('epoch,train_accuracy,val_accuracy')
for e, train_acc, val_acc in epoch_stats:
    # 这里输出的是 0~1 之间的小数；如果想要百分比，可以改成 *100
    print(f'{e},{train_acc:.6f},{val_acc:.6f}')

with open(LOG_CSV, "w", encoding="utf-8") as f:
    f.write("epoch,train_accuracy,val_accuracy\n")
    for e, train_acc, val_acc in epoch_stats:
        f.write(f"{e},{train_acc:.6f},{val_acc:.6f}\n")
print(f"训练日志已保存到 {LOG_CSV}")

# 6. 保存最佳模型
model_path = 'emnist_cnn_model_phase1.pth'
if best_model_state is not None:
    model.load_state_dict(best_model_state)
    torch.save(best_model_state, model_path)
    print(f'最佳模型已保存到 {model_path} (验证准确率: {100 * best_accuracy:.2f}%)')
else:
    torch.save(model.state_dict(), model_path)
    print(f'模型已保存到 {model_path}')

# 7. 最终在测试集上评估模型
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for data in testloader:
        images, labels = data[0].to(device), data[1].to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

final_accuracy = 100 * correct / total
print(f'\n最终测试准确率: {final_accuracy:.2f}% ({correct}/{total})')

if final_accuracy >= 95.0:
    print('✓ 成功达到95%以上的准确率目标！')
else:
    print(f'⚠ 当前准确率 {final_accuracy:.2f}% 未达到95%目标，建议：')
    print('  - 可以继续增加训练轮数')
    print('  - 或者尝试调整学习率和其他超参数')
    print('  - 或者考虑使用数据增强技术')