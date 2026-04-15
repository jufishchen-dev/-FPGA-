import cv2
import numpy as np
import os

def image_to_hex_txt(image_path, txt_path):
    # 1. 检查文件是否存在
    if not os.path.exists(image_path):
        print(f"❌ 错误：找不到图像文件 {image_path}，请检查路径是否正确！")
        return

    # 2. 读取图像（以灰度模式读取）
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"❌ 错误：无法解析图像文件 {image_path}")
        return

    # 3. 缩放到 CNN 要求的 28x28 尺寸
    img_resized = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)

    # 4. 检查背景颜色并处理（模型通常需要黑底白字）
    # 如果图像四个角的像素平均值偏白（>127），说明是白底黑字，需要反色
    corners_mean = np.mean([img_resized[0,0], img_resized[0,27], img_resized[27,0], img_resized[27,27]])
    if corners_mean > 127:
        img_resized = cv2.bitwise_not(img_resized)
        print("🔍 检测到白底图，已自动反色为黑底白字。")

    # 5. 将 2D 矩阵展平为 1D 数组 (长度 784)
    img_flattened = img_resized.flatten()

    # 6. 确保输出目录存在
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)

    # 7. 写入到十六进制 txt 文件
    with open(txt_path, 'w') as f:
        for pixel in img_flattened:
            # 将 0-255 的整数转换为 2 位小写十六进制，并换行
            # 例如：255 -> ff, 0 -> 00, 128 -> 80
            hex_str = f"{pixel:02x}\n"
            f.write(hex_str)
            
    print(f"✅ 成功！已将 784 个十六进制像素写入: {txt_path}")

# ================= 使用示例 =================
if __name__ == "__main__":
    # 【请修改这里】：填入你桌面上 test3.jpg 的绝对路径
    # 注意前面的 'r' 不要删掉，它允许你直接粘贴 Windows 的默认路径
    input_image_path = r"D:\My_AI_Project\test2.jpg" 
    
    # 你的 Vivado 工程里的 txt 输出路径 (根据你之前的截图推测)
    output_txt_path = r"D:\My_AI_Project\phase2_fpga\verilog_weights\test_image.txt"
    
    image_to_hex_txt(input_image_path, output_txt_path)