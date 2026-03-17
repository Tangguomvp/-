import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'  # 解决OpenMP库冲突

import torch
from torch import nn
import torch.nn.functional as F
import tkinter as tk
from tkinter import ttk
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # 导入matplotlib.pyplot
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
from PIL import Image, ImageDraw


# 定义卷积神经网络模型（需与训练时完全一致）
class CNNNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.dropout(self.conv2(x)), 2))
        x = x.view(-1, 32 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# 加载预训练模型
def load_model(model_path='best_model.pth'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNNet().to(device)
    try:
        # 显式设置weights_only=True，更安全
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        print(f"成功加载模型: {model_path}")
    except FileNotFoundError:
        print(f"错误: 未找到模型文件 {model_path}，请先训练模型！")
        exit(1)
    model.eval()
    return model, device


# 手写数字识别应用
class HandwritingApp:
    def __init__(self, root, model, device):
        self.root = root
        self.root.title("手写数字识别")
        self.model = model
        self.device = device
        self.root.geometry("800x400")

        # 创建画布
        self.canvas_width = 280
        self.canvas_height = 280
        self.canvas = tk.Canvas(root, width=self.canvas_width, height=self.canvas_height, bg="white")
        self.canvas.grid(row=0, column=0, padx=10, pady=10)

        # 绑定鼠标事件
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.start_paint)

        # 创建按钮
        self.clear_button = ttk.Button(root, text="清除", command=self.clear_canvas)
        self.clear_button.grid(row=1, column=0, pady=5)

        self.recognize_button = ttk.Button(root, text="识别", command=self.recognize_digit)
        self.recognize_button.grid(row=2, column=0, pady=5)

        # 创建结果显示区域
        self.result_label = ttk.Label(root, text="识别结果将显示在这里", font=("Arial", 14))
        self.result_label.grid(row=3, column=0, pady=10)

        # 创建概率分布图
        self.prob_frame = ttk.Frame(root)
        self.prob_frame.grid(row=0, column=1, rowspan=4, padx=10, pady=10, sticky="nsew")

        self.prob_fig = plt.figure(figsize=(5, 4))  # 使用plt创建图表
        self.prob_canvas = FigureCanvasTkAgg(self.prob_fig, master=self.prob_frame)
        self.prob_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # 初始化
        self.last_x = None
        self.last_y = None
        self.image = Image.new("L", (self.canvas_width, self.canvas_height), 255)
        self.draw = ImageDraw.Draw(self.image)

        # 调整列权重
        root.grid_columnconfigure(1, weight=1)
        root.grid_rowconfigure(0, weight=1)

    def start_paint(self, event):
        self.last_x = event.x
        self.last_y = event.y

    def paint(self, event):
        if self.last_x and self.last_y:
            self.canvas.create_line((self.last_x, self.last_y, event.x, event.y),
                                    width=10, fill="black", capstyle=tk.ROUND, smooth=True)
            self.draw.line((self.last_x, self.last_y, event.x, event.y),
                           width=10, fill=0, joint="round")
        self.last_x = event.x
        self.last_y = event.y

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_width, self.canvas_height), 255)
        self.draw = ImageDraw.Draw(self.image)
        self.result_label.config(text="识别结果将显示在这里", foreground="black")

        # 清除概率分布图
        self.prob_fig.clear()
        self.prob_canvas.draw()

    def recognize_digit(self):
        # 预处理图像
        img = self.image.resize((28, 28), Image.Resampling.LANCZOS)
        img = np.array(img)
        img = 255 - img  # 反转颜色（MNIST中数字为白色，背景为黑色）

        # 显示预处理后的图像
        self.prob_fig.clear()
        ax1 = self.prob_fig.add_subplot(121)
        ax1.imshow(img, cmap='gray')
        ax1.set_title("预处理后的图像")
        ax1.axis('off')

        # 预处理为模型输入格式
        img_tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 255.0
        img_tensor = torch.nn.functional.normalize(img_tensor, mean=(0.1307,), std=(0.3081,))
        img_tensor = img_tensor.to(self.device)

        # 模型预测
        with torch.no_grad():
            output = self.model(img_tensor)
            probabilities = F.softmax(output, dim=1)
            predicted = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0, predicted].item() * 100

        # 更新结果标签
        self.result_label.config(text=f"识别结果: {predicted}\n置信度: {confidence:.2f}%", foreground="black")

        # 显示概率分布图
        ax2 = self.prob_fig.add_subplot(122)
        digits = list(range(10))
        probs = probabilities[0].cpu().numpy()
        ax2.bar(digits, probs, color='skyblue')
        ax2.set_xlabel('数字')
        ax2.set_ylabel('概率')
        ax2.set_title('分类概率分布')
        ax2.set_xticks(digits)
        ax2.set_ylim(0, 1)

        self.prob_fig.tight_layout()
        self.prob_canvas.draw()


# 主函数
def main():
    # 加载模型
    model, device = load_model()

    # 创建GUI应用
    root = tk.Tk()
    app = HandwritingApp(root, model, device)
    root.mainloop()


if __name__ == "__main__":
    main()