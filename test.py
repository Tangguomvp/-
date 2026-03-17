import os
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import time
import threading
from collections import defaultdict
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageDraw, ImageTk
import matplotlib.pyplot as plt
import matplotlib

# 设置中文字体
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题


# 改进的残差块（修复原地操作问题）
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, activation='relu'):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 可选激活函数
        self.activation = activation
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.bn1(self.conv1(x))
        if self.activation == 'relu':
            out = F.relu(out)
        elif self.activation == 'leaky_relu':
            out = F.leaky_relu(out, 0.1)

        out = self.bn2(self.conv2(out))
        if self.activation == 'relu':
            out = F.relu(out)
        elif self.activation == 'leaky_relu':
            out = F.leaky_relu(out, 0.1)

        # 关键修改：使用非原地加法替代原地加法
        out = out + self.shortcut(x)  # 非原地操作

        if self.activation == 'relu':
            out = F.relu(out)
        elif self.activation == 'leaky_relu':
            out = F.leaky_relu(out, 0.1)
        return out


# 改进的CNN模型
class ImprovedCNN(nn.Module):
    def __init__(self, activation='relu'):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(16, 16, 2, activation=activation)
        self.layer2 = self._make_layer(16, 32, 2, stride=2, activation=activation)
        self.layer3 = self._make_layer(32, 64, 2, stride=2, activation=activation)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(64, 10)

        # 用于特征可视化
        self.features = []
        self.hook_handles = []
        # 注册钩子
        for name, module in self.named_modules():
            if isinstance(module, nn.Conv2d):
                self.hook_handles.append(module.register_forward_hook(
                    lambda m, inp, out: self.features.append(out.detach())
                ))

    def _make_layer(self, in_channels, out_channels, num_blocks, stride=1, activation='relu'):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(ResidualBlock(in_channels, out_channels, stride, activation))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        self.features = []  # 清除之前的特征
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.dropout(out)
        out = self.fc(out)
        return out


# 数据加载与预处理（测试集数量调整为5000）
def load_datasets(train_samples=60000, test_samples=5000, batch_size=128, augment=True):
    """加载MNIST数据集并进行增强预处理"""
    if augment:
        transform_train = transforms.Compose([
            transforms.RandomAffine(degrees=10, translate=(0.15, 0.15), scale=(0.85, 1.15)),
            transforms.RandomRotation(10),
            transforms.RandomPerspective(distortion_scale=0.1, p=0.5),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
    else:
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform_train)
    test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform_test)

    # 使用指定数量的样本
    train_dataset = Subset(train_dataset, list(range(min(len(train_dataset), train_samples))))
    test_dataset = Subset(test_dataset, list(range(min(len(test_dataset), test_samples))))

    # 数据平衡处理
    train_labels = [label for _, label in train_dataset]
    class_counts = np.bincount(train_labels)
    min_count = min(class_counts)
    class_indices = [[] for _ in range(10)]

    for i, (_, label) in enumerate(train_dataset):
        class_indices[label].append(i)

    # 采样使各类样本数量均衡
    balanced_indices = []
    for indices in class_indices:
        if len(indices) > min_count:
            balanced_indices.extend(np.random.choice(indices, min_count, replace=False))
        else:
            balanced_indices.extend(indices)

    train_dataset = Subset(train_dataset, balanced_indices)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    return train_loader, test_loader, train_dataset, test_dataset


# 模型训练函数
def train_model(model, train_loader, test_loader, epochs=30, lr=0.001, device='cpu', early_stopping=True):
    """训练模型并记录训练历史"""
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)

    history = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': []
    }

    best_acc = 0.0
    best_loss = float('inf')
    patience = 10
    no_improvement = 0

    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for i, (data, target) in enumerate(train_loader):
            if i % 100 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Batch {i}/{len(train_loader)}")
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()

            # 梯度裁剪防止梯度爆炸
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            train_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

        train_loss /= len(train_loader)
        train_acc = 100.0 * correct / total

        # 测试阶段
        model.eval()
        test_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)

                test_loss += loss.item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()

        test_loss /= len(test_loader)
        test_acc = 100.0 * correct / total

        # 更新学习率
        scheduler.step(test_loss)

        # 保存最佳模型
        if test_acc > best_acc or (test_acc == best_acc and test_loss < best_loss):
            best_acc = test_acc
            best_loss = test_loss
            torch.save(model.state_dict(), 'best_model.pth')
            no_improvement = 0
        else:
            no_improvement += 1
            if early_stopping and no_improvement >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

        # 记录训练历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        print(
            f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
            f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")

    # 加载最佳模型
    if os.path.exists('best_model.pth'):
        model.load_state_dict(torch.load('best_model.pth'))
    return history


# 模型评估函数
def evaluate_model(model, test_loader, device='cpu'):
    """评估模型并返回预测结果和指标"""
    model.eval()
    all_preds = []
    all_labels = []
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)

            correct += pred.eq(target).sum().item()
            total += target.size(0)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(target.cpu().numpy())

    accuracy = 100.0 * correct / total
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, output_dict=True)

    return all_preds, all_labels, accuracy, cm, report


# 手写数字识别应用
class HandwritingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("高级手写数字识别系统")
        self.root.geometry("1600x1000")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = ImprovedCNN(activation='relu').to(self.device)
        self.load_model()

        self.train_loader = None
        self.test_loader = None
        self.train_dataset = None
        self.test_dataset = None
        self.history = None
        self.preds = None
        self.labels = None

        self.learning_rate = tk.DoubleVar(value=0.001)

        print(f"使用设备: {self.device}")
        print("模型结构:")
        print(self.model)

        try:
            test_input = torch.randn(1, 1, 28, 28).to(self.device)
            with torch.no_grad():
                test_output = self.model(test_input)
            print(f"模型测试通过! 输出形状: {test_output.shape}")
        except Exception as e:
            print(f"模型初始化错误: {e}")
            messagebox.showerror("模型错误", f"模型初始化失败:\n{str(e)}")
            import traceback
            error_details = traceback.format_exc()
            print(error_details)
            messagebox.showerror("详细错误", error_details)

        self.main_frame = ttk.Frame(root, padding=10)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        self.create_control_bar()
        self.create_canvas_area()
        self.create_chart_area()

        self.is_training = False
        self.status_var = tk.StringVar(value="系统就绪")
        self.status_label = ttk.Label(self.main_frame, textvariable=self.status_var, anchor=tk.W)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X, pady=5)

        self.error_log = tk.Text(self.main_frame, height=8, bg='black', fg='white')
        self.error_log.pack(side=tk.BOTTOM, fill=tk.X)
        self.error_log.insert(tk.END, "错误日志:\n")
        self.error_log.config(state=tk.DISABLED)

    def log_error(self, message):
        self.error_log.config(state=tk.NORMAL)
        self.error_log.insert(tk.END, message + "\n")
        self.error_log.see(tk.END)
        self.error_log.config(state=tk.DISABLED)

    def update_lr_label(self, value):
        self.lr_value_label.config(text=f"{float(value):.4f}")

    def create_control_bar(self):
        control_frame = ttk.Frame(self.main_frame)
        control_frame.pack(side=tk.TOP, fill=tk.X, pady=5)

        ttk.Label(control_frame, text="参数设置:").pack(side=tk.LEFT, padx=10)

        # Epoch滑块
        ttk.Label(control_frame, text="Epoch数").pack(side=tk.LEFT, padx=2)
        self.epoch_slider = ttk.Scale(
            control_frame, from_=1, to=100, orient=tk.HORIZONTAL,
            length=100, value=30
        )
        self.epoch_slider.pack(side=tk.LEFT, padx=5)

        # 学习率滑块
        ttk.Label(control_frame, text="学习率").pack(side=tk.LEFT, padx=2)
        self.lr_slider = tk.Scale(
            control_frame,
            from_=0.0001,
            to=0.01,
            orient=tk.HORIZONTAL,
            variable=self.learning_rate,
            command=self.update_lr_label,
            resolution=0.0001,
            length=200
        )
        self.lr_slider.pack(side=tk.LEFT, padx=5)
        self.lr_value_label = ttk.Label(control_frame, text=f"{self.learning_rate.get():.4f}")
        self.lr_value_label.pack(side=tk.LEFT, padx=2)

        # 批次大小滑块
        ttk.Label(control_frame, text="批次大小").pack(side=tk.LEFT, padx=2)
        self.batch_slider = ttk.Scale(
            control_frame, from_=32, to=256, orient=tk.HORIZONTAL,
            length=100, value=64
        )
        self.batch_slider.pack(side=tk.LEFT, padx=5)

        button_frame = ttk.Frame(control_frame)
        button_frame.pack(side=tk.RIGHT, padx=10)

        self.init_button = ttk.Button(button_frame, text="初始化数据", command=self.initialize_data)
        self.init_button.pack(side=tk.LEFT, padx=5)

        self.train_button = ttk.Button(button_frame, text="训练模型", command=self.train_model)
        self.train_button.pack(side=tk.LEFT, padx=5)

        self.eval_button = ttk.Button(button_frame, text="评估模型", command=self.evaluate_model)
        self.eval_button.pack(side=tk.LEFT, padx=5)

        self.exit_button = ttk.Button(button_frame, text="退出系统", command=self.root.destroy)
        self.exit_button.pack(side=tk.LEFT, padx=5)

    def create_canvas_area(self):
        left_frame = ttk.Frame(self.main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        ttk.Label(left_frame, text="手写输入区域", font=("Arial", 14, "bold")).pack(pady=5)

        self.canvas_width = 400
        self.canvas_height = 400
        self.canvas = tk.Canvas(
            left_frame,
            width=self.canvas_width,
            height=self.canvas_height,
            bg="white",
            highlightthickness=2,
            highlightbackground="#cccccc"
        )
        self.canvas.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.start_paint)

        button_frame = ttk.Frame(left_frame)
        button_frame.pack(padx=10, pady=10, fill=tk.X)

        self.clear_button = ttk.Button(button_frame, text="清除画布", command=self.clear_canvas)
        self.clear_button.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)

        self.recognize_button = ttk.Button(button_frame, text="识别数字", command=self.recognize_digit)
        self.recognize_button.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)

        self.upload_button = ttk.Button(button_frame, text="上传图片", command=self.upload_image)
        self.upload_button.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)

        result_frame = ttk.LabelFrame(left_frame, text="识别结果", padding=10)
        result_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

        self.prediction_var = tk.StringVar(value="预测数字: -")
        ttk.Label(result_frame, textvariable=self.prediction_var, font=("Arial", 24, "bold")).pack(pady=5)

        self.confidence_var = tk.StringVar(value="置信度: -")
        ttk.Label(result_frame, textvariable=self.confidence_var, font=("Arial", 16)).pack(pady=2)

        self.test_mnist_button = ttk.Button(left_frame, text="测试MNIST样本", command=self.test_with_mnist_sample)
        self.test_mnist_button.pack(padx=10, pady=5, fill=tk.X)

        preprocess_frame = ttk.LabelFrame(left_frame, text="预处理参数", padding=10)
        preprocess_frame.pack(padx=10, pady=10, fill=tk.X)

        ttk.Label(preprocess_frame, text="阈值偏移:").pack(side=tk.LEFT, padx=5)
        self.threshold_offset = tk.Scale(
            preprocess_frame, from_=-20, to=20, orient=tk.HORIZONTAL,
            length=100, resolution=1
        )
        self.threshold_offset.set(10)
        self.threshold_offset.pack(side=tk.LEFT, padx=5)

        ttk.Label(preprocess_frame, text="居中强度:").pack(side=tk.LEFT, padx=5)
        self.centering_strength = tk.Scale(
            preprocess_frame, from_=0.5, to=1.5, orient=tk.HORIZONTAL,
            length=100, resolution=0.1
        )
        self.centering_strength.set(1.0)
        self.centering_strength.pack(side=tk.LEFT, padx=5)

    def create_chart_area(self):
        right_frame = ttk.Frame(self.main_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        history_frame = ttk.LabelFrame(right_frame, text="训练历史", padding=10)
        history_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.history_fig = plt.figure(figsize=(8, 6))
        self.history_canvas = FigureCanvasTkAgg(self.history_fig, master=history_frame)
        self.history_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        prob_frame = ttk.LabelFrame(right_frame, text="识别分析", padding=10)
        prob_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.prob_fig = plt.figure(figsize=(8, 6))
        self.prob_canvas = FigureCanvasTkAgg(self.prob_fig, master=prob_frame)
        self.prob_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        hist_frame = ttk.LabelFrame(right_frame, text="灰度直方图", padding=10)
        hist_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.hist_fig = plt.figure(figsize=(8, 6))
        self.hist_canvas = FigureCanvasTkAgg(self.hist_fig, master=hist_frame)
        self.hist_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        feature_frame = ttk.LabelFrame(right_frame, text="特征可视化", padding=10)
        feature_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.feature_fig = plt.figure(figsize=(8, 6))
        self.feature_canvas = FigureCanvasTkAgg(self.feature_fig, master=feature_frame)
        self.feature_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def start_paint(self, event):
        self.last_x = event.x
        self.last_y = event.y

    def paint(self, event):
        if self.last_x and self.last_y:
            self.canvas.create_line((self.last_x, self.last_y, event.x, event.y),
                                    width=15, fill="black", capstyle=tk.ROUND, smooth=True)
            if not hasattr(self, 'draw'):
                self.image = Image.new("L", (self.canvas_width, self.canvas_height), 255)
                self.draw = ImageDraw.Draw(self.image)
            self.draw.line((self.last_x, self.last_y, event.x, event.y),
                           width=15, fill=0, joint="round")
        self.last_x = event.x
        self.last_y = event.y

    def clear_canvas(self):
        self.canvas.delete("all")
        if hasattr(self, 'draw'):
            self.image = Image.new("L", (self.canvas_width, self.canvas_height), 255)
            self.draw = ImageDraw.Draw(self.image)
        self.prediction_var.set("预测数字: -")
        self.confidence_var.set("置信度: -")
        self.update_probability_chart()
        self.update_histogram()
        self.update_feature_visualization()

    def update_history_chart(self):
        if not self.history:
            return

        self.history_fig.clear()
        ax1 = self.history_fig.add_subplot(211)
        line1, = ax1.plot(self.history['train_acc'], label='训练准确率')
        line2, = ax1.plot(self.history['test_acc'], label='测试准确率')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('准确率 (%)')
        ax1.set_title('训练与测试准确率曲线')
        ax1.legend()
        ax1.grid(True)

        ax2 = self.history_fig.add_subplot(212)
        line3, = ax2.plot(self.history['train_loss'], label='训练损失')
        line4, = ax2.plot(self.history['test_loss'], label='测试损失')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('损失')
        ax2.set_title('训练与测试损失曲线')
        ax2.legend()
        ax2.grid(True)

        self.history_fig.tight_layout()
        self.history_canvas.draw()

    def update_probability_chart(self):
        self.prob_fig.clear()
        ax1 = self.prob_fig.add_subplot(121)
        ax1.imshow(np.ones((28, 28)), cmap='gray')
        ax1.set_title("待识别图像")
        ax1.axis('off')

        ax2 = self.prob_fig.add_subplot(122)
        ax2.bar(range(10), np.zeros(10))
        ax2.set_xlabel('数字')
        ax2.set_ylabel('概率')
        ax2.set_title('分类概率分布')
        ax2.set_xticks(range(10))
        ax2.set_ylim(0, 1)

        self.prob_fig.tight_layout()
        self.prob_canvas.draw()

    def update_histogram(self):
        self.hist_fig.clear()
        self.hist_fig.add_subplot(111).bar(range(256), np.zeros(256))
        self.hist_fig.suptitle("灰度直方图")
        self.hist_canvas.draw()

    def update_feature_visualization(self):
        self.feature_fig.clear()
        self.feature_fig.add_subplot(111).text(
            0.5, 0.5, "请先识别数字以查看特征图",
            ha="center", va="center", fontsize=12
        )
        self.feature_canvas.draw()

    def visualize_features(self, features):
        self.feature_fig.clear()

        if not features or len(features) == 0:
            self.feature_fig.add_subplot(111).text(
                0.5, 0.5, "没有可用的特征图",
                ha="center", va="center", fontsize=12
            )
            self.feature_canvas.draw()
            return

        selected_indices = [0, len(features) // 2, -1]
        selected_features = [features[i] for i in selected_indices if i < len(features)]

        for i, feature_map in enumerate(selected_features):
            feature_map = feature_map.cpu().numpy()
            ax = self.feature_fig.add_subplot(1, len(selected_features), i + 1)
            ax.imshow(feature_map[0, 0], cmap='viridis')
            ax.set_title(f"特征层 {selected_indices[i] + 1}")
            ax.axis('off')

        self.feature_fig.tight_layout()
        self.feature_canvas.draw()

    def preprocess_image(self, img):
        img = img.resize((28, 28), Image.Resampling.LANCZOS)

        if img.size != (28, 28):
            img = img.resize((28, 28), Image.Resampling.LANCZOS)
            print(f"警告：图像尺寸调整失败，强制调整为28x28")

        img_array = np.array(img).astype(np.float32)

        from skimage.filters import threshold_local
        block_size = min(28, max(3, img_array.shape[0] // 4))
        offset = self.threshold_offset.get()
        thresh = threshold_local(img_array, block_size=block_size, offset=offset)
        img_binary = (img_array < thresh).astype(np.float32)

        rows, cols = np.where(img_binary > 0)
        if len(rows) == 0 or len(cols) == 0:
            print("警告：预处理后未检测到数字，使用全黑图像")
            img_binary = np.zeros((28, 28), dtype=np.float32)
            rows, cols = np.where(img_binary > 0)

        min_row, max_row = max(0, min(rows)), min(27, max(rows))
        min_col, max_col = max(0, min(cols)), min(27, max(cols))

        center_row, center_col = (min_row + max_row) // 2, (min_col + max_col) // 2
        pad_row, pad_col = int(14 - center_row * self.centering_strength.get()), int(
            14 - center_col * self.centering_strength.get())

        centered_img = np.zeros((28, 28), dtype=np.float32)

        row_start, row_end = max(0, pad_row), min(28, pad_row + (max_row - min_row + 1))
        col_start, col_end = max(0, pad_col), min(28, pad_col + (max_col - min_col + 1))

        src_height = max_row - min_row + 1
        src_width = max_col - min_col + 1
        src_row_start, src_row_end = max(0, -pad_row), min(src_height, 28 - pad_row)
        src_col_start, src_col_end = max(0, -pad_col), min(src_width, 28 - pad_col)

        target_height = row_end - row_start
        target_width = col_end - col_start
        src_height = src_row_end - src_row_start
        src_width = src_col_end - src_col_start

        if src_height > target_height:
            src_row_end = src_row_start + target_height
        elif src_height < target_height:
            row_end = row_start + src_height

        if src_width > target_width:
            src_col_end = src_col_start + target_width
        elif src_width < target_width:
            col_end = col_start + src_width

        target_height = row_end - row_start
        target_width = col_end - col_start
        src_height = src_row_end - src_row_start
        src_width = src_col_end - src_col_start

        if target_height <= 0 or target_width <= 0:
            print("警告：目标区域尺寸无效，使用全黑图像")
            return torch.zeros((1, 1, 28, 28), device=self.device), centered_img

        img_slice = img_binary[min_row + src_row_start:min_row + src_row_end,
                    min_col + src_col_start:min_col + src_col_end]

        if img_slice.size == 0:
            print("警告：提取的图像切片为空，使用全黑图像")
            return torch.zeros((1, 1, 28, 28), device=self.device), centered_img

        centered_img[row_start:row_end, col_start:col_end] = img_slice

        normalize = transforms.Normalize(mean=[0.1307], std=[0.3081])
        img_tensor = torch.tensor(centered_img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        img_tensor = normalize(img_tensor)
        img_tensor = img_tensor.to(self.device)

        print(
            f"预处理后图像: 均值={np.mean(centered_img):.4f}, 标准差={np.std(centered_img):.4f}")
        print(f"Tensor形状: {img_tensor.shape}")

        return img_tensor, centered_img

    def load_model(self, model_path='best_model.pth'):
        try:
            print(f"尝试加载模型: {model_path}")
            if os.path.exists(model_path):
                state_dict = torch.load(model_path, map_location=self.device)

                model_dict = self.model.state_dict()
                pretrained_dict = {k: v for k, v in state_dict.items() if
                                   k in model_dict and v.shape == model_dict[k].shape}

                if 'conv1.weight' in state_dict and state_dict['conv1.weight'].shape != model_dict[
                    'conv1.weight'].shape:
                    pretrained_dict['conv1.weight'] = state_dict['conv1.weight'][:model_dict['conv1.weight'].shape[0]]
                    print(f"警告: conv1.weight 维度不匹配，已加载前{model_dict['conv1.weight'].shape[0]}个通道")

                loaded_keys = set(pretrained_dict.keys())
                missing_keys = set(model_dict.keys()) - loaded_keys
                if missing_keys:
                    print(f"警告: 以下参数未加载: {missing_keys}")

                model_dict.update(pretrained_dict)
                self.model.load_state_dict(model_dict, strict=False)
                print(f"成功加载模型到设备: {self.device}")
            else:
                print("未找到预训练模型，使用随机初始化模型")
        except Exception as e:
            print(f"加载模型时出错: {e}")
            print("使用随机初始化的模型继续...")

    def recognize_digit(self):
        if not hasattr(self, 'draw'):
            messagebox.showinfo("提示", "请先在画布上绘制数字")
            return

        try:
            img_tensor, img_array = self.preprocess_image(self.image)
            print(f"Input shape: {img_tensor.shape}")

            self.prob_fig.clear()
            ax1 = self.prob_fig.add_subplot(121)
            ax1.imshow(img_array, cmap='gray')
            ax1.set_title("预处理后的图像")
            ax1.axis('off')

            with torch.no_grad():
                self.model.eval()
                output = self.model(img_tensor)
                probs = F.softmax(output, dim=1)[0].cpu().numpy()
                predicted = np.argmax(probs)
                confidence = probs[predicted] * 100

            print(f"预测结果: 数字={predicted}, 置信度={confidence:.2f}%")
            print(f"概率分布: {probs}")

            self.prediction_var.set(f"预测数字: {predicted}")
            self.confidence_var.set(f"置信度: {confidence:.2f}%")

            ax2 = self.prob_fig.add_subplot(122)
            ax2.bar(range(10), probs, color='skyblue')
            ax2.set_xlabel('数字')
            ax2.set_ylabel('概率')
            ax2.set_title('分类概率分布')
            ax2.set_xticks(range(10))
            ax2.set_ylim(0, 1)

            self.hist_fig.clear()
            hist, bins = np.histogram(img_array.flatten(), bins=256, range=[-3, 3])
            self.hist_fig.add_subplot(111).bar(bins[:-1], hist, width=6 / 256)
            self.hist_fig.suptitle("灰度直方图")
            self.hist_canvas.draw()

            self.visualize_features(self.model.features)

            self.prob_fig.tight_layout()
            self.prob_canvas.draw()

        except Exception as e:
            error_msg = f"识别过程中出错: {str(e)}"
            messagebox.showerror("错误", error_msg)
            self.log_error(error_msg)
            import traceback
            self.log_error(traceback.format_exc())

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("图像文件", "*.png *.jpg *.jpeg *.bmp")]
        )
        if not file_path:
            return

        try:
            img = Image.open(file_path).convert("L")
            self.canvas.delete("all")

            img = img.resize((self.canvas_width, self.canvas_height), Image.Resampling.LANCZOS)
            img_array = np.array(img)
            photo = ImageTk.PhotoImage(img)

            self.canvas.image = photo
            self.canvas.create_image(0, 0, anchor=tk.NW, image=photo)

            self.image = img
            self.draw = ImageDraw.Draw(self.image)

            self.recognize_digit()

        except Exception as e:
            error_msg = f"处理图片时出错: {str(e)}"
            messagebox.showerror("错误", error_msg)
            self.log_error(error_msg)
            import traceback
            self.log_error(traceback.format_exc())

    def initialize_data(self):
        self.status_var.set("正在加载数据...")
        print("开始加载MNIST数据集...")
        try:
            batch_size = int(self.batch_slider.get())
            self.train_loader, self.test_loader, self.train_dataset, self.test_dataset = load_datasets(
                batch_size=batch_size)
            print(f"训练集大小: {len(self.train_loader.dataset)}, 测试集大小: {len(self.test_loader.dataset)}")
            self.status_var.set(
                f"数据加载完成: 训练样本={len(self.train_loader.dataset)}, 测试样本={len(self.test_loader.dataset)}")
            messagebox.showinfo("成功", "数据初始化完成")
        except Exception as e:
            error_msg = f"数据加载失败: {str(e)}"
            self.status_var.set("数据加载失败")
            messagebox.showerror("错误", error_msg)
            self.log_error(error_msg)
            import traceback
            self.log_error(traceback.format_exc())

    def train_model(self):
        if not self.train_loader:
            messagebox.showinfo("提示", "请先初始化数据")
            return

        if self.is_training:
            messagebox.showinfo("提示", "模型正在训练中...")
            return

        epochs = int(self.epoch_slider.get())
        lr = self.learning_rate.get()

        if lr <= 0 or lr > 1:
            messagebox.showerror("参数错误", "学习率应在0.0001-0.1之间")
            return

        if os.path.exists('best_model.pth'):
            os.remove('best_model.pth')

        self.status_var.set(f"开始训练模型 (Epoch={epochs}, LR={lr})...")
        self.train_button.config(state=tk.DISABLED)
        self.is_training = True

        threading.Thread(
            target=self.train_model_thread,
            args=(epochs, lr),
            daemon=True
        ).start()

    def train_model_thread(self, epochs, lr):
        try:
            self.history = train_model(
                self.model, self.train_loader, self.test_loader,
                epochs=epochs, lr=lr, device=self.device
            )

            self.root.after(0, lambda: self.update_history_chart())
            max_acc = max(self.history['test_acc']) if self.history else 0
            self.root.after(0, lambda: self.status_var.set(
                f"模型训练完成，最高测试准确率: {max_acc:.2f}%"))
            self.root.after(0, lambda: self.train_button.config(state=tk.NORMAL))
            self.is_training = False
            self.load_model()

        except Exception as e:
            error_msg = f"训练出错: {str(e)}"
            self.root.after(0, lambda: self.status_var.set(error_msg))
            self.root.after(0, lambda: self.train_button.config(state=tk.NORMAL))
            self.is_training = False
            messagebox.showerror("错误", error_msg)
            self.log_error(error_msg)
            import traceback
            self.log_error(traceback.format_exc())

    def evaluate_model(self):
        if not self.train_loader:
            messagebox.showinfo("提示", "请先初始化数据")
            return

        self.status_var.set("正在评估模型...")
        self.eval_button.config(state=tk.DISABLED)

        threading.Thread(
            target=self.evaluate_model_thread,
            daemon=True
        ).start()

    def evaluate_model_thread(self):
        try:
            self.model.eval()
            self.preds, self.labels, accuracy, cm, report = evaluate_model(
                self.model, self.test_loader, device=self.device
            )

            self.root.after(0, lambda: self.status_var.set(f"模型评估完成，测试准确率: {accuracy:.2f}%"))
            self.root.after(0, lambda: self.show_confusion_matrix(cm, accuracy))
            self.root.after(0, lambda: self.eval_button.config(state=tk.NORMAL))

        except Exception as e:
            error_msg = f"评估出错: {str(e)}"
            self.root.after(0, lambda: self.status_var.set(error_msg))
            self.root.after(0, lambda: self.eval_button.config(state=tk.NORMAL))
            messagebox.showerror("错误", error_msg)
            self.log_error(error_msg)
            import traceback
            self.log_error(traceback.format_exc())

    def show_confusion_matrix(self, cm, accuracy):
        self.prob_fig.clear()
        ax = self.prob_fig.add_subplot(111)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_xlabel('预测标签')
        ax.set_ylabel('真实标签')
        ax.set_title(f'混淆矩阵 (准确率: {accuracy:.2f}%，测试样本数: {len(self.labels)})')
        ax.set_xticks(range(10))
        ax.set_xticklabels(range(10))
        ax.set_yticks(range(10))
        ax.set_yticklabels(range(10))
        self.prob_canvas.draw()

    def test_with_mnist_sample(self):
        if not hasattr(self, 'test_dataset') or not self.test_dataset:
            messagebox.showinfo("提示", "请先初始化数据")
            return

        idx = np.random.randint(0, len(self.test_dataset))
        img, label = self.test_dataset[idx]

        self.canvas.delete("all")
        img_display = img[0].cpu().numpy() * 0.3081 + 0.1307
        img_display = (img_display * 255).astype(np.uint8)
        img_display = Image.fromarray(img_display).resize((self.canvas_width, self.canvas_height))
        photo = ImageTk.PhotoImage(img_display)
        self.canvas.image = photo
        self.canvas.create_image(0, 0, anchor=tk.NW, image=photo)

        self.image = img_display.convert("L")
        self.draw = ImageDraw.Draw(self.image)

        self.recognize_digit()

        self.root.after(0, lambda: messagebox.showinfo("测试样本",
                                                       f"真实标签: {label}，测试集大小: {len(self.test_dataset)}"))


# 主函数
if __name__ == "__main__":
    try:
        torch.autograd.set_detect_anomaly(True)
        root = tk.Tk()
        app = HandwritingApp(root)
        root.mainloop()
    except Exception as e:
        print(f"程序异常退出: {str(e)}")
        import traceback

        traceback.print_exc()