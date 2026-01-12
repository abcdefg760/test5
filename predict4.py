import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
import cv2
import torch.optim as optim
from tqdm import tqdm
import warnings
import random

warnings.filterwarnings('ignore')

# ==================== 全局配置 ====================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PRINT_SEPARATOR = "=" * 70
VERBOSE = True

# ==================== DRIVE Patches配置（核心修改） ====================
SLICE_SIZE = 32  # 小尺寸patch（适配9500个/张的提取需求）
PATCHES_PER_IMAGE = 9500  # 每张图像提取9500个patches
TRAIN_SPLIT_RATIO = 0.9  # 训练集占90%
SEED = 42  # 固定种子保证可复现


# ==================== 早停类（不变） ====================
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_model_state = None

    def __call__(self, val_score, model):
        if self.best_score is None:
            self.best_score = val_score
            self.best_model_state = model.state_dict()
        elif val_score > self.best_score + self.min_delta:
            self.best_score = val_score
            self.best_model_state = model.state_dict()
            self.counter = 0
        else:
            self.counter += 1
            print_info(f"早停计数: {self.counter}/{self.patience} | 最佳Val Dice: {self.best_score:.4f}", "WARNING")
            if self.counter >= self.patience:
                self.early_stop = True
                print_info(f"触发早停！停止训练 | 最佳Val Dice: {self.best_score:.4f}", "INFO")
                if self.restore_best_weights:
                    model.load_state_dict(self.best_model_state)
                    print_info("已恢复最佳模型权重", "SUCCESS")


# ==================== 工具函数（不变） ====================
def print_info(msg, level="INFO"):
    if not VERBOSE:
        return
    level_map = {
        "INFO": "ℹ️",
        "SUCCESS": "✅",
        "WARNING": "⚠️",
        "ERROR": "❌",
        "STEP": "🔹"
    }
    prefix = level_map.get(level, "ℹ️")
    print(f"{prefix} {msg}")


# ==================== 预处理核心函数（不变） ====================
def clahe_enhance(image_np, clip_limit=2.0, grid_size=(8, 8)):
    if len(image_np.shape) == 2:
        gray = image_np
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        enhanced_gray = clahe.apply(gray)
        return enhanced_gray
    elif len(image_np.shape) == 3 and image_np.shape[2] == 3:
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        enhanced_gray = clahe.apply(gray)
        enhanced_rgb = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)
        return enhanced_rgb
    else:
        return image_np


def gamma_correction(image_np, gamma=1.2):
    image_normalized = image_np / 255.0
    corrected = np.power(image_normalized, gamma)
    corrected = (corrected * 255).astype(np.uint8)
    return corrected


# ==================== 随机Patches提取函数（核心修改） ====================
def extract_random_patches(image_np, label_np, num_patches=PATCHES_PER_IMAGE, patch_size=SLICE_SIZE):
    """
    从单张图像中提取指定数量的随机patches（允许重叠）
    :param image_np: 原始图像 (H, W, C)
    :param label_np: 原始标签 (H, W)
    :param num_patches: 提取的patches数量
    :param patch_size: patch尺寸
    :return: (patches_images, patches_labels) 列表形式
    """
    h, w = image_np.shape[:2]
    patches_images = []
    patches_labels = []

    # 预先生成所有随机坐标（保证效率）
    start_h_list = [random.randint(0, h - patch_size) for _ in range(num_patches)]
    start_w_list = [random.randint(0, w - patch_size) for _ in range(num_patches)]

    for i in range(num_patches):
        start_h = start_h_list[i]
        start_w = start_w_list[i]

        # 提取image patch
        img_patch = image_np[start_h:start_h + patch_size, start_w:start_w + patch_size, ...]
        # 提取label patch
        lbl_patch = label_np[start_h:start_h + patch_size, start_w:start_w + patch_size]

        patches_images.append(img_patch)
        patches_labels.append(lbl_patch)

    return patches_images, patches_labels


# ==================== DRIVE Patches数据集（核心重写） ====================
class DRIVEPatchesDataset(Dataset):
    def __init__(self, image_dir, label_dir, patch_size=SLICE_SIZE, num_patches_per_img=PATCHES_PER_IMAGE):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.patch_size = patch_size
        self.num_patches_per_img = num_patches_per_img

        # 筛选图像文件（DRIVE训练集共20张）
        self.image_files = [
            file for file in sorted(os.listdir(image_dir))
            if file.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]
        assert len(self.image_files) == 20, f"DRIVE训练集应包含20张图像，当前找到{len(self.image_files)}张"

        # 预生成所有patches（一次性提取，避免训练时重复计算）
        print_info("开始预提取所有patches（每张图像9500个）...", "STEP")
        self.all_patches_images = []
        self.all_patches_labels = []

        for img_name in tqdm(self.image_files, desc="提取Patches", ncols=80):
            # 读取图像
            img_path = os.path.join(self.image_dir, img_name)
            image = Image.open(img_path).convert('RGB')
            image = image.resize((512, 512), Image.BILINEAR)  # DRIVE原始584×565→512×512
            image_np = np.array(image)

            # 读取标签
            lbl_name = img_name.replace('_training.tif', '_manual1.gif')  # DRIVE标签命名规则
            lbl_path = os.path.join(self.label_dir, lbl_name)
            if os.path.exists(lbl_path):
                label = Image.open(lbl_path).convert('L')
                label = label.resize((512, 512), Image.NEAREST)
                label_np = np.array(label)
            else:
                raise FileNotFoundError(f"标签文件不存在: {lbl_path}")

            # 预处理（先增强，再提patch）
            image_np = clahe_enhance(image_np)
            image_np = gamma_correction(image_np, 1.2)
            label_np = (label_np > 128).astype(np.float32)  # 二值化

            # 提取patches
            img_patches, lbl_patches = extract_random_patches(
                image_np, label_np, num_patches=self.num_patches_per_img, patch_size=self.patch_size
            )

            # 添加到全局列表
            self.all_patches_images.extend(img_patches)
            self.all_patches_labels.extend(lbl_patches)

        # 验证总数（20×9500=190000）
        total_patches = len(self.all_patches_images)
        assert total_patches == 20 * self.num_patches_per_img, \
            f"Patches总数错误，预期190000，实际{total_patches}"
        print_info(f"Patches提取完成 | 总数: {total_patches:,} (20×{self.num_patches_per_img})", "SUCCESS")

    def __len__(self):
        return len(self.all_patches_images)

    def __getitem__(self, idx):
        # 获取单个patch
        img_patch = self.all_patches_images[idx]
        lbl_patch = self.all_patches_labels[idx]

        # 转换为tensor并标准化
        image_tensor = transforms.ToTensor()(img_patch)
        image_tensor = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )(image_tensor)

        label_tensor = torch.from_numpy(lbl_patch).unsqueeze(0)  # (1, H, W)

        return image_tensor, label_tensor


# ==================== 测试集数据集（无patches，完整图像） ====================
class DRIVETestDataset(Dataset):
    def __init__(self, image_dir, image_size=512):
        self.image_dir = image_dir
        self.image_size = image_size
        self.image_files = [
            file for file in sorted(os.listdir(image_dir))
            if file.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]

        print_info(f"测试集加载完成 | 共{len(self.image_files)}张图像", "INFO")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)

        # 读取并预处理完整图像
        image = Image.open(img_path).convert('RGB')
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        image_np = np.array(image)

        image_np = clahe_enhance(image_np)
        image_np = gamma_correction(image_np, 1.2)

        image_tensor = transforms.ToTensor()(image_np)
        image_tensor = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )(image_tensor)

        return image_tensor, img_name


# ==================== UNet模型（适配小patch尺寸） ====================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_rate=0.2):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_rate=0.2):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, dropout_rate)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True, dropout_rate=0.2):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, dropout_rate)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels, dropout_rate)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=1, bilinear=True, dropout_rate=0.2):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        # 适配32×32 patch的轻量版UNet
        self.inc = DoubleConv(n_channels, 32, dropout_rate=0.1)  # 减少初始通道数
        self.down1 = Down(32, 64, dropout_rate=0.15)
        self.down2 = Down(64, 128, dropout_rate=0.2)
        factor = 2 if bilinear else 1
        self.down3 = Down(128, 256 // factor, dropout_rate=0.25)

        self.up1 = Up(256, 128 // factor, bilinear, dropout_rate=0.25)
        self.up2 = Up(128, 64 // factor, bilinear, dropout_rate=0.2)
        self.up3 = Up(64, 32, bilinear, dropout_rate=0.15)

        self.outc = nn.Conv2d(32, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)

        logits = self.outc(x)
        return torch.sigmoid(logits)


# ==================== 损失函数和评价指标（不变） ====================
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):
        predictions = predictions.view(-1)
        targets = targets.view(-1)
        intersection = (predictions * targets).sum()
        dice = (2. * intersection + self.smooth) / (predictions.sum() + targets.sum() + self.smooth)
        return 1 - dice


def calculate_dice_coefficient(predictions, targets, smooth=1e-6):
    preds_binary = (predictions > 0.5).float()
    preds_flat = preds_binary.view(-1)
    targets_flat = targets.view(-1)
    intersection = (preds_flat * targets_flat).sum()
    union = preds_flat.sum() + targets_flat.sum()
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice.item()


# ==================== 训练函数（适配patches数据集） ====================
def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_dice = 0.0

    pbar = tqdm(train_loader, desc="训练中", leave=False, ncols=80)
    for images, masks in pbar:  # 无img_name，简化
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        dice = calculate_dice_coefficient(outputs, masks)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_dice += dice

        pbar.set_postfix({"loss": f"{loss.item():.4f}", "dice": f"{dice:.4f}"})

    pbar.close()
    avg_loss = total_loss / len(train_loader)
    avg_dice = total_dice / len(train_loader)
    return avg_loss, avg_dice


def validate_epoch(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_dice = 0.0

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="验证中", leave=False, ncols=80)
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)
            dice = calculate_dice_coefficient(outputs, masks)

            total_loss += loss.item()
            total_dice += dice
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "dice": f"{dice:.4f}"})

    pbar.close()
    avg_loss = total_loss / len(val_loader)
    avg_dice = total_dice / len(val_loader)
    return avg_loss, avg_dice


def train_model(model, train_loader, val_loader, num_epochs=50, learning_rate=1e-4, patience=15):
    print_info("开始训练模型（DRIVE Patches数据集+早停）", "STEP")
    print_info(f"训练轮数: {num_epochs} | 初始学习率: {learning_rate}", "INFO")
    print_info(f"早停配置：耐心值={patience} | 最小提升阈值=0.0001", "INFO")
    print_info(f"Patches配置：尺寸={SLICE_SIZE}×{SLICE_SIZE} | 总数=190000 (训练171000/验证19000)", "INFO")

    criterion = DiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'max', patience=5, factor=0.5, verbose=False
    )

    early_stopping = EarlyStopping(patience=patience, min_delta=0.0001, restore_best_weights=True)

    history = {
        "train_loss": [], "val_loss": [],
        "train_dice": [], "val_dice": []
    }

    best_val_dice = 0.0
    best_epoch = 0

    for epoch in range(num_epochs):
        if epoch % 10 == 0:
            print(PRINT_SEPARATOR)
        print(f"\n【Epoch {epoch + 1}/{num_epochs}】")

        train_loss, train_dice = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_dice = validate_epoch(model, val_loader, criterion, DEVICE)

        scheduler.step(val_dice)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_dice"].append(train_dice)
        history["val_dice"].append(val_dice)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"训练损失: {train_loss:.4f} | 训练Dice: {train_dice:.4f}")
        print(f"验证损失: {val_loss:.4f} | 验证Dice: {val_dice:.4f} (最佳: {best_val_dice:.4f})")
        print(f"当前学习率: {current_lr:.6f}")

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_epoch = epoch + 1
            torch.save({
                'epoch': best_epoch,
                'model_state_dict': model.state_dict(),
                'best_val_dice': best_val_dice,
                'optimizer_state_dict': optimizer.state_dict(),
            }, 'best_model_by_dice.pth')
            print_info(f"更新最佳模型 | Epoch: {best_epoch} | Best Val Dice: {best_val_dice:.4f}", "SUCCESS")
        else:
            print_info(f"未更新最佳模型 | 当前Val Dice: {val_dice:.4f} < 历史最佳: {best_val_dice:.4f}", "INFO")

        early_stopping(val_dice, model)
        if early_stopping.early_stop:
            best_val_dice = early_stopping.best_score
            best_epoch = epoch + 1 - early_stopping.counter
            break

    if best_epoch > 0:
        checkpoint = torch.load('best_model_by_dice.pth')
        model.load_state_dict(checkpoint['model_state_dict'])
        print(PRINT_SEPARATOR)
        print_info("训练完成！加载最佳模型", "SUCCESS")
        print_info(f"最佳Epoch: {best_epoch} | 最佳Val Dice: {best_val_dice:.4f}", "INFO")

    history_df = pd.DataFrame({
        'epoch': range(1, len(history["train_loss"]) + 1),
        'train_loss': history["train_loss"],
        'val_loss': history["val_loss"],
        'train_dice': history["train_dice"],
        'val_dice': history["val_dice"]
    })
    history_df.to_csv('training_history.csv', index=False)
    print_info(f"训练历史已保存到: training_history.csv", "SUCCESS")

    return model


# ==================== 预测函数（不变） ====================
def predict_test_set(model, test_loader, threshold=0.5):
    model.eval()
    predictions = {}

    print_info("开始预测测试集", "STEP")
    with torch.no_grad():
        pbar = tqdm(test_loader, desc="预测中", leave=False, ncols=80)
        for images, img_names in pbar:
            images = images.to(DEVICE)
            outputs = model(images)
            preds = (outputs > threshold).float()

            for i in range(len(img_names)):
                img_name = img_names[i]
                img_id = os.path.splitext(img_name)[0]
                pred_mask = preds[i, 0].cpu().numpy()
                pred_mask_resized = cv2.resize(pred_mask, (512, 512), interpolation=cv2.INTER_NEAREST)
                mask_uint8 = np.where(pred_mask_resized > 0.5, 255, 0).astype(np.uint8)
                predictions[img_id] = mask_uint8

    pbar.close()
    print_info(f"完成预测 | 共处理 {len(predictions)} 张图像", "SUCCESS")
    return predictions


def save_prediction_images(predictions, save_dir='image', img_format='png'):
    os.makedirs(save_dir, exist_ok=True)

    print_info(f"开始保存预测图像到: {os.path.abspath(save_dir)}", "STEP")
    pbar = tqdm(predictions.items(), desc="保存中", leave=False, ncols=80)
    for img_id, mask in pbar:
        save_path = os.path.join(save_dir, f"{img_id}.{img_format}")
        cv2.imwrite(save_path, mask)

    pbar.close()
    print_info(f"成功保存 {len(predictions)} 张预测图像", "SUCCESS")


# ==================== 主函数（核心修改：Patches划分） ====================
def main():
    print(PRINT_SEPARATOR)
    print_info("视网膜血管分割 - DRIVE数据集（190000 Patches+9:1划分）", "INFO")
    print_info(f"使用设备: {DEVICE}", "INFO")
    print(PRINT_SEPARATOR)

    # DRIVE路径配置
    config = {
        "train_image_dir": "C:/pythonproject/pythonProject4/segmentation/train/image",
        "train_label_dir": "C:/pythonproject/pythonProject4/segmentation/train/label",
        "test_image_dir": "C:/pythonproject/pythonProject4/segmentation/test/image",
        "prediction_dir": "C:/pythonproject/pythonProject4/segmentation/predict_mask2",
        "num_epochs": 50,  # Patches数量多，减少训练轮数
        "batch_size": 128,  # 小patch，增大batch_size
        "learning_rate": 1e-4,
        "early_stop_patience": 10
    }

    # 检查路径
    print_info("检查DRIVE数据路径", "STEP")
    paths_to_check = [
        (config["train_image_dir"], "训练图像"),
        (config["train_label_dir"], "训练标签"),
        (config["test_image_dir"], "测试图像")
    ]

    all_paths_exist = True
    for path, desc in paths_to_check:
        if os.path.exists(path):
            print_info(f"{desc}路径有效: {path}", "SUCCESS")
        else:
            print_info(f"{desc}路径不存在: {path}", "WARNING")
            all_paths_exist = False

    if not all_paths_exist:
        print_info("部分路径不存在，请检查DRIVE数据集路径配置！", "ERROR")
        return

    # 1. 加载并划分Patches数据集
    print(PRINT_SEPARATOR)
    print_info("第1步：加载DRIVE Patches数据集（190000个）", "STEP")

    # 加载完整Patches数据集
    full_dataset = DRIVEPatchesDataset(
        image_dir=config["train_image_dir"],
        label_dir=config["train_label_dir"]
    )

    # 按9:1划分训练/验证集（固定种子）
    total_size = len(full_dataset)
    train_size = int(TRAIN_SPLIT_RATIO * total_size)
    val_size = total_size - train_size

    # 生成固定索引（保证划分可复现）
    indices = np.arange(total_size)
    np.random.seed(SEED)
    np.random.shuffle(indices)

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    # 创建训练/验证子集
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    print_info(f"数据集划分完成 | 训练集: {len(train_dataset):,} (90%) | 验证集: {len(val_dataset):,} (10%)", "SUCCESS")
    print_info(f"训练集索引范围: 0-{train_size - 1} | 验证集索引范围: {train_size}-{total_size - 1}", "INFO")

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    # 2. 训练模型
    print(PRINT_SEPARATOR)
    print_info("第2步：训练UNet模型（适配32×32 Patches）", "STEP")

    model = UNet(n_channels=3, n_classes=1, bilinear=True, dropout_rate=0.2)
    model = model.to(DEVICE)
    model_params = sum(p.numel() for p in model.parameters())
    print_info(f"模型初始化完成 | 参数量: {model_params:,}", "INFO")

    model = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config["num_epochs"],
        learning_rate=config["learning_rate"],
        patience=config["early_stop_patience"]
    )

    # 3. 预测测试集
    print(PRINT_SEPARATOR)
    print_info("第3步：预测DRIVE测试集（完整图像）", "STEP")

    test_dataset = DRIVETestDataset(
        image_dir=config["test_image_dir"],
        image_size=512
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["batch_size"] // 2,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    predictions = predict_test_set(model, test_loader, threshold=0.5)

    # 4. 保存预测结果
    print(PRINT_SEPARATOR)
    print_info("第4步：保存预测结果", "STEP")
    save_prediction_images(predictions, save_dir=config["prediction_dir"], img_format='png')

    # 完成
    print(PRINT_SEPARATOR)
    print_info("DRIVE数据集训练+预测完成！", "SUCCESS")
    print_info(f"预测图像保存路径: {os.path.abspath(config['prediction_dir'])}", "INFO")
    print(PRINT_SEPARATOR)


if __name__ == "__main__":
    # 固定所有随机种子
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    # 执行主函数
    try:
        main()
    except Exception as e:
        print_info(f"执行出错: {str(e)}", "ERROR")
        print_info("请检查DRIVE路径配置和环境依赖", "WARNING")