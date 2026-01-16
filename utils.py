import torch
import os
import pandas as pd
from torch.utils.data import Dataset


class WindDataset(Dataset):
    """风场预测数据集类"""

    def __init__(self, data_path, train=True, val_split=0.2):
        data = torch.load(data_path)
        self.samples = data["samples"]  # (N, 24, H, W, 12)
        self.labels = data["labels"]  # (N, 6, H, W, 2)
        self.norm_params = data["norm_params"]
        self.features = data["features"]

        # 调整维度为(B, T, C, H, W)
        self.samples = self.samples.permute(0, 1, 4, 2, 3)
        self.labels = self.labels.permute(0, 1, 4, 2, 3)

        # 划分训练/验证集
        split_idx = int((1 - val_split) * len(self.samples))
        if train:
            self.samples = self.samples[:split_idx]
            self.labels = self.labels[:split_idx]
        else:
            self.samples = self.samples[split_idx:]
            self.labels = self.labels[split_idx:]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx].float(), self.labels[idx].float()


def save_train_history(history, save_path="./train_history.csv"):
    """保存训练历史"""
    df = pd.DataFrame(history)
    df.to_csv(save_path, index=False)
    print(f"训练历史保存至：{save_path}")


def calculate_metrics(pred, target):
    """计算评估指标（RMSE、MAE）"""
    # 风速指标
    pred_wind = torch.sqrt(pred[:, :, 0] ** 2 + pred[:, :, 1] ** 2)
    target_wind = torch.sqrt(target[:, :, 0] ** 2 + target[:, :, 1] ** 2)

    wind_rmse = torch.sqrt(torch.mean((pred_wind - target_wind) ** 2))
    wind_mae = torch.mean(torch.abs(pred_wind - target_wind))

    # 风向指标
    pred_dir = torch.atan2(pred[:, :, 1], pred[:, :, 0])
    target_dir = torch.atan2(target[:, :, 1], target[:, :, 0])
    dir_diff = torch.abs(pred_dir - target_dir)
    dir_mae = torch.mean(torch.min(dir_diff, 2 * torch.pi - dir_diff)) * (180 / torch.pi)

    return {
        "wind_rmse": wind_rmse.item(),
        "wind_mae": wind_mae.item(),
        "dir_mae": dir_mae.item()
    }