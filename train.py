import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import os
from tqdm import tqdm
from model import WindPredictionModel, WindLoss
from utils import WindDataset, save_train_history, calculate_metrics

# 训练配置
TRAIN_CONFIG = {
    "BATCH_SIZE": 4,
    "EPOCHS": 30,
    "LEARNING_RATE": 0.0003,
    "PATIENCE": 5,
    "DEVICE": torch.device("cuda" if torch.cuda.is_available() else "cpu")
}


def train_model():
    # 创建数据加载器
    train_dataset = WindDataset(TRAIN_CONFIG["DATA_PATH"], train=True)
    val_dataset = WindDataset(TRAIN_CONFIG["DATA_PATH"], train=False)

    train_loader = DataLoader(
        train_dataset, batch_size=TRAIN_CONFIG["BATCH_SIZE"],
        shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=TRAIN_CONFIG["BATCH_SIZE"],
        shuffle=False, num_workers=4, pin_memory=True
    )

    # 初始化模型、损失函数、优化器
    model = WindPredictionModel(input_channels=12, output_len=6).to(TRAIN_CONFIG["DEVICE"])
    criterion = WindLoss()
    optimizer = optim.Adam(model.parameters(), lr=TRAIN_CONFIG["LEARNING_RATE"], weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5, verbose=True)

    # 训练历史记录
    train_history = {
        "epoch": [], "train_loss": [], "val_loss": [],
        "wind_rmse": [], "wind_mae": [], "dir_mae": []
    }

    early_stop_counter = 0
    best_val_loss = float("inf")

    # 训练循环
    for epoch in range(TRAIN_CONFIG["EPOCHS"]):
        model.train()
        train_total_loss = 0.0

        # 训练阶段
        for batch_idx, (x, y) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch + 1}/{TRAIN_CONFIG['EPOCHS']}")):
            x, y = x.to(TRAIN_CONFIG["DEVICE"]), y.to(TRAIN_CONFIG["DEVICE"])

            # 前向传播
            pred = model(x)
            total_loss, _, _ = criterion(pred, y)

            # 反向传播
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_total_loss += total_loss.item() * x.size(0)

        # 验证阶段
        model.eval()
        val_total_loss = 0.0
        val_metrics = {"wind_rmse": [], "wind_mae": [], "dir_mae": []}

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(TRAIN_CONFIG["DEVICE"]), y.to(TRAIN_CONFIG["DEVICE"])
                pred = model(x)

                # 计算损失
                total_loss, _, _ = criterion(pred, y)
                val_total_loss += total_loss.item() * x.size(0)

                # 计算指标
                metrics = calculate_metrics(pred, y)
                for key, val in metrics.items():
                    val_metrics[key].append(val)

        # 平均损失和指标
        train_avg_loss = train_total_loss / len(train_dataset)
        val_avg_loss = val_total_loss / len(val_dataset)
        avg_metrics = {key: sum(val) / len(val) for key, val in val_metrics.items()}

        # 记录历史
        train_history["epoch"].append(epoch + 1)
        train_history["train_loss"].append(train_avg_loss)
        train_history["val_loss"].append(val_avg_loss)
        train_history["wind_rmse"].append(avg_metrics["wind_rmse"])
        train_history["wind_mae"].append(avg_metrics["wind_mae"])
        train_history["dir_mae"].append(avg_metrics["dir_mae"])

        # 打印日志
        print(f"\nEpoch {epoch + 1} | 训练损失: {train_avg_loss:.4f} | 验证损失: {val_avg_loss:.4f}")
        print(
            f"风速RMSE: {avg_metrics['wind_rmse']:.2f} | 风速MAE: {avg_metrics['wind_mae']:.2f} | 风向MAE: {avg_metrics['dir_mae']:.1f}°")

        # 学习率调度
        scheduler.step(val_avg_loss)

        # 早停机制
        if val_avg_loss < best_val_loss:
            best_val_loss = val_avg_loss
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            if early_stop_counter >= TRAIN_CONFIG["PATIENCE"]:
                print(f"早停触发（连续{TRAIN_CONFIG['PATIENCE']}轮验证损失未下降）")
                break

    # 保存训练历史
    save_train_history(train_history)
    print("训练完成！")


if __name__ == "__main__":
    train_model()