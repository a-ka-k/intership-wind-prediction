import torch
import torch.nn as nn
import torch.nn.functional as F

class LocalCNN(nn.Module):
    """局部特征提取CNN模块"""
    def __init__(self, input_channels=12, out_channels=32):
        super().__init__()
        self.channel_expand = nn.Conv2d(input_channels, 64, kernel_size=1)
        self.conv3x3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv1x1 = nn.Conv2d(64, 64, kernel_size=1)
        self.split_size = 32
        self.channel_compress = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.channel_expand(x)
        x = F.relu(self.conv3x3(x))
        x = F.relu(self.conv1x1(x))
        x1, x2 = torch.split(x, self.split_size, dim=1)
        x = torch.cat([x1 + x2, x1 * x2], dim=1)
        return self.channel_compress(x)

class GlobalSelfAttention(nn.Module):
    """全局自注意力模块（2头）"""
    def __init__(self, dim=32, num_heads=2):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.reduce_dim = nn.Conv2d(dim, dim, kernel_size=1)
        self.prior_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1)
        self.out_conv = nn.Conv2d(dim, dim, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.reduce_dim(x)
        prior_feat = F.relu(self.prior_conv(x))

        # 生成QKV
        qkv = self.qkv(x)
        q, k, v = torch.split(qkv, self.dim, dim=1)

        # 多头注意力计算
        q = q.view(B, self.num_heads, self.head_dim, H*W).transpose(-2, -1)
        k = k.view(B, self.num_heads, self.head_dim, H*W)
        v = v.view(B, self.num_heads, self.head_dim, H*W).transpose(-2, -1)

        attn = self.softmax(torch.matmul(q, k) / (self.head_dim ** 0.5))
        attn_out = torch.matmul(attn, v)
        attn_out = attn_out.transpose(-2, -1).contiguous().view(B, C, H, W)

        # 残差连接+先验融合
        global_feat = F.relu(self.out_conv(attn_out) + x + prior_feat)
        return global_feat

class SpatialFusion(nn.Module):
    """局部-全局特征融合模块"""
    def __init__(self, dim=32):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, local_feat, global_feat):
        return self.alpha * local_feat + (1 - self.alpha) * global_feat

class MultivarSpatialFusion(nn.Module):
    """多变量空间融合模块（适配地形与气象特征）"""
    def __init__(self, spatial_dim=32, wind_channels=2, other_channels=10, elevation_channels=3):
        super().__init__()
        self.spatial_attn = nn.Conv2d(spatial_dim, 1, kernel_size=3, padding=1)
        self.forget_gate = nn.Sequential(
            nn.Conv2d(spatial_dim + other_channels, spatial_dim, kernel_size=1),
            nn.Sigmoid()
        )
        self.memory_gate = nn.Sequential(
            nn.Conv2d(spatial_dim + other_channels, spatial_dim, kernel_size=1),
            nn.Tanh()
        )
        self.elevation_encoder = nn.Conv2d(elevation_channels, 8, kernel_size=1)
        self.output_conv = nn.Conv2d(spatial_dim + 8, spatial_dim, kernel_size=1)

    def forward(self, spatial_feat, wind_feat, other_feat, elevation_feat):
        # 空间注意力过滤
        attn = F.sigmoid(self.spatial_attn(spatial_feat))
        spatial_feat = spatial_feat * attn

        # 遗忘门+记忆门
        combined = torch.cat([spatial_feat, other_feat], dim=1)
        forget = self.forget_gate(combined)
        memory = self.memory_gate(combined)
        updated_feat = forget * spatial_feat + (1 - forget) * memory

        # 高程特征融合
        elev_feat = self.elevation_encoder(elevation_feat)
        final_feat = torch.cat([updated_feat, elev_feat], dim=1)
        return self.output_conv(final_feat)

class TemporalLSTM(nn.Module):
    """时间序列建模LSTM（含时间注意力）"""
    def __init__(self, input_dim=32, hidden_dim=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        self.temporal_attn = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x_flat = x.permute(0, 1, 3, 4, 2).reshape(B, T, H*W*C)

        # LSTM建模
        lstm_out, _ = self.lstm(x_flat)

        # 时间注意力加权
        attn_weights = F.softmax(self.temporal_attn(lstm_out), dim=1)
        temporal_feat = torch.sum(attn_weights * lstm_out, dim=1)
        return lstm_out, temporal_feat

class Decoder(nn.Module):
    """预测解码器"""
    def __init__(self, hidden_dim=64, output_len=6, wind_channels=2):
        super().__init__()
        self.output_len = output_len
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, output_len * hidden_dim)
        )
        self.spatial_reconstruct = nn.Sequential(
            nn.Conv2d(hidden_dim, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, wind_channels, kernel_size=1)
        )

    def forward(self, temporal_feat, H, W):
        B = temporal_feat.shape[0]
        future_feats = self.fc(temporal_feat).reshape(B, self.output_len, -1)

        pred_list = []
        for t in range(self.output_len):
            feat = future_feats[:, t, :].reshape(B, -1, 1, 1).repeat(1, 1, H, W)
            wind_pred = self.spatial_reconstruct(feat)
            pred_list.append(wind_pred)
        return torch.stack(pred_list, dim=1)

class WindLoss(nn.Module):
    """复合损失函数（风速MSE+风向损失+阵风因子损失）"""
    def __init__(self, wind_weight=1.0, direction_weight=0.3, gust_weight=0.2):
        super().__init__()
        self.mse = nn.MSELoss()
        self.wind_weight = wind_weight
        self.direction_weight = direction_weight
        self.gust_weight = gust_weight

    def forward(self, pred, target):
        # 风速损失
        pred_wind = torch.sqrt(pred[:, :, 0]**2 + pred[:, :, 1]**2)
        target_wind = torch.sqrt(target[:, :, 0]**2 + target[:, :, 1]**2)
        wind_loss = self.mse(pred_wind, target_wind)

        # 风向周期性损失
        pred_dir = torch.atan2(pred[:, :, 1], pred[:, :, 0])
        target_dir = torch.atan2(target[:, :, 1], target[:, :, 0])
        dir_diff = torch.abs(pred_dir - target_dir)
        dir_loss = self.mse(torch.min(dir_diff, 2*torch.pi - dir_diff), torch.zeros_like(dir_diff))

        # 阵风因子损失
        pred_gust = pred_wind.max(dim=1, keepdim=True)[0] / (pred_wind.mean(dim=1, keepdim=True) + 1e-6)
        target_gust = target_wind.max(dim=1, keepdim=True)[0] / (target_wind.mean(dim=1, keepdim=True) + 1e-6)
        gust_loss = self.mse(pred_gust, target_gust)

        total_loss = (self.wind_weight * wind_loss +
                     self.direction_weight * dir_loss +
                     self.gust_weight * gust_loss)
        return total_loss, wind_loss, dir_loss

class WindPredictionModel(nn.Module):
    """完整风场预测模型"""
    def __init__(self, input_channels=12, output_len=6):
        super().__init__()
        self.output_len = output_len

        # 空间编码模块
        self.local_cnn = LocalCNN(input_channels=input_channels)
        self.global_attn = GlobalSelfAttention(dim=32)
        self.spatial_fusion = SpatialFusion()

        # 多变量空间融合
        self.multivar_spatial = MultivarSpatialFusion(
            spatial_dim=32,
            wind_channels=2,
            other_channels=input_channels - 5,  # 排除风场+地形特征
            elevation_channels=3  # 高程、坡度、坡向
        )

        # 时间建模模块
        self.temporal_lstm = TemporalLSTM(input_dim=32, hidden_dim=64)

        # 解码器
        self.decoder = Decoder(hidden_dim=64, output_len=output_len)

    def forward(self, x):
        B, T, C, H, W = x.shape

        # 分离特征：风场(u/v)、其他气象特征、地形特征
        wind_feat = x[:, :, :2, :, :]  # (B, T, 2, H, W)
        other_feat = x[:, :, 2:9, :, :]  # (B, T, 7, H, W)
        terrain_feat = x[:, :, 9:12, :, :]  # (B, T, 3, H, W)

        # 逐时间步空间特征提取
        spatial_feats = []
        for t in range(T):
            # 局部+全局特征
            local_feat = self.local_cnn(x[:, t, :, :, :])
            global_feat = self.global_attn(local_feat)
            fused_spatial = self.spatial_fusion(local_feat, global_feat)

            # 多变量空间融合
            calibrated_spatial = self.multivar_spatial(
                fused_spatial,
                wind_feat[:, t, :, :, :],
                other_feat[:, t, :, :, :],
                terrain_feat[:, t, :, :, :]
            )
            spatial_feats.append(calibrated_spatial)

        spatial_feats = torch.stack(spatial_feats, dim=1)  # (B, T, 32, H, W)

        # 时间特征建模
        _, temporal_feat = self.temporal_lstm(spatial_feats)

        # 解码预测
        pred = self.decoder(temporal_feat, H, W)  # (B, 6, 2, H, W)
        return pred