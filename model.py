import torch
import torch.nn as nn
import torch.nn.functional as F

# --- 1. 视觉前端 (Visual Frontend) ---
# 负责从裁剪好的人脸序列中提取特征
class VisualFrontend(nn.Module):
    def __init__(self):
        super(VisualFrontend, self).__init__()
        # 使用简单的卷积层模拟 ResNet-18 的前几层
        # 输入: (Batch, Time, Channel, Height, Width) -> e.g., (B, 5, 3, 224, 224)
        self.frontend3D = nn.Sequential(
            nn.Conv3d(3, 64, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )
        
        # 残差块简化版 (实际项目中建议直接调用 torchvision.models.resnet18)
        self.layer1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        # 全局平均池化 + 全连接，输出固定维度的视觉 Embedding
        self.output_layer = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 256) 
        )

    def forward(self, x):
        # x shape: [B, T, C, H, W]
        B, T, C, H, W = x.size()
        
        # 将 Batch 和 Time 维度合并处理，因为 3D CNN 需要时间维度
        x = x.transpose(1, 2).contiguous() # [B, C, T, H, W]
        x = self.frontend3D(x)
        
        # 此时 x shape: [B, 64, T', H', W']
        # 为了简化演示，这里假设经过处理后 T' 仍保留，我们将 T' 视为新的时间步
        # 实际 TalkNet 会把 T 维度展平处理或者用 2D CNN 逐帧处理
        
        # 简化逻辑：把剩下的维度看作 [B*T, C, H, W] 进行 2D 卷积
        _, C_new, T_new, H_new, W_new = x.size()
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(B * T_new, C_new, H_new, W_new)
        
        x = self.layer1(x)
        x = self.output_layer(x) # [B*T_new, 256]
        
        # 恢复时间维度
        x = x.view(B, T_new, -1) # [B, T_new, 256]
        return x


# --- 2. 音频编码器 (Audio Encoder) ---
# 负责从 Log-Mel Spectrogram 中提取特征
class AudioEncoder(nn.Module):
    def __init__(self):
        super(AudioEncoder, self).__init__()
        # 使用一维卷积处理频谱图
        # 输入通常是 (Batch, 1, Frequency, Time)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 96, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3)),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 2))
        )
        
        # 时序建模 (LSTM)
        self.lstm = nn.LSTM(input_size=96, hidden_size=256, num_layers=2, batch_first=True, bidirectional=True)
        
        # 最终映射层
        self.fc = nn.Linear(512, 256) # 双向 LSTM 所以是 256*2

    def forward(self, x):
        # x shape: [B, 1, Freq, Time]
        x = self.cnn(x) # [B, 96, Freq', Time']
        
        # 调整维度以适应 LSTM: [B, Time', Features]
        B, C, F, T = x.size()
        x = x.mean(dim=2) # 对频率维度做平均池化，简化为 [B, C, T]
        x = x.transpose(1, 2).contiguous() # [B, T, C]
        
        out, _ = self.lstm(x) # [B, T, 512]
        out = self.fc(out)    # [B, T, 256]
        return out


# --- 3. TalkNet 主模型 (Cross-Modal Fusion) ---
class TalkNet(nn.Module): # 原来是 TalkNetModel
    def __init__(self):
        super(TalkNetModel, self).__init__()
        self.visual_frontend = VisualFrontend()
        self.audio_encoder = AudioEncoder()
        
        # 自注意力机制 (Self-Attention)，用于对齐不同长度的特征或增强上下文
        self.sa = nn.MultiheadAttention(embed_dim=256, num_heads=4, batch_first=True)
        
        # 分类头：判断是否说话 (Speaking / Not Speaking)
        # 输入是 视觉特征 和 音频特征 的拼接或交互结果
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1) # 输出一个 Logit
        )

    def forward(self, visual_input, audio_input):
        """
        visual_input: [B, T, C, H, W] (例如 5 帧人脸)
        audio_input:  [B, 1, Freq, Time] (对应的音频片段)
        """
        # 1. 提取特征
        v_feat = self.visual_frontend(visual_input) # [B, T_v, 256]
        a_feat = self.audio_encoder(audio_input)      # [B, T_a, 256]
        
        # 注意：这里假设 T_v 和 T_a 经过处理后维度一致，如果不一致需要插值对齐
        
        # 2. 跨模态融合 (这里简化为相加后过分类器，TalkNet原文用的是 Attention)
        # 简单做法：Element-wise Addition
        if v_feat.shape[1] != a_feat.shape[1]:
             # 实际工程中需要做时间对齐，这里假设已对齐
             pass 
        
        fused_feat = v_feat + a_feat # [B, T, 256]
        
        # 3. 时序平滑/注意力 (可选)
        fused_feat, _ = self.sa(fused_feat, fused_feat, fused_feat)
        
        # 4. 分类 (取时间维度的平均值作为这一段的预测)
        avg_feat = fused_feat.mean(dim=1) # [B, 256]
        logit = self.classifier(avg_feat) # [B, 1]
        
        return logit

# --- 测试代码 ---
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TalkNetModel().to(device)
    
    # 模拟输入数据
    # Batch=2, Time=5帧, Channels=3, Size=224x224
    dummy_visual = torch.randn(2, 5, 3, 224, 224).to(device)
    # Batch=2, Channel=1, Freq=80, Time=200 (对应约0.2秒音频)
    dummy_audio = torch.randn(2, 1, 80, 200).to(device)
    
    output = model(dummy_visual, dummy_audio)
    print(f"Output Shape: {output.shape}") # 应该是 [2, 1]
    print("Model structure test passed!")