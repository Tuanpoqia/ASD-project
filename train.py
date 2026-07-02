import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# 导入自定义模块
from model import TalkNet
from dataset import ActiveSpeakerDataset
from config import BATCH_SIZE, NUM_WORKERS, OUTPUT_DIR

# 定义标签映射 (根据你的任务调整)
LABEL_MAP = {0: "nonspeech", 1: "dler"}

def save_results(predictions, output_path="result.json"):
    """
    将预测结果转换为比赛/评测要求的二级列表格式并保存
    Args:
        predictions: List[List[int]] - 模型的原始预测索引
        output_path: str - 保存路径
    """
    formatted_results = []
    for pred_seq in predictions:
        # 将数字索引转换为字符串标签
        label_seq = [LABEL_MAP.get(idx, "unknown") for idx in pred_seq]
        formatted_results.append(label_seq)
    
    with open(output_path, "w", encoding='utf-8') as f:
        json.dump(formatted_results, f, ensure_ascii=False)
    print(f"结果已保存至: {output_path}")

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """执行一个 Epoch 的训练"""
    model.train()
    running_loss = 0.0
    
    pbar = tqdm(dataloader, desc="Training", leave=False)
    for visuals, audios, labels in pbar:
        visuals = visuals.to(device)
        audios = audios.to(device)
        labels = labels.to(device)
        
        # 前向传播
        outputs = model(visuals, audios)
        loss = criterion(outputs.squeeze(), labels)
        
        # 反向传播与优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
    return running_loss / len(dataloader)

@torch.no_grad()
def validate(model, dataloader, criterion, device):
    """执行验证并收集预测结果"""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(dataloader, desc="Validating", leave=False)
    for visuals, audios, labels in pbar:
        visuals = visuals.to(device)
        audios = audios.to(device)
        labels = labels.to(device)
        
        outputs = model(visuals, audios)
        loss = criterion(outputs.squeeze(), labels)
        
        running_loss += loss.item()
        
        # 收集预测结果 (二分类通常用 sigmoid + 0.5 阈值)
        preds = (torch.sigmoid(outputs.squeeze()) > 0.5).int().cpu().tolist()
        all_preds.extend(preds if isinstance(preds[0], list) else [preds])
        all_labels.extend(labels.cpu().tolist())
        
    avg_loss = running_loss / len(dataloader)
    return avg_loss, all_preds

def main():
    # 1. 配置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 2. 准备数据
    # 注意：这里假设你的数据集已经按照之前的指导整理好了
    train_dataset = ActiveSpeakerDataset(data_root="./data/train")
    val_dataset = ActiveSpeakerDataset(data_root="./data/val") # 如果没有验证集，可注释掉
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    
    # 3. 初始化模型、损失函数、优化器
    model = TalkNet().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    # 4. 训练循环
    num_epochs = 10
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        print(f"\nEpoch [{epoch+1}/{num_epochs}]")
        
        # 训练
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Train Loss: {train_loss:.4f}")
        
        # 验证
        val_loss, val_preds = validate(model, val_loader, criterion, device)
        print(f"Val Loss: {val_loss:.4f}")
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pth"))
            print(">>> 保存了最佳模型权重")
            
            # 每次发现更好的模型时，自动更新 result.json
            save_results(val_preds, output_path=os.path.join(OUTPUT_DIR, "result.json"))

if __name__ == "__main__":
    main()