# config.py
import os

# 路径配置
DATA_ROOT = "./data"
PROCESSED_DATA_ROOT = "./processed_data"
OUTPUT_DIR = "./outputs"

# 视频与音频参数
FPS = 25              # 视频帧率
SAMPLE_RATE = 16000   # 音频采样率
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS  # 每帧对应的音频采样点数 (640)

# 人脸处理参数
FACE_CROP_SCALE = 1.5  # 人脸框扩展倍数
TARGET_FACE_SIZE = (224, 224)  # 统一裁剪尺寸

# 模型与训练参数
CONTEXT_WINDOW = 5     # 上下文窗口大小 (t-2, t-1, t, t+1, t+2)
BATCH_SIZE = 16
NUM_WORKERS = 4        # DataLoader 并发读取数