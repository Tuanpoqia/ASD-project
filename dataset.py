# dataset.py
import torch
from torch.utils.data import Dataset
import librosa
import cv2
import numpy as np

from utils.dataset_utils import FriendsDatasetIndexer
from utils.face_processor import FaceCropper
from utils.audio_sync import AudioAligner

class ActiveSpeakerDataset(Dataset):
    def __init__(self, data_root):
        self.indexer = FriendsDatasetIndexer(data_root)
        self.tasks = self.indexer.get_all_tasks()
        self.cropper = FaceCropper()
        self.aligner = AudioAligner()
        
        # 将任务展开为 (video_id, frame_index, person_id, bbox, label) 的列表
        self.samples = []
        for task in self.tasks:
            labels = self.indexer.load_annotation(task['label'])
            for frame_idx, frame_data in enumerate(labels):
                for person_id, info in frame_data.items():
                    self.samples.append({
                        "task": task,
                        "frame_idx": frame_idx,
                        "person_id": person_id,
                        "bbox": info["bbox"],
                        "label": info["is_speaking"]  # 假设JSON中用 1/0 或 True/False 表示
                    })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        task = sample["task"]
        frame_idx = sample["frame_idx"]
        
        # 1. 读取视频并裁剪人脸 (使用上下文窗口)
        cap = cv2.VideoCapture(task["video"])
        visual_seq = []
        for offset in range(-2, 3):
            target_frame = frame_idx + offset
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, target_frame))
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(frame_rgb)
                face = self.cropper.crop_and_resize(pil_img, sample["bbox"])
            else:
                face = np.zeros((224, 224, 3), dtype=np.uint8)
            visual_seq.append(face)
        cap.release()
        
        # 2. 读取对应音频段
        audio_waveform, _ = librosa.load(task["audio"], sr=16000)
        audio_segment = self.aligner.get_audio_segment(audio_waveform, frame_idx)
        
        # 3. 转换为 Tensor
        # 视觉: (5, 3, 224, 224)
        visual_tensor = torch.from_numpy(np.stack(visual_seq)).permute(0, 3, 1, 2).float() / 255.0
        # 音频: (1, audio_len)
        audio_tensor = torch.from_numpy(audio_segment).unsqueeze(0).float()
        
        label = torch.tensor(sample["label"], dtype=torch.float32)
        
        return visual_tensor, audio_tensor, label