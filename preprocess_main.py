# preprocess_main.py

from utils.dataset_utils import FriendsDatasetIndexer
from utils.face_processor import FaceCropper
from utils.audio_sync import AudioAligner
import os

def main():
    # 1. 初始化各个模块
    indexer = FriendsDatasetIndexer(root_dir="./data/train")
    cropper = FaceCropper(output_size=224, scale=1.5)
    aligner = AudioAligner(fps=25, sample_rate=16000)
    
    # 2. 获取所有任务列表
    tasks = indexer.get_all_tasks()
    
    print(f"找到 {len(tasks)} 个视频待处理...")

    # 3. 遍历处理
    for task in tasks:
        video_id = task['id']
        print(f"正在处理: {video_id}")
        
        # 创建输出文件夹
        out_dir = f"./processed_data/{video_id}"
        os.makedirs(out_dir, exist_ok=True)
        
        # 加载视频和音频 (这里可以用 cv2 和 librosa)
        # ... loading code ...
        
        # 加载标注
        labels = indexer.load_annotation(task['label'])
        
        # 逐帧处理
        for frame_idx, frame in enumerate(video_frames):
            # A. 处理视觉：裁剪该帧出现的所有人脸
            faces_in_frame = labels[frame_idx] # 获取该帧标注
            for person_id, bbox in faces_in_frame.items():
                face_img = cropper.crop_and_resize(frame, bbox)
                # 保存人脸图片: processed_data/vid_01/frame_005_person_A.npy
                save_path = f"{out_dir}/f{frame_idx}_{person_id}.npy"
                np.save(save_path, face_img)
            
            # B. 处理听觉：截取对应音频
            # 注意：音频通常是按“时间段”存的，而不是按“人”存的
            # 除非你做声源分离，否则通常保存一份该时间段的音频特征即可
            audio_seg = aligner.get_segment(full_audio, frame_idx)
            # 保存音频: processed_data/vid_01/audio_f005.npy
            
if __name__ == "__main__":
    main()