import os
import json
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Tuple
import torch
from sam2.build_sam import build_sam2_video_predictor
import cv2
from PIL import Image

app = FastAPI(title="数据标注后端服务")

# 允许跨域请求
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局状态管理
class AppState:
    def __init__(self):
        self.connected = False
        self.model_loaded = False
        self.current_folder = ""
        self.current_image_index = 0
        self.images = []
        self.predictor = None
        self.inference_state = None
        self.masks = {}  # 存储每个图像的掩码结果
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
    def update_connection_status(self, status: bool):
        self.connected = status
        
    def update_model_status(self, status: bool):
        self.model_loaded = status
        
    def set_current_folder(self, folder: str):
        self.current_folder = folder
        # 加载文件夹中的图像
        self.images = []
        if os.path.exists(folder):
            # 获取所有图像文件并按名称排序
            image_files = [f for f in os.listdir(folder) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
            image_files.sort()  # 确保按顺序处理
            self.images = [os.path.join(folder, f) for f in image_files]
        self.current_image_index = 0 if self.images else -1
        
    def get_current_image(self) -> Optional[str]:
        if 0 <= self.current_image_index < len(self.images):
            return self.images[self.current_image_index]
        return None
        
    def next_image(self) -> Optional[str]:
        if self.current_image_index < len(self.images) - 1:
            self.current_image_index += 1
            return self.get_current_image()
        return None
        
    def prev_image(self) -> Optional[str]:
        if self.current_image_index > 0:
            self.current_image_index -= 1
            return self.get_current_image()
        return None
        
    def load_model(self, checkpoint_path: str, config_path: str, image_folder_path: str) -> bool:
        try:
            self.predictor = build_sam2_video_predictor(
                config_path, 
                checkpoint_path, 
                device=self.device
            )
            # 初始化推理状态（如果提供了图像文件夹）
            if image_folder_path and os.path.exists(image_folder_path):
                self.inference_state = self.predictor.init_state(video_path=image_folder_path)
            else:
                self.inference_state = None
            self.update_model_status(True)
            return True
        except Exception as e:
            print(f"模型加载失败: {str(e)}")
            self.update_model_status(False)
            return False
            
    def run_inference(
        self, 
        points: np.ndarray, 
        labels: np.ndarray,
        # image_folder_path: str,
        image_path: str,
        ann_obj_id: int,
        ann_frame_idx: int
    ) -> Tuple[np.ndarray, List[int]]:
        """执行推理并返回结果"""
        if not self.model_loaded or self.predictor is None:
            raise Exception("模型未加载")
            
        # # 初始化推理状态（如果尚未初始化）
        # if self.inference_state is None:
        #     print(f"初始化推理状态")
        #     self.inference_state = self.predictor.init_state(video_path=image_folder_path)
        
        # 执行推理
        _, out_obj_ids, out_mask_logits = self.predictor.add_new_points_or_box(
            inference_state=self.inference_state,
            frame_idx=ann_frame_idx,
            obj_id=ann_obj_id,
            points=points,
            labels=labels,
        )
        
        # 处理输出
        masks = []
        for i, obj_id in enumerate(out_obj_ids):
            mask = (out_mask_logits[i] > 0.0).cpu().numpy()
            masks.append(mask)
            # 检查生成的mask中是否有True值
            true_count = mask.sum()
            total_count = mask.size
            print(f"mask {i} (obj_id {obj_id}) 中True值数量: {true_count}/{total_count} ({true_count/total_count*100:.2f}%)")
        
        # 保存结果
        self.masks[image_path] = (out_mask_logits, out_obj_ids)

        return out_mask_logits, out_obj_ids

# 初始化应用状态
app_state = AppState()

# WebSocket连接管理
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        app_state.update_connection_status(True)
        await self.broadcast_status()

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
        if not self.active_connections:
            app_state.update_connection_status(False)
        
    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            await connection.send_json(message)
    
    async def broadcast_status(self):
        status = {
            "type": "status",
            "connected": app_state.connected,
            "model_loaded": app_state.model_loaded,
            "current_folder": app_state.current_folder,
            "image_count": len(app_state.images),
            "current_image_index": app_state.current_image_index
        }
        await self.broadcast(status)

manager = ConnectionManager()

# 数据模型
class AnnotationObject(BaseModel):
    """单个标注对象的数据结构"""
    class_: str = Field(alias="class")  # 映射前端"class"字段（避免关键字冲突）
    ann_obj_id: int
    ann_frame_idx: int
    points: List[List[float]]  # 前端points格式：[[x1,y1], [x2,y2]]
    labels: List[int]  # 前端labels格式：[label1, label2]

class PointsRequest(BaseModel):
    """接收前端标注数据的请求模型"""
    image_path: str
    annotations: Dict[str, AnnotationObject]  # 前端最外层字典
    categories: Dict[int, Dict[str, str]]

class FolderRequest(BaseModel):
    folder_path: str

class ModelRequest(BaseModel):
    checkpoint_path: str
    config_path: str

class BatchProcessRequest(BaseModel):
    """批量处理请求模型"""
    folder_path: str
    annotations: Dict[str, AnnotationObject]
    categories: Dict[int, Dict[str, str]]

# 辅助函数：在图像上绘制掩码
def show_mask_img(mask, image, obj_id, random_color=False):
    """在图像上绘制掩码"""
    # 确保掩码是二维数组
    if len(mask.shape) > 2:
        mask = np.squeeze(mask, axis=0)
        
    # 获取图像通道数
    num_channels = 3 if len(image.shape) == 3 and image.shape[2] == 3 else 1
    
    # 生成颜色
    if random_color:
        # 为RGB图像生成3通道颜色，为灰度图生成1通道颜色
        color = np.random.random(num_channels) if num_channels > 1 else np.random.random(1)
    else:
        # 为不同的obj_id使用固定颜色
        np.random.seed(obj_id)
        color = np.random.random(num_channels) if num_channels > 1 else np.random.random(1)
    
    # 创建掩码图像
    h, w = mask.shape
    if num_channels > 1:
        # 为RGB图像创建3通道掩码
        mask_image = np.zeros((h, w, num_channels), dtype=np.uint8)
        for c in range(num_channels):
            mask_image[:, :, c] = (mask * color[c] * 255).astype(np.uint8)
    else:
        # 为灰度图创建1通道掩码
        mask_image = (mask * color[0] * 255).astype(np.uint8)
    
    # 确保两个图像具有相同的尺寸和通道数
    if mask_image.shape != image.shape:
        # 调整掩码图像尺寸以匹配原始图像
        mask_image = cv2.resize(mask_image, (image.shape[1], image.shape[0]))
        
        # 如果通道数不匹配，转换为相同的通道数
        if len(mask_image.shape) == 3 and len(image.shape) == 2:
            mask_image = cv2.cvtColor(mask_image, cv2.COLOR_BGR2GRAY)
        elif len(mask_image.shape) == 2 and len(image.shape) == 3:
            mask_image = cv2.cvtColor(mask_image, cv2.COLOR_GRAY2BGR)
    
    # 叠加掩码到原始图像
    try:
        image = cv2.addWeighted(image, 0.7, mask_image, 0.3, 0)
    except Exception as e:
        print(f"叠加掩码错误: {str(e)}")
        print(f"图像形状: {image.shape}, 掩码形状: {mask_image.shape}")
        
    return image

# API路由
@app.get("/api/folders")
async def get_folders(path: str = ""):
    """获取指定路径下的文件夹列表"""
    base_path = path if path else os.getcwd()
    if not os.path.exists(base_path):
        raise HTTPException(status_code=404, detail="路径不存在")
    
    folders = []
    for item in os.listdir(base_path):
        item_path = os.path.join(base_path, item)
        if os.path.isdir(item_path):
            folders.append({
                "name": item,
                "path": item_path
            })
    return {"folders": folders, "current_path": base_path}

@app.post("/api/select-folder")
async def select_folder(request: FolderRequest):
    """选择要标注的文件夹"""
    app_state.set_current_folder(request.folder_path)
    await manager.broadcast_status()
    return {
        "success": True,
        "image_count": len(app_state.images),
        "first_image": app_state.get_current_image()
    }

@app.get("/api/model-files")
async def get_model_files(path: str = ""):
    """获取模型文件和配置文件"""
    base_path = path if path else os.getcwd()
    if not os.path.exists(base_path):
        raise HTTPException(status_code=404, detail="路径不存在")
    
    checkpoints = []
    configs = []
    for item in os.listdir(base_path):
        item_path = os.path.join(base_path, item)
        if os.path.isfile(item_path):
            if item.endswith(".pt"):
                checkpoints.append({
                    "name": item,
                    "path": item_path
                })
            elif item.endswith(".yaml") or item.endswith(".yml"):
                configs.append({
                    "name": item,
                    "path": item_path
                })
    
    # 检查子文件夹
    for item in os.listdir(base_path):
        item_path = os.path.join(base_path, item)
        if os.path.isdir(item_path):
            sub_files = await get_model_files(item_path)
            checkpoints.extend(sub_files["checkpoints"])
            configs.extend(sub_files["configs"])
    
    return {
        "checkpoints": checkpoints,
        "configs": configs,
        "current_path": base_path
    }

@app.post("/api/load-model")
async def load_model(request: ModelRequest):
    """加载模型"""
    success = app_state.load_model(request.checkpoint_path, request.config_path, app_state.current_folder)
    print("模型初始化")
    await manager.broadcast_status()
    return {"success": success, "model_loaded": app_state.model_loaded}

@app.get("/api/image/next")
async def next_image():
    """获取下一张图片"""
    image_path = app_state.next_image()
    await manager.broadcast_status()
    return {"image_path": image_path, "index": app_state.current_image_index}

@app.get("/api/image/prev")
async def prev_image():
    """获取上一张图片"""
    image_path = app_state.prev_image()
    await manager.broadcast_status()
    return {"image_path": image_path, "index": app_state.current_image_index}

@app.get("/images")
async def get_image(path: str):
    """提供图像文件访问"""
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="图像不存在")
    return FileResponse(path)

@app.post("/api/process-points")
async def process_points(request: PointsRequest):
    """处理标注点并执行推理"""
    try:
        results = []
        image_path = request.image_path
        image_folder_path = app_state.current_folder
        
        # 遍历所有标注对象
        for ann_key, ann_obj in request.annotations.items():
            # 转换点和标签为numpy格式
            points_np = np.array(ann_obj.points, dtype=np.float32)
            labels_np = np.array(ann_obj.labels, dtype=np.int32)
            
            # 打印调试信息
            print(f"\n标注对象 {ann_key} 信息:")
            print(f"class_: {ann_obj.class_}")
            print(f"ann_obj_id: {ann_obj.ann_obj_id}")
            print(f"ann_frame_idx: {ann_obj.ann_frame_idx}")
            print(f"points: {ann_obj.points}")
            print(f"labels: {ann_obj.labels}")
            print(f"folder: {app_state.current_folder}")
            
            # 执行推理
            out_mask_logits, obj_ids = app_state.run_inference(
                points=points_np,
                labels=labels_np,
                # image_folder_path=image_folder_path,
                image_path=image_path,
                ann_obj_id=ann_obj.ann_obj_id,
                ann_frame_idx=ann_obj.ann_frame_idx
            )
            
            # 转换掩码为可序列化格式
            masks = []
            masks_serializable = []
            if out_mask_logits is not None and len(out_mask_logits) > 0:
                for i in range(len(out_mask_logits)):
                    # 确保我们处理的是正确形状的掩码
                    print(f"out_mask_logits[{i}]形状: {out_mask_logits[i].shape}")
                    
                    # 转换为numpy数组并应用阈值
                    mask = (out_mask_logits[i] > 0.0).cpu().numpy()
                    masks.append(mask)
                    
                    # 在转换前统计True值数量
                    numpy_true_count = int(mask.sum())
                    numpy_total_count = mask.size
                    print(f"转换前 (numpy数组) - 掩码{i}: True值数量 = {numpy_true_count}, 总元素数量 = {numpy_total_count}")
                    
                    # 修复：正确处理多维数组的转换
                    mask_list = []
                    # 检查mask的维度
                    if len(mask.shape) == 3:
                        # 可能是 [1, height, width] 形状，需要squeeze掉第一个维度
                        squeezed_mask = np.squeeze(mask, axis=0)
                        mask_list = squeezed_mask.tolist()
                    else:
                        mask_list = mask.tolist()
                    
                    masks_serializable.append(mask_list)
                    
                    # 在转换后统计True值数量
                    list_true_count = 0
                    list_total_count = 0
                    for row in mask_list:
                        for val in row:
                            list_total_count += 1
                            if val:
                                list_true_count += 1
                    print(f"转换后 (Python列表) - 掩码{i}: True值数量 = {list_true_count}, 总元素数量 = {list_total_count}")
            else:
                masks_serializable = []
                print("警告: out_mask_logits为None或为空")
            
            # 收集结果
            results.append({
                "class": ann_obj.class_,
                "ann_obj_id": ann_obj.ann_obj_id,
                "masks": masks_serializable,
                "obj_ids": obj_ids
            })

        return {
            "success": True,
            "results": results
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

# 修改 server.py 中的 batch_process 函数
@app.post("/api/batch-process")
async def batch_process(request: BatchProcessRequest):
    """批量处理整个文件夹的图像（增强日志版）"""
    try:
        print(f"\n=== 开始批量处理 ===")
        print(f"目标文件夹: {request.folder_path}")
        video_segments = {}
        try:
            # 检查推理状态是否存在
            if app_state.inference_state is None:
                print(f"初始化推理状态")
                app_state.inference_state = app_state.predictor.init_state(video_path=request.folder_path)
            
            # 确保模型和输入数据使用一致的数据类型
            # 统一使用Float32精度以避免数据类型不匹配问题
            print(f"统一使用标准Float32精度")
            app_state.predictor = app_state.predictor.to(dtype=torch.float32)
            
            print(f"开始批量推理...")
            # 使用predictor.propagate_in_video处理整个视频
            for out_frame_idx, out_obj_ids, out_mask_logits in app_state.predictor.propagate_in_video(app_state.inference_state):
                # 处理掩码结果
                video_segments[out_frame_idx] = {
                    out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                    for i, out_obj_id in enumerate(out_obj_ids)
                }
                
                # 打印进度
                if out_frame_idx % 10 == 0:
                    print(f"已处理 {out_frame_idx} 帧")
        except Exception as e:
            raise Exception(f"批量推理失败: {str(e)}（可能是模型与图像尺寸不兼容）")
        
        if not video_segments:
            raise Exception("推理无结果（未生成任何掩码，可能是标注点无效）")
        print(f"推理完成 - 生成掩码帧数: {len(video_segments)}")
        
        # 6. 生成视频（处理路径与权限问题）
        vis_frame_stride = 1
        output_dir = os.path.join(request.folder_path, "output")
        try:
            os.makedirs(output_dir, exist_ok=True)  # 确保输出目录存在
        except Exception as e:
            raise Exception(f"创建输出目录失败: {str(e)}（可能是权限不足）")
        
        output_video_path = os.path.join(output_dir, "auto_annotation.mp4")
        frames = []
        
        # 获取图像文件列表
        frame_names = []
        for file in os.listdir(request.folder_path):
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                frame_names.append(file)
        frame_names.sort()  # 按文件名排序
        
        # 7. 处理每帧图像（添加日志与异常捕获）
        for out_frame_idx in range(0, len(frame_names), vis_frame_stride):
            if out_frame_idx not in video_segments:
                print(f"跳过帧 {out_frame_idx}（无推理结果）")
                continue
            
            img_path = os.path.join(request.folder_path, frame_names[out_frame_idx])
            if not os.path.exists(img_path):
                print(f"跳过不存在的图像: {img_path}")
                continue
            
            # 读取图像
            try:
                image = np.array(Image.open(img_path))
            except Exception as e:
                raise Exception(f"读取图像失败（{img_path}）: {str(e)}（可能是图像损坏）")
            
            # 叠加掩码
            current_image = image.copy()
            for out_obj_id, out_mask in video_segments[out_frame_idx].items():
                current_image = show_mask_img(
                    mask=out_mask,
                    image=current_image,
                    obj_id=out_obj_id,
                    random_color=False
                )
            
            # 添加帧索引文字
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(
                current_image,
                f"frame {out_frame_idx}",
                (10, 30),
                font, 1,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )
            
            # 转换颜色格式并添加到帧列表
            frame_bgr = cv2.cvtColor(current_image, cv2.COLOR_RGB2BGR)
            frames.append(frame_bgr)
        
        # 8. 生成视频文件（验证帧数据）
        if not frames:
            raise Exception("无有效帧数据（无法生成视频，可能是所有图像处理失败）")
        
        try:
            height, width, layers = frames[0].shape
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = 5
            video = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
            
            for i, frame in enumerate(frames):
                video.write(frame)
                if (i + 1) % 10 == 0:
                    print(f"写入视频进度: {i + 1}/{len(frames)} 帧")
            
            video.release()
            cv2.destroyAllWindows()
        except Exception as e:
            raise Exception(f"生成视频失败: {str(e)}（可能是OpenCV未安装或路径无写入权限）")
        
        print(f"批量处理完成 - 视频保存路径: {output_video_path}")
        return {
            "success": True,
            "video_path": output_video_path,
            "processed_frames": len(frames)
        }
    
    except Exception as e:
        # 捕获所有异常并返回详细原因
        error_msg = str(e)
        print(f"批量处理失败: {error_msg}")  # 后端控制台打印错误
        return {
            "success": False,
            "error": error_msg  # 将具体错误返回给前端
        }

# WebSocket路由
@app.websocket("/ws/status")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            # 保持连接
            data = await websocket.receive_text()
            # 可以处理来自前端的消息
    except WebSocketDisconnect:
        manager.disconnect(websocket)
        await manager.broadcast_status()
    except Exception as e:
        print(f"WebSocket错误: {str(e)}")
        manager.disconnect(websocket)
        await manager.broadcast_status()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)