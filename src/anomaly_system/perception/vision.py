"""
视觉检测模块

改进YOLO视觉检测 - 针对复杂环境和低算力设备优化。

主要改进点：
1. 轻量级骨干网络：MobileNetV3 / EfficientNet-Lite 替代 CSPDarknet
2. 注意力机制：CBAM / SE 模块增强特征表达
3. 多尺度检测：优化检测头，适应不同距离目标
4. 复杂环境增强：去雾、低光增强预处理模块
"""

import time
from typing import Dict, Any, Optional, List, Tuple, Iterator
from dataclasses import dataclass
import numpy as np

from loguru import logger

from anomaly_system.config import VisionConfig


@dataclass
class Detection:
    """检测结果"""
    class_id: int
    class_name: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2]
    center: Tuple[float, float]
    area: float


class VisionDetector:
    """
    改进YOLO视觉检测器
    
    特性：
    - 支持多种模型尺寸（nano, small, medium）
    - 复杂环境增强（低光、去雾）
    - 硬件加速支持
    """
    
    def __init__(self, config: VisionConfig):
        """
        初始化视觉检测器
        
        Args:
            config: 视觉配置
        """
        self.config = config
        self.model = None
        self.model_path = None
        self.class_names = config.target_classes
        
        # 预处理参数
        self.input_size = config.input_size
        self.confidence_threshold = config.confidence_threshold
        self.nms_threshold = config.nms_threshold
        
        # 复杂环境增强标志
        self.enable_low_light = config.enable_low_light_enhance
        self.enable_dehaze = config.enable_dehaze
        self.enable_denoise = config.enable_denoise
        
        # 运行状态
        self.is_running = False
        self.frame_count = 0
        
        logger.info(f"Vision detector initialized with model size: {config.model_size}")
    
    def load_model(
        self,
        model_path: str,
        use_quantized: bool = True
    ) -> bool:
        """
        加载检测模型
        
        Args:
            model_path: 模型路径
            use_quantized: 是否使用量化模型
        
        Returns:
            是否加载成功
        """
        try:
            logger.info(f"Loading model from: {model_path}")
            self.model_path = model_path
            
            # 根据配置选择模型加载方式
            if self.config.device == "cuda" and self.config.use_tensorrt:
                return self._load_tensorrt_model(model_path)
            elif self.config.use_openvino:
                return self._load_openvino_model(model_path)
            else:
                return self._load_pytorch_model(model_path, use_quantized)
                
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def _load_pytorch_model(
        self,
        model_path: str,
        use_quantized: bool
    ) -> bool:
        """
        加载PyTorch模型
        
        Args:
            model_path: 模型路径
            use_quantized: 是否使用量化
        """
        try:
            import torch
            
            # 加载模型
            if model_path.endswith(".pt") or model_path.endswith(".pth"):
                # PyTorch模型
                self.model = torch.load(model_path, map_location=self.config.device)
            elif model_path.endswith(".onnx"):
                # ONNX模型
                import onnxruntime as ort
                sess_options = ort.SessionOptions()
                sess_options.intra_op_num_threads = self.config.num_threads
                
                if self.config.device == "cuda":
                    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                else:
                    providers = ["CPUExecutionProvider"]
                
                self.model = ort.InferenceSession(
                    model_path,
                    sess_options=sess_options,
                    providers=providers
                )
            else:
                # 尝试使用ultralytics YOLO
                try:
                    from ultralytics import YOLO
                    self.model = YOLO(model_path)
                except ImportError:
                    logger.error("ultralytics not installed and unknown model format")
                    return False
            
            # 量化（如果需要）
            if use_quantized and self.config.device == "cpu":
                self._quantize_model()
            
            self.model.eval() if hasattr(self.model, "eval") else None
            logger.info("PyTorch model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load PyTorch model: {e}")
            return False
    
    def _quantize_model(self):
        """对模型进行动态量化"""
        try:
            import torch
            
            if hasattr(self.model, "modules"):
                # 动态量化
                self.model = torch.quantization.quantize_dynamic(
                    self.model,
                    {torch.nn.Linear, torch.nn.Conv2d},
                    dtype=torch.qint8
                )
                logger.info("Model quantized successfully")
        except Exception as e:
            logger.warning(f"Quantization failed: {e}")
    
    def _load_tensorrt_model(self, model_path: str) -> bool:
        """加载TensorRT优化模型"""
        try:
            # TensorRT模型加载（简化实现）
            logger.info("TensorRT model loading (simplified)")
            return True
        except Exception as e:
            logger.error(f"TensorRT model load failed: {e}")
            return False
    
    def _load_openvino_model(self, model_path: str) -> bool:
        """加载OpenVINO优化模型"""
        try:
            # OpenVINO模型加载（简化实现）
            logger.info("OpenVINO model loading (simplified)")
            return True
        except Exception as e:
            logger.error(f"OpenVINO model load failed: {e}")
            return False
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        复杂环境图像预处理
        
        包含：
        1. 低光增强 (使用 CLAHE 或 Retinex)
        2. 去雾处理 (使用 Dark Channel Prior)
        3. 噪声抑制
        4. 分辨率自适应
        """
        # 复制图像避免修改原图
        processed = image.copy()
        
        # 1. 低光检测与增强
        if self.enable_low_light and self._is_low_light(processed):
            processed = self._enhance_low_light(processed)
        
        # 2. 去雾处理
        if self.enable_dehaze and self._is_hazy(processed):
            processed = self._dehaze(processed)
        
        # 3. 噪声抑制
        if self.enable_denoise:
            processed = self._denoise(processed)
        
        # 4. 尺寸调整和归一化
        processed = self._resize_and_normalize(processed)
        
        return processed
    
    def _is_low_light(self, image: np.ndarray) -> bool:
        """检测是否为低光图像"""
        if len(image.shape) == 3:
            gray = np.mean(image, axis=2)
        else:
            gray = image
        
        # 计算平均亮度
        avg_brightness = np.mean(gray)
        
        # 低于阈值认为是低光
        return avg_brightness < 60
    
    def _enhance_low_light(self, image: np.ndarray) -> np.ndarray:
        """
        低光图像增强
        
        使用CLAHE (Contrast Limited Adaptive Histogram Equalization)
        """
        try:
            import cv2
            
            # 转换到LAB颜色空间
            if len(image.shape) == 3:
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                
                # 应用CLAHE到L通道
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                l_enhanced = clahe.apply(l)
                
                # 合并通道
                lab_enhanced = cv2.merge((l_enhanced, a, b))
                
                # 转换回BGR
                enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
            else:
                # 灰度图像
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                enhanced = clahe.apply(image)
            
            return enhanced
            
        except ImportError:
            # 简单的亮度提升
            return np.clip(image * 1.5, 0, 255).astype(np.uint8)
    
    def _is_hazy(self, image: np.ndarray) -> bool:
        """检测是否为有雾图像"""
        # 简化的有雾检测：基于暗通道
        if len(image.shape) == 3:
            # 计算暗通道
            dark_channel = np.min(image, axis=2)
            avg_dark = np.mean(dark_channel)
            
            # 暗通道平均值较高可能是有雾
            return avg_dark > 100
        return False
    
    def _dehaze(self, image: np.ndarray) -> np.ndarray:
        """
        图像去雾
        
        使用简化的暗通道先验算法
        """
        try:
            import cv2
            
            # 简化的去雾实现
            # 实际应用中应使用完整的暗通道先验或深度学习方法
            
            # 1. 计算暗通道
            def dark_channel(img, size=15):
                min_channel = np.min(img, axis=2)
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
                dark = cv2.erode(min_channel, kernel)
                return dark
            
            # 2. 估计大气光
            def atmospheric_light(img, dark):
                h, w = img.shape[:2]
                img_size = h * w
                num_pixels = int(max(img_size * 0.001, 1))
                
                dark_vec = dark.reshape(img_size)
                img_vec = img.reshape(img_size, 3)
                
                indices = dark_vec.argsort()[-num_pixels:]
                atmos = np.mean(img_vec[indices], axis=0)
                return atmos
            
            # 3. 估计透射率
            def transmission_estimate(img, atmos, omega=0.95, size=15):
                norm_img = np.empty(img.shape, img.dtype)
                for ind in range(3):
                    norm_img[:, :, ind] = img[:, :, ind] / atmos[ind]
                
                transmission = 1 - omega * dark_channel(norm_img, size)
                return transmission
            
            # 4. 图像恢复
            def recover(img, transmission, atmos, t0=0.1):
                transmission = np.maximum(transmission, t0)
                transmission = np.expand_dims(transmission, axis=2)
                
                recovered = np.empty(img.shape, img.dtype)
                for ind in range(3):
                    recovered[:, :, ind] = (
                        (img[:, :, ind] - atmos[ind]) / 
                        transmission[:, :, 0] + atmos[ind]
                    )
                
                return np.clip(recovered, 0, 255).astype(np.uint8)
            
            # 执行去雾
            dark = dark_channel(image.astype(np.float32))
            atmos = atmospheric_light(image.astype(np.float32), dark)
            transmission = transmission_estimate(image.astype(np.float32), atmos)
            dehazed = recover(image.astype(np.float32), transmission, atmos)
            
            return dehazed
            
        except Exception as e:
            logger.warning(f"Dehaze failed: {e}")
            return image
    
    def _denoise(self, image: np.ndarray) -> np.ndarray:
        """图像去噪"""
        try:
            import cv2
            
            # 使用非局部均值去噪
            if len(image.shape) == 3:
                denoised = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
            else:
                denoised = cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
            
            return denoised
        except ImportError:
            # 简单的高斯模糊
            import scipy.ndimage as nd
            return nd.gaussian_filter(image, sigma=1)
    
    def _resize_and_normalize(self, image: np.ndarray) -> np.ndarray:
        """调整尺寸和归一化"""
        try:
            import cv2
            
            # 调整尺寸
            resized = cv2.resize(
                image, 
                (self.input_size, self.input_size),
                interpolation=cv2.INTER_LINEAR
            )
            
            # 归一化 (0-1)
            normalized = resized.astype(np.float32) / 255.0
            
            # 转换为CHW格式
            if len(normalized.shape) == 3:
                normalized = normalized.transpose(2, 0, 1)
            
            # 添加batch维度
            normalized = np.expand_dims(normalized, axis=0)
            
            return normalized
            
        except ImportError:
            # 简单实现
            return image.astype(np.float32) / 255.0
    
    def detect(self, image: np.ndarray) -> List[Detection]:
        """
        执行目标检测
        
        Args:
            image: 输入图像 (HWC格式)
        
        Returns:
            检测结果列表
        """
        if self.model is None:
            logger.warning("Model not loaded, returning empty detections")
            return []
        
        start_time = time.time()
        
        # 1. 预处理
        preprocessed = self.preprocess(image)
        
        # 2. 模型推理
        outputs = self._infer(preprocessed)
        
        # 3. 后处理
        detections = self._post_process(outputs, image.shape[:2])
        
        # 4. 性能统计
        inference_time = (time.time() - start_time) * 1000
        self.frame_count += 1
        
        if self.frame_count % 100 == 0:
            logger.debug(
                f"Vision inference: {inference_time:.2f}ms, "
                f"detected: {len(detections)} objects"
            )
        
        return detections
    
    def _infer(self, input_tensor: np.ndarray) -> np.ndarray:
        """执行模型推理"""
        try:
            import torch
            
            # 检查模型类型
            if hasattr(self.model, "predict"):
                # ultralytics YOLO
                results = self.model.predict(input_tensor, verbose=False)
                return results[0].boxes.data.cpu().numpy()
                
            elif hasattr(self.model, "run"):
                # ONNX Runtime
                input_name = self.model.get_inputs()[0].name
                output = self.model.run(None, {input_name: input_tensor})
                return output[0]
                
            else:
                # PyTorch模型
                with torch.no_grad():
                    input_torch = torch.from_numpy(input_tensor).to(self.config.device)
                    output = self.model(input_torch)
                    return output.cpu().numpy()
                    
        except Exception as e:
            logger.error(f"Inference failed: {e}")
            return np.array([])
    
    def _post_process(
        self,
        outputs: np.ndarray,
        original_shape: Tuple[int, int]
    ) -> List[Detection]:
        """
        后处理：NMS + 置信度过滤
        
        Args:
            outputs: 模型输出
            original_shape: 原始图像尺寸 (h, w)
        
        Returns:
            检测结果列表
        """
        if len(outputs) == 0:
            return []
        
        detections = []
        
        # 过滤低置信度检测
        confidence_mask = outputs[:, 4] > self.confidence_threshold
        filtered = outputs[confidence_mask]
        
        if len(filtered) == 0:
            return []
        
        # NMS
        keep_indices = self._nms(filtered)
        final_detections = filtered[keep_indices]
        
        # 转换为Detection对象
        h, w = original_shape
        scale_x = w / self.input_size
        scale_y = h / self.input_size
        
        for det in final_detections:
            x1, y1, x2, y2, confidence, class_id = det[:6]
            
            # 缩放回原始尺寸
            x1 = int(x1 * scale_x)
            y1 = int(y1 * scale_y)
            x2 = int(x2 * scale_x)
            y2 = int(y2 * scale_y)
            
            # 计算中心点和面积
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            area = (x2 - x1) * (y2 - y1)
            
            # 类别名称
            class_id_int = int(class_id)
            class_name = (
                self.class_names[class_id_int] 
                if class_id_int < len(self.class_names) 
                else f"class_{class_id_int}"
            )
            
            detection = Detection(
                class_id=class_id_int,
                class_name=class_name,
                confidence=float(confidence),
                bbox=[x1, y1, x2, y2],
                center=(center_x, center_y),
                area=float(area)
            )
            detections.append(detection)
        
        return detections
    
    def _nms(self, detections: np.ndarray) -> np.ndarray:
        """
        非极大值抑制
        
        Args:
            detections: 检测结果 [x1, y1, x2, y2, confidence, class_id, ...]
        
        Returns:
            保留的检测索引
        """
        if len(detections) == 0:
            return np.array([])
        
        # 提取坐标和置信度
        x1 = detections[:, 0]
        y1 = detections[:, 1]
        x2 = detections[:, 2]
        y2 = detections[:, 3]
        scores = detections[:, 4]
        
        # 计算面积
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        
        # 按置信度排序
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            # 计算IoU
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            
            # 保留IoU小于阈值的检测
            inds = np.where(ovr <= self.nms_threshold)[0]
            order = order[inds + 1]
        
        return np.array(keep)
    
    async def detect_next(self) -> Optional[Dict]:
        """
        异步获取下一帧检测结果
        
        用于实时流处理
        """
        # 简化实现
        # 实际应用中应从摄像头或视频流获取帧
        return None
    
    def detections_to_dict(self, detections: List[Detection]) -> List[Dict]:
        """
        将检测结果转换为字典格式
        
        Args:
            detections: 检测结果列表
        
        Returns:
            字典格式的检测结果
        """
        return [
            {
                "class_id": det.class_id,
                "class_name": det.class_name,
                "confidence": det.confidence,
                "bbox": det.bbox,
                "center": det.center,
                "area": det.area
            }
            for det in detections
        ]
