"""
异常感知与智能预警系统主类

整合所有模块，提供统一的系统接口。
"""

import asyncio
import time
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass
from pathlib import Path
import threading

from loguru import logger

from anomaly_system.config import SystemConfig, load_config
from anomaly_system.perception.vision import VisionDetector
from anomaly_system.perception.audio import AudioDetector
from anomaly_system.perception.sensor import SensorPredictor
from anomaly_system.fusion.engine import MultimodalFusionEngine
from anomaly_system.optimization.distillation import KnowledgeDistiller
from anomaly_system.optimization.quantization import ModelQuantizer
from anomaly_system.rag.hybrid import HybridRAGEngine
from anomaly_system.compression.compressor import AnomalyDataCompressor
from anomaly_system.transmission.transmitter import WeakNetworkTransmitter
from anomaly_system.alert.alert_manager import AlertManager
from anomaly_system.utils.logger import setup_logger


@dataclass
class SystemStatus:
    """系统状态"""
    is_running: bool = False
    start_time: Optional[float] = None
    processed_frames: int = 0
    detected_anomalies: int = 0
    last_anomaly_time: Optional[float] = None
    network_quality: str = "unknown"
    modules_status: Dict[str, bool] = None
    
    def __post_init__(self):
        if self.modules_status is None:
            self.modules_status = {
                "vision": False,
                "audio": False,
                "sensor": False,
                "fusion": False,
                "rag": False,
                "compression": True,
                "transmission": True
            }


class AnomalyIntelligenceSystem:
    """
    异常感知与智能预警系统主类
    
    整合所有模块，提供统一的接口。
    
    功能特性：
    - 多模态感知（视觉、音频、传感器）
    - 实时边缘推理
    - 智能异常研判
    - RAG知识库联动
    - 数据压缩与安全传输
    - 本地化预警
    """
    
    def __init__(
        self,
        config: Optional[SystemConfig] = None,
        config_path: Optional[str] = None
    ):
        """
        初始化系统
        
        Args:
            config: 系统配置对象
            config_path: 配置文件路径
        """
        # 加载配置
        if config is None:
            self.config = load_config(config_path)
        else:
            self.config = config
        
        # 设置日志
        setup_logger(self.config)
        
        # 系统状态
        self.status = SystemStatus()
        
        # 模块实例
        self._vision_detector: Optional[VisionDetector] = None
        self._audio_detector: Optional[AudioDetector] = None
        self._sensor_predictor: Optional[SensorPredictor] = None
        self._fusion_engine: Optional[MultimodalFusionEngine] = None
        self._rag_engine: Optional[HybridRAGEngine] = None
        self._compressor: Optional[AnomalyDataCompressor] = None
        self._transmitter: Optional[WeakNetworkTransmitter] = None
        self._alert_manager: Optional[AlertManager] = None
        self._distiller: Optional[KnowledgeDistiller] = None
        self._quantizer: Optional[ModelQuantizer] = None
        
        # 运行时控制
        self._main_loop_task: Optional[asyncio.Task] = None
        self._should_stop = False
        self._event_loop: Optional[asyncio.AbstractEventLoop] = None
        
        # 回调函数
        self._anomaly_callbacks: List[Callable] = []
        self._status_callbacks: List[Callable] = []
        
        logger.info(f"Anomaly Intelligence System initialized (ID: {self.config.system_id})")
    
    async def initialize(self) -> bool:
        """
        异步初始化所有模块
        
        Returns:
            是否初始化成功
        """
        logger.info("Initializing system modules...")
        
        try:
            # 1. 初始化多模态感知模块
            logger.info("Initializing perception modules...")
            await self._init_perception_modules()
            
            # 2. 初始化融合引擎
            logger.info("Initializing fusion engine...")
            self._fusion_engine = MultimodalFusionEngine(self.config.fusion)
            self.status.modules_status["fusion"] = True
            
            # 3. 初始化RAG引擎
            logger.info("Initializing RAG engine...")
            self._rag_engine = HybridRAGEngine(self.config.rag)
            self.status.modules_status["rag"] = True
            
            # 4. 初始化压缩和传输模块
            logger.info("Initializing compression and transmission modules...")
            self._compressor = AnomalyDataCompressor(self.config.compression)
            self._transmitter = WeakNetworkTransmitter(self.config.transmission)
            
            # 5. 初始化预警管理器
            logger.info("Initializing alert manager...")
            self._alert_manager = AlertManager(self.config)
            
            # 6. 初始化模型优化模块
            logger.info("Initializing model optimization modules...")
            self._distiller = KnowledgeDistiller(self.config.optimization)
            self._quantizer = ModelQuantizer(self.config.optimization)
            
            logger.info("All modules initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"System initialization failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    async def _init_perception_modules(self):
        """初始化感知模块"""
        # 视觉检测
        try:
            self._vision_detector = VisionDetector(self.config.vision)
            self.status.modules_status["vision"] = True
            logger.info("Vision detector initialized")
        except Exception as e:
            logger.warning(f"Vision detector initialization failed: {e}")
            self.status.modules_status["vision"] = False
        
        # 音频检测
        try:
            self._audio_detector = AudioDetector(self.config.audio)
            self.status.modules_status["audio"] = True
            logger.info("Audio detector initialized")
        except Exception as e:
            logger.warning(f"Audio detector initialization failed: {e}")
            self.status.modules_status["audio"] = False
        
        # 传感器预测
        try:
            self._sensor_predictor = SensorPredictor(self.config.sensor)
            self.status.modules_status["sensor"] = True
            logger.info("Sensor predictor initialized")
        except Exception as e:
            logger.warning(f"Sensor predictor initialization failed: {e}")
            self.status.modules_status["sensor"] = False
    
    async def start(self) -> bool:
        """
        启动系统
        
        Returns:
            是否启动成功
        """
        if self.status.is_running:
            logger.warning("System is already running")
            return True
        
        logger.info("Starting Anomaly Intelligence System...")
        
        # 确保初始化完成
        if not self._fusion_engine:
            success = await self.initialize()
            if not success:
                logger.error("Failed to initialize system")
                return False
        
        # 启动主循环
        self._should_stop = False
        self.status.is_running = True
        self.status.start_time = time.time()
        
        # 创建主循环任务
        try:
            self._event_loop = asyncio.get_running_loop()
        except RuntimeError:
            self._event_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._event_loop)
        
        self._main_loop_task = self._event_loop.create_task(self._main_loop())
        
        logger.info("System started successfully")
        await self._notify_status_change("started")
        
        return True
    
    async def stop(self):
        """停止系统"""
        if not self.status.is_running:
            logger.warning("System is not running")
            return
        
        logger.info("Stopping Anomaly Intelligence System...")
        self._should_stop = True
        self.status.is_running = False
        
        # 等待主循环结束
        if self._main_loop_task:
            try:
                self._main_loop_task.cancel()
                await self._main_loop_task
            except asyncio.CancelledError:
                pass
        
        # 执行清理
        await self._cleanup()
        
        logger.info("System stopped")
        await self._notify_status_change("stopped")
    
    async def _main_loop(self):
        """主循环"""
        logger.info("Main loop started")
        
        frame_count = 0
        last_status_update = time.time()
        
        while not self._should_stop:
            try:
                frame_count += 1
                self.status.processed_frames = frame_count
                
                # 1. 多模态感知
                perception_results = await self._collect_perception_data()
                
                # 2. 多模态融合与异常研判
                if self._fusion_engine and perception_results:
                    analysis_result = self._fusion_engine.fuse_and_analyze(
                        vision_results=perception_results.get("vision"),
                        audio_results=perception_results.get("audio"),
                        sensor_results=perception_results.get("sensor"),
                        timestamp=time.time()
                    )
                    
                    # 3. 处理异常事件
                    if analysis_result.get("is_anomaly", False):
                        await self._handle_anomaly(analysis_result, perception_results)
                
                # 4. 定期更新状态
                current_time = time.time()
                if current_time - last_status_update >= 5.0:  # 每5秒更新
                    await self._update_network_status()
                    last_status_update = current_time
                
                # 5. 重试失败的上传
                if self._transmitter:
                    await self._transmitter.retry_failed_uploads()
                
                # 控制帧率（避免100% CPU）
                await asyncio.sleep(0.01)
                
            except asyncio.CancelledError:
                logger.info("Main loop cancelled")
                break
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                import traceback
                traceback.print_exc()
                await asyncio.sleep(1.0)  # 出错后等待1秒
    
    async def _collect_perception_data(self) -> Dict[str, Any]:
        """
        收集多模态感知数据
        
        Returns:
            各模态的感知结果
        """
        results = {}
        
        # 并行收集各模态数据
        tasks = []
        
        if self._vision_detector and self.status.modules_status.get("vision"):
            tasks.append(("vision", self._vision_detector.detect_next()))
        
        if self._audio_detector and self.status.modules_status.get("audio"):
            tasks.append(("audio", self._audio_detector.detect_next()))
        
        if self._sensor_predictor and self.status.modules_status.get("sensor"):
            tasks.append(("sensor", self._sensor_predictor.predict_next()))
        
        if tasks:
            # 并行执行
            task_results = await asyncio.gather(
                *[t[1] for t in tasks],
                return_exceptions=True
            )
            
            for (name, _), result in zip(tasks, task_results):
                if not isinstance(result, Exception):
                    results[name] = result
                else:
                    logger.warning(f"{name} detection failed: {result}")
        
        return results
    
    async def _handle_anomaly(
        self,
        analysis_result: Dict,
        raw_perception: Dict[str, Any]
    ):
        """
        处理异常事件
        
        Args:
            analysis_result: 融合分析结果
            raw_perception: 原始感知数据
        """
        anomaly_id = f"anomaly_{int(time.time() * 1000)}_{self.status.detected_anomalies:04d}"
        self.status.detected_anomalies += 1
        self.status.last_anomaly_time = time.time()
        
        event_type = analysis_result.get("event_type", "unknown")
        risk_level = analysis_result.get("risk_level", "low")
        
        logger.warning(
            f"Anomaly detected: ID={anomaly_id}, "
            f"Type={event_type}, "
            f"Risk={risk_level}, "
            f"Score={analysis_result.get('overall_anomaly_score', 0):.2f}"
        )
        
        # 1. RAG分析
        rag_analysis = {}
        if self._rag_engine:
            rag_analysis = await self._rag_engine.analyze_event(
                analysis_result,
                context={"raw_perception": raw_perception}
            )
            analysis_result["rag_analysis"] = rag_analysis
        
        # 2. 数据压缩
        compressed_data = {}
        if self._compressor:
            compressed_data = await self._compress_anomaly_data(
                raw_perception,
                analysis_result
            )
        
        # 3. 添加RAG分析结果到压缩数据
        if rag_analysis:
            compressed_data["analysis"] = rag_analysis
        
        # 4. 本地预警
        if self._alert_manager and self.config.alert_enabled:
            await self._alert_manager.trigger_alert(
                anomaly_id=anomaly_id,
                event_type=event_type,
                risk_level=risk_level,
                analysis_result=analysis_result,
                rag_analysis=rag_analysis
            )
        
        # 5. 数据上传（弱网优化）
        if self._transmitter:
            priority = "high" if risk_level == "high" else "normal"
            upload_result = await self._transmitter.upload_anomaly_data(
                anomaly_id=anomaly_id,
                compressed_data=compressed_data,
                priority=priority
            )
            analysis_result["upload_result"] = upload_result
        
        # 6. 通知回调
        await self._notify_anomaly_detected(anomaly_id, analysis_result, compressed_data)
    
    async def _compress_anomaly_data(
        self,
        raw_perception: Dict[str, Any],
        analysis_result: Dict
    ) -> Dict[str, Any]:
        """
        压缩异常数据
        
        Args:
            raw_perception: 原始感知数据
            analysis_result: 分析结果
        
        Returns:
            压缩后的数据
        """
        compressed = {}
        
        # 提取异常区域
        anomaly_regions = self._extract_anomaly_regions(analysis_result)
        
        # 视觉数据压缩
        if "vision" in raw_perception and raw_perception["vision"]:
            vision_data = raw_perception["vision"]
            
            # 提取帧
            frames = vision_data.get("frames", [])
            timestamps = vision_data.get("timestamps", [])
            
            if frames and self._compressor:
                compressed_vision = self._compressor.compress_video_frames(
                    frames=frames,
                    anomaly_regions=anomaly_regions.get("vision"),
                    timestamps=timestamps
                )
                compressed["vision"] = compressed_vision
        
        # 音频数据压缩
        if "audio" in raw_perception and raw_perception["audio"]:
            audio_data = raw_perception["audio"]
            
            # 提取异常片段
            anomaly_segments = self._extract_audio_anomaly_segments(audio_data)
            
            if self._compressor:
                compressed_audio = self._compressor.compress_audio_data(
                    audio_data=audio_data.get("data", np.array([])),
                    sample_rate=audio_data.get("sample_rate", 16000),
                    anomaly_segments=anomaly_segments
                )
                compressed["audio"] = compressed_audio
        
        # 传感器数据压缩
        if "sensor" in raw_perception and raw_perception["sensor"]:
            sensor_data = raw_perception["sensor"]
            
            # 提取异常点
            anomaly_points = self._extract_sensor_anomaly_points(analysis_result)
            
            if self._compressor:
                compressed_sensor = self._compressor.compress_sensor_data(
                    sensor_data=sensor_data.get("data", {}),
                    timestamps=sensor_data.get("timestamps", {}),
                    anomaly_points=anomaly_points
                )
                compressed["sensor"] = compressed_sensor
        
        # 添加元数据
        compressed["metadata"] = {
            "anomaly_id": f"anomaly_{int(time.time() * 1000)}",
            "timestamp": time.time(),
            "event_type": analysis_result.get("event_type"),
            "risk_level": analysis_result.get("risk_level"),
            "anomaly_score": analysis_result.get("overall_anomaly_score"),
            "modality_scores": analysis_result.get("modality_scores", {})
        }
        
        return compressed
    
    def _extract_anomaly_regions(self, analysis_result: Dict) -> Dict[str, List[List[int]]]:
        """从分析结果提取异常区域"""
        regions = {"vision": []}
        
        # 从视觉结果提取
        vision_results = analysis_result.get("raw_results", {}).get("vision", [])
        for detection in vision_results:
            bbox = detection.get("bbox", [])
            if bbox:
                regions["vision"].append(bbox)
        
        return regions
    
    def _extract_audio_anomaly_segments(self, audio_data: Dict) -> List[Tuple[float, float]]:
        """提取音频异常片段"""
        segments = []
        
        if "anomaly_segments" in audio_data:
            segments = audio_data["anomaly_segments"]
        
        return segments
    
    def _extract_sensor_anomaly_points(self, analysis_result: Dict) -> Dict[str, List[int]]:
        """提取传感器异常点"""
        points = {}
        
        sensor_results = analysis_result.get("raw_results", {}).get("sensor", {})
        for sensor_name, result in sensor_results.items():
            anomalies = result.get("anomalies", [])
            if anomalies:
                points[sensor_name] = [a.get("index", 0) for a in anomalies]
        
        return points
    
    async def _update_network_status(self):
        """更新网络状态"""
        if self._transmitter:
            self.status.network_quality = await self._transmitter._check_network_quality()
    
    async def _cleanup(self):
        """清理资源"""
        logger.info("Cleaning up resources...")
        
        # 停止各模块
        if self._vision_detector:
            if hasattr(self._vision_detector, "stop"):
                await self._vision_detector.stop()
        
        if self._audio_detector:
            if hasattr(self._audio_detector, "stop"):
                await self._audio_detector.stop()
        
        if self._alert_manager:
            if hasattr(self._alert_manager, "stop"):
                await self._alert_manager.stop()
        
        logger.info("Cleanup completed")
    
    def register_anomaly_callback(self, callback: Callable):
        """
        注册异常检测回调
        
        Args:
            callback: 回调函数，签名为 callback(anomaly_id, analysis_result, compressed_data)
        """
        self._anomaly_callbacks.append(callback)
        logger.info(f"Registered anomaly callback: {callback.__name__}")
    
    def register_status_callback(self, callback: Callable):
        """
        注册状态变化回调
        
        Args:
            callback: 回调函数，签名为 callback(status, timestamp)
        """
        self._status_callbacks.append(callback)
        logger.info(f"Registered status callback: {callback.__name__}")
    
    async def _notify_anomaly_detected(
        self,
        anomaly_id: str,
        analysis_result: Dict,
        compressed_data: Dict
    ):
        """通知所有异常回调"""
        for callback in self._anomaly_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(anomaly_id, analysis_result, compressed_data)
                else:
                    callback(anomaly_id, analysis_result, compressed_data)
            except Exception as e:
                logger.error(f"Error in anomaly callback: {e}")
    
    async def _notify_status_change(self, status: str):
        """通知所有状态回调"""
        timestamp = time.time()
        for callback in self._status_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(status, timestamp)
                else:
                    callback(status, timestamp)
            except Exception as e:
                logger.error(f"Error in status callback: {e}")
    
    def get_status(self) -> SystemStatus:
        """
        获取系统状态
        
        Returns:
            系统状态对象
        """
        return self.status
    
    async def process_single_frame(
        self,
        image: Optional[np.ndarray] = None,
        audio: Optional[np.ndarray] = None,
        sensor_data: Optional[Dict[str, np.ndarray]] = None,
        timestamp: Optional[float] = None
    ) -> Dict:
        """
        处理单帧数据（用于离线分析或测试）
        
        Args:
            image: 图像帧
            audio: 音频数据
            sensor_data: 传感器数据
            timestamp: 时间戳
        
        Returns:
            分析结果
        """
        if timestamp is None:
            timestamp = time.time()
        
        # 分别处理各模态
        vision_results = None
        audio_results = None
        sensor_results = None
        
        # 视觉检测
        if image is not None and self._vision_detector:
            vision_results = self._vision_detector.detect(image)
        
        # 音频检测
        if audio is not None and self._audio_detector:
            audio_results = self._audio_detector.detect_frame(audio)
        
        # 传感器预测
        if sensor_data is not None and self._sensor_predictor:
            sensor_results = self._sensor_predictor.predict_and_detect(
                sensor_data, timestamp
            )
        
        # 多模态融合
        if self._fusion_engine:
            result = self._fusion_engine.fuse_and_analyze(
                vision_results=vision_results,
                audio_results=audio_results,
                sensor_results=sensor_results,
                timestamp=timestamp
            )
            return result
        
        return {
            "timestamp": timestamp,
            "vision_results": vision_results,
            "audio_results": audio_results,
            "sensor_results": sensor_results
        }


# 导入numpy（用于类型提示）
import numpy as np
