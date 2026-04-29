"""
异常感知与智能预警系统主类（稳定性增强版）

整合所有模块，提供统一的系统接口。
增强特性：
- 统一依赖导入与容错
- 完整异常捕获
- 关键变量空值检查
- 完善资源释放
- 回调去重与注销
- 模块状态校验
"""

import asyncio
import time
import traceback
from typing import Dict, Any, Optional, List, Callable, Set
from dataclasses import dataclass, field
from pathlib import Path
from collections import defaultdict
import weakref

from loguru import logger

# 统一依赖导入
from anomaly_system.deps import (
    np,
    check_numpy_available,
    safe_get,
    safe_len,
    safe_list,
    safe_float,
    safe_int,
    safe_bool,
    get_torch,
    get_dependency_manager,
)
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
    modules_status: Dict[str, bool] = field(default_factory=lambda: {
        "vision": False,
        "audio": False,
        "sensor": False,
        "fusion": False,
        "rag": False,
        "optimization": False,
        "compression": True,
        "transmission": True
    })
    error_count: int = 0
    last_error_time: Optional[float] = None
    last_error_message: Optional[str] = None
    
    def record_error(self, error_message: str):
        """记录错误"""
        self.error_count += 1
        self.last_error_time = time.time()
        self.last_error_message = error_message


class AnomalyIntelligenceSystem:
    """
    异常感知与智能预警系统主类（稳定性增强版）
    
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
        # 检查numpy可用性
        if not check_numpy_available():
            logger.warning("NumPy not fully available, using fallback implementation")
        
        # 加载配置
        if config is None:
            try:
                self.config = load_config(config_path)
            except Exception as e:
                logger.error(f"Failed to load config: {e}, using default")
                self.config = SystemConfig()
        else:
            self.config = config
        
        # 确保配置不为None
        if self.config is None:
            logger.warning("Config is None, creating default config")
            self.config = SystemConfig()
        
        # 设置日志
        try:
            setup_logger(self.config)
        except Exception as e:
            logger.warning(f"Failed to setup logger: {e}")
        
        # 系统状态
        self.status = SystemStatus()
        
        # 模块实例（使用Optional类型提示）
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
        self._is_initialized = False
        self._cleanup_done = False
        
        # 回调函数（使用weakref和去重）
        self._anomaly_callbacks: List[Callable] = []
        self._status_callbacks: List[Callable] = []
        self._callback_ids: Set[int] = set()  # 用于去重
        
        # 性能监控
        self._performance_stats = {
            'avg_inference_time_ms': 0.0,
            'inference_count': 0,
            'last_100_times': []
        }
        
        # 注册系统退出钩子
        import atexit
        atexit.register(self._atexit_cleanup)
        
        logger.info(f"Anomaly Intelligence System initialized (ID: {safe_get(self.config, 'system_id', 'unknown')})")
    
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
            try:
                fusion_config = safe_get(self.config, 'fusion', None)
                if fusion_config is None:
                    from anomaly_system.config import MultimodalFusionConfig
                    fusion_config = MultimodalFusionConfig()
                
                self._fusion_engine = MultimodalFusionEngine(fusion_config)
                self.status.modules_status["fusion"] = True
                logger.info("Fusion engine initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize fusion engine: {e}")
                self.status.modules_status["fusion"] = False
                self.status.record_error(f"Fusion engine init failed: {e}")
            
            # 3. 初始化RAG引擎
            logger.info("Initializing RAG engine...")
            try:
                rag_config = safe_get(self.config, 'rag', None)
                if rag_config is None:
                    rag_config = {}
                
                self._rag_engine = HybridRAGEngine(rag_config)
                
                # 尝试初始化RAG
                try:
                    if hasattr(self._rag_engine, 'initialize'):
                        await self._rag_engine.initialize()
                except Exception as e:
                    logger.warning(f"RAG engine initialization warning: {e}")
                
                self.status.modules_status["rag"] = True
                logger.info("RAG engine initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize RAG engine: {e}")
                self.status.modules_status["rag"] = False
                self.status.record_error(f"RAG engine init failed: {e}")
            
            # 4. 初始化压缩和传输模块
            logger.info("Initializing compression and transmission modules...")
            try:
                compression_config = safe_get(self.config, 'compression', None)
                if compression_config is None:
                    compression_config = {}
                
                self._compressor = AnomalyDataCompressor(compression_config)
                logger.info("Compressor initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize compressor: {e}")
                self.status.record_error(f"Compressor init failed: {e}")
            
            try:
                transmission_config = safe_get(self.config, 'transmission', None)
                if transmission_config is None:
                    transmission_config = {}
                
                self._transmitter = WeakNetworkTransmitter(transmission_config)
                logger.info("Transmitter initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize transmitter: {e}")
                self.status.record_error(f"Transmitter init failed: {e}")
            
            # 5. 初始化预警管理器
            logger.info("Initializing alert manager...")
            try:
                self._alert_manager = AlertManager(self.config)
                logger.info("Alert manager initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize alert manager: {e}")
                self.status.record_error(f"Alert manager init failed: {e}")
            
            # 6. 初始化模型优化模块（知识蒸馏和量化）
            logger.info("Initializing model optimization modules...")
            try:
                optimization_config = safe_get(self.config, 'optimization', None)
                if optimization_config is None:
                    from anomaly_system.config import ModelOptimizationConfig
                    optimization_config = ModelOptimizationConfig()
                
                self._distiller = KnowledgeDistiller(optimization_config)
                self._quantizer = ModelQuantizer(optimization_config)
                self.status.modules_status["optimization"] = True
                logger.info("Model optimization modules initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize model optimization modules: {e}")
                self.status.modules_status["optimization"] = False
                self.status.record_error(f"Optimization init failed: {e}")
            
            self._is_initialized = True
            logger.info("All modules initialized successfully")
            return True
            
        except Exception as e:
            error_msg = f"System initialization failed: {e}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            self.status.record_error(error_msg)
            return False
    
    async def _init_perception_modules(self):
        """初始化感知模块（带完整异常捕获）"""
        # 视觉检测
        try:
            vision_config = safe_get(self.config, 'vision', None)
            if vision_config is None:
                from anomaly_system.config import VisionConfig
                vision_config = VisionConfig()
            
            self._vision_detector = VisionDetector(vision_config)
            self.status.modules_status["vision"] = True
            logger.info("Vision detector initialized")
        except Exception as e:
            logger.warning(f"Vision detector initialization failed: {e}")
            self.status.modules_status["vision"] = False
            self._vision_detector = None
        
        # 音频检测
        try:
            audio_config = safe_get(self.config, 'audio', None)
            if audio_config is None:
                from anomaly_system.config import AudioConfig
                audio_config = AudioConfig()
            
            self._audio_detector = AudioDetector(audio_config)
            self.status.modules_status["audio"] = True
            logger.info("Audio detector initialized")
        except Exception as e:
            logger.warning(f"Audio detector initialization failed: {e}")
            self.status.modules_status["audio"] = False
            self._audio_detector = None
        
        # 传感器预测
        try:
            sensor_config = safe_get(self.config, 'sensor', None)
            if sensor_config is None:
                from anomaly_system.config import SensorConfig
                sensor_config = SensorConfig()
            
            self._sensor_predictor = SensorPredictor(sensor_config)
            self.status.modules_status["sensor"] = True
            logger.info("Sensor predictor initialized")
        except Exception as e:
            logger.warning(f"Sensor predictor initialization failed: {e}")
            self.status.modules_status["sensor"] = False
            self._sensor_predictor = None
    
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
        if not self._is_initialized:
            logger.info("System not initialized, initializing now...")
            success = await self.initialize()
            if not success:
                logger.error("Failed to initialize system")
                return False
        
        # 检查至少有一个感知模块可用
        available_modalities = [
            self.status.modules_status.get("vision", False),
            self.status.modules_status.get("audio", False),
            self.status.modules_status.get("sensor", False)
        ]
        
        if not any(available_modalities):
            logger.warning("No perception modules available, system may not function properly")
        
        # 启动主循环
        self._should_stop = False
        self.status.is_running = True
        self.status.start_time = time.time()
        
        # 创建主循环任务
        try:
            try:
                self._event_loop = asyncio.get_running_loop()
            except RuntimeError:
                self._event_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(self._event_loop)
            
            self._main_loop_task = self._event_loop.create_task(self._main_loop())
            
            logger.info("System started successfully")
            await self._notify_status_change("started")
            
            return True
            
        except Exception as e:
            error_msg = f"Failed to start system: {e}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            self.status.record_error(error_msg)
            self.status.is_running = False
            return False
    
    async def stop(self):
        """停止系统（带完善的资源释放）"""
        if not self.status.is_running:
            logger.warning("System is not running")
            return
        
        logger.info("Stopping Anomaly Intelligence System...")
        self._should_stop = True
        self.status.is_running = False
        
        # 等待主循环结束（带超时）
        if self._main_loop_task:
            try:
                # 给主循环一些时间来优雅退出
                await asyncio.sleep(0.5)
                
                if not self._main_loop_task.done():
                    self._main_loop_task.cancel()
                    try:
                        await asyncio.wait_for(self._main_loop_task, timeout=5.0)
                    except asyncio.CancelledError:
                        logger.info("Main loop cancelled successfully")
                    except asyncio.TimeoutError:
                        logger.warning("Main loop did not cancel in time")
            except Exception as e:
                logger.warning(f"Error while waiting for main loop: {e}")
        
        # 执行清理
        await self._cleanup()
        
        self._cleanup_done = True
        logger.info("System stopped completely")
        await self._notify_status_change("stopped")
    
    async def _main_loop(self):
        """主循环（带完整异常捕获）"""
        logger.info("Main loop started")
        
        frame_count = 0
        last_status_update = time.time()
        consecutive_errors = 0
        max_consecutive_errors = 10
        
        while not self._should_stop:
            try:
                frame_count += 1
                self.status.processed_frames = frame_count
                
                # 1. 多模态感知
                inference_start = time.time()
                perception_results = await self._collect_perception_data()
                
                # 2. 多模态融合与异常研判
                if self._fusion_engine and perception_results:
                    try:
                        analysis_result = self._fusion_engine.fuse_and_analyze(
                            vision_results=safe_get(perception_results, "vision", None),
                            audio_results=safe_get(perception_results, "audio", None),
                            sensor_results=safe_get(perception_results, "sensor", None),
                            timestamp=time.time()
                        )
                        
                        # 3. 处理异常事件
                        if safe_get(analysis_result, "is_anomaly", False):
                            await self._handle_anomaly(analysis_result, perception_results)
                        
                        # 重置错误计数
                        consecutive_errors = 0
                        
                    except Exception as e:
                        consecutive_errors += 1
                        error_msg = f"Fusion analysis error (consecutive: {consecutive_errors}): {e}"
                        logger.error(error_msg)
                        logger.error(traceback.format_exc())
                        self.status.record_error(error_msg)
                        
                        # 如果连续错误太多，可能需要重启融合引擎
                        if consecutive_errors >= max_consecutive_errors:
                            logger.warning(f"Too many consecutive errors, attempting to reset fusion engine")
                            try:
                                if self._fusion_engine:
                                    # 尝试重新初始化融合引擎
                                    fusion_config = safe_get(self.config, 'fusion', None)
                                    if fusion_config:
                                        self._fusion_engine = MultimodalFusionEngine(fusion_config)
                                        consecutive_errors = 0
                                        logger.info("Fusion engine reset successfully")
                            except Exception as reset_error:
                                logger.error(f"Failed to reset fusion engine: {reset_error}")
                
                # 记录推理时间
                inference_time = (time.time() - inference_start) * 1000
                self._update_performance_stats(inference_time)
                
                # 4. 定期更新状态
                current_time = time.time()
                if current_time - last_status_update >= 5.0:  # 每5秒更新
                    try:
                        await self._update_network_status()
                    except Exception as e:
                        logger.warning(f"Network status update failed: {e}")
                    last_status_update = current_time
                
                # 5. 重试失败的上传
                try:
                    if self._transmitter:
                        await self._transmitter.retry_failed_uploads()
                except Exception as e:
                    logger.warning(f"Upload retry failed: {e}")
                
                # 控制帧率（避免100% CPU）
                await asyncio.sleep(0.01)
                
            except asyncio.CancelledError:
                logger.info("Main loop cancelled")
                break
            except Exception as e:
                consecutive_errors += 1
                error_msg = f"Main loop error (consecutive: {consecutive_errors}): {e}"
                logger.error(error_msg)
                logger.error(traceback.format_exc())
                self.status.record_error(error_msg)
                
                # 错误恢复等待
                wait_time = min(1.0 * consecutive_errors, 10.0)
                logger.warning(f"Waiting {wait_time}s before continuing...")
                await asyncio.sleep(wait_time)
                
                # 如果连续错误太多，尝试优雅退出
                if consecutive_errors >= 20:
                    logger.critical("Too many consecutive errors, stopping main loop")
                    self._should_stop = True
    
    def _update_performance_stats(self, inference_time_ms: float):
        """更新性能统计"""
        try:
            stats = self._performance_stats
            
            # 添加到最近100次
            stats['last_100_times'].append(inference_time_ms)
            if len(stats['last_100_times']) > 100:
                stats['last_100_times'].pop(0)
            
            # 更新计数和平均
            stats['inference_count'] += 1
            alpha = 0.01  # 指数移动平均系数
            stats['avg_inference_time_ms'] = (
                (1 - alpha) * stats['avg_inference_time_ms'] +
                alpha * inference_time_ms
            )
            
        except Exception as e:
            logger.warning(f"Failed to update performance stats: {e}")
    
    async def _collect_perception_data(self) -> Dict[str, Any]:
        """
        收集多模态感知数据（带完整异常捕获）
        
        Returns:
            各模态的感知结果
        """
        results = {}
        
        # 并行收集各模态数据
        tasks = []
        task_names = []
        
        try:
            # 检查视觉检测器
            if self._vision_detector is not None and self.status.modules_status.get("vision"):
                try:
                    # 检查detect_next方法
                    if hasattr(self._vision_detector, 'detect_next'):
                        tasks.append(self._vision_detector.detect_next())
                        task_names.append("vision")
                except Exception as e:
                    logger.warning(f"Vision detector prepare failed: {e}")
            
            # 检查音频检测器
            if self._audio_detector is not None and self.status.modules_status.get("audio"):
                try:
                    if hasattr(self._audio_detector, 'detect_next'):
                        tasks.append(self._audio_detector.detect_next())
                        task_names.append("audio")
                except Exception as e:
                    logger.warning(f"Audio detector prepare failed: {e}")
            
            # 检查传感器预测器
            if self._sensor_predictor is not None and self.status.modules_status.get("sensor"):
                try:
                    if hasattr(self._sensor_predictor, 'predict_next'):
                        tasks.append(self._sensor_predictor.predict_next())
                        task_names.append("sensor")
                except Exception as e:
                    logger.warning(f"Sensor predictor prepare failed: {e}")
        
        except Exception as e:
            logger.error(f"Error preparing perception tasks: {e}")
            return results
        
        # 并行执行
        if tasks:
            try:
                # 使用gather执行，捕获单个任务异常
                task_results = await asyncio.gather(
                    *tasks,
                    return_exceptions=True
                )
                
                for name, result in zip(task_names, task_results):
                    if isinstance(result, Exception):
                        logger.warning(f"{name} detection failed: {result}")
                        # 不记录到status，因为这可能是正常的（如没有新数据）
                    elif result is not None:
                        results[name] = result
                        
            except Exception as e:
                logger.error(f"Error gathering perception results: {e}")
                logger.error(traceback.format_exc())
        
        return results
    
    async def _handle_anomaly(
        self,
        analysis_result: Dict,
        raw_perception: Dict[str, Any]
    ):
        """
        处理异常事件（带完整异常捕获）
        
        Args:
            analysis_result: 融合分析结果
            raw_perception: 原始感知数据
        """
        try:
            # 生成异常ID
            anomaly_id = f"anomaly_{int(time.time() * 1000)}_{self.status.detected_anomalies:04d}"
            self.status.detected_anomalies += 1
            self.status.last_anomaly_time = time.time()
            
            # 获取事件类型和风险等级（带默认值）
            event_type = safe_get(analysis_result, "event_type", "unknown")
            risk_level = safe_get(analysis_result, "risk_level", "low")
            anomaly_score = safe_get(analysis_result, "overall_anomaly_score", 0.0)
            
            logger.warning(
                f"Anomaly detected: ID={anomaly_id}, "
                f"Type={event_type}, "
                f"Risk={risk_level}, "
                f"Score={anomaly_score:.2f}"
            )
            
            # 1. RAG分析（可选）
            rag_analysis = {}
            try:
                if self._rag_engine is not None:
                    rag_analysis = await self._rag_engine.analyze_event(
                        analysis_result,
                        context={"raw_perception": raw_perception}
                    )
                    analysis_result["rag_analysis"] = rag_analysis
            except Exception as e:
                logger.warning(f"RAG analysis failed: {e}")
                # 不影响主流程
            
            # 2. 数据压缩（可选）
            compressed_data = {}
            try:
                if self._compressor is not None:
                    compressed_data = await self._compress_anomaly_data(
                        raw_perception,
                        analysis_result
                    )
            except Exception as e:
                logger.warning(f"Data compression failed: {e}")
            
            # 3. 添加RAG分析结果到压缩数据
            if rag_analysis:
                try:
                    compressed_data["analysis"] = rag_analysis
                except Exception as e:
                    logger.warning(f"Failed to add RAG analysis to compressed data: {e}")
            
            # 4. 本地预警（可选）
            try:
                alert_enabled = safe_get(self.config, 'alert_enabled', True)
                if self._alert_manager is not None and alert_enabled:
                    await self._alert_manager.trigger_alert(
                        anomaly_id=anomaly_id,
                        event_type=event_type,
                        risk_level=risk_level,
                        analysis_result=analysis_result,
                        rag_analysis=rag_analysis
                    )
            except Exception as e:
                logger.warning(f"Alert trigger failed: {e}")
            
            # 5. 数据上传（弱网优化，可选）
            try:
                if self._transmitter is not None:
                    priority = "high" if risk_level == "high" else "normal"
                    upload_result = await self._transmitter.upload_anomaly_data(
                        anomaly_id=anomaly_id,
                        compressed_data=compressed_data,
                        priority=priority
                    )
                    analysis_result["upload_result"] = upload_result
            except Exception as e:
                logger.warning(f"Data upload failed: {e}")
            
            # 6. 通知回调（可选）
            try:
                await self._notify_anomaly_detected(anomaly_id, analysis_result, compressed_data)
            except Exception as e:
                logger.warning(f"Callback notification failed: {e}")
                
        except Exception as e:
            error_msg = f"Error handling anomaly: {e}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            self.status.record_error(error_msg)
    
    async def _compress_anomaly_data(
        self,
        raw_perception: Dict[str, Any],
        analysis_result: Dict
    ) -> Dict[str, Any]:
        """
        压缩异常数据（带空值检查）
        
        Args:
            raw_perception: 原始感知数据
            analysis_result: 分析结果
        
        Returns:
            压缩后的数据
        """
        compressed = {}
        
        try:
            # 提取异常区域
            anomaly_regions = self._extract_anomaly_regions(analysis_result)
            
            # 视觉数据压缩
            vision_data = safe_get(raw_perception, "vision", None)
            if vision_data and self._compressor is not None:
                try:
                    frames = safe_get(vision_data, "frames", [])
                    timestamps = safe_get(vision_data, "timestamps", [])
                    
                    if frames:
                        compressed_vision = self._compressor.compress_video_frames(
                            frames=frames,
                            anomaly_regions=safe_get(anomaly_regions, "vision", None),
                            timestamps=timestamps
                        )
                        compressed["vision"] = compressed_vision
                except Exception as e:
                    logger.warning(f"Vision compression failed: {e}")
            
            # 音频数据压缩
            audio_data = safe_get(raw_perception, "audio", None)
            if audio_data and self._compressor is not None:
                try:
                    anomaly_segments = self._extract_audio_anomaly_segments(audio_data)
                    
                    compressed_audio = self._compressor.compress_audio_data(
                        audio_data=safe_get(audio_data, "data", np.array([])),
                        sample_rate=safe_get(audio_data, "sample_rate", 16000),
                        anomaly_segments=anomaly_segments
                    )
                    compressed["audio"] = compressed_audio
                except Exception as e:
                    logger.warning(f"Audio compression failed: {e}")
            
            # 传感器数据压缩
            sensor_data = safe_get(raw_perception, "sensor", None)
            if sensor_data and self._compressor is not None:
                try:
                    anomaly_points = self._extract_sensor_anomaly_points(analysis_result)
                    
                    compressed_sensor = self._compressor.compress_sensor_data(
                        sensor_data=safe_get(sensor_data, "data", {}),
                        timestamps=safe_get(sensor_data, "timestamps", {}),
                        anomaly_points=anomaly_points
                    )
                    compressed["sensor"] = compressed_sensor
                except Exception as e:
                    logger.warning(f"Sensor compression failed: {e}")
            
            # 添加元数据
            compressed["metadata"] = {
                "anomaly_id": f"anomaly_{int(time.time() * 1000)}",
                "timestamp": time.time(),
                "event_type": safe_get(analysis_result, "event_type", "unknown"),
                "risk_level": safe_get(analysis_result, "risk_level", "low"),
                "anomaly_score": safe_get(analysis_result, "overall_anomaly_score", 0.0),
                "modality_scores": safe_get(analysis_result, "modality_scores", {})
            }
            
        except Exception as e:
            logger.error(f"Compression error: {e}")
            logger.error(traceback.format_exc())
        
        return compressed
    
    def _extract_anomaly_regions(self, analysis_result: Dict) -> Dict[str, List[List[int]]]:
        """从分析结果提取异常区域（带空值检查）"""
        regions = {"vision": []}
        
        try:
            # 从视觉结果提取
            raw_results = safe_get(analysis_result, "raw_results", {})
            vision_results = safe_get(raw_results, "vision", [])
            
            for detection in safe_list(vision_results):
                bbox = safe_get(detection, "bbox", [])
                if bbox and len(bbox) >= 4:
                    regions["vision"].append(bbox)
                    
        except Exception as e:
            logger.warning(f"Failed to extract anomaly regions: {e}")
        
        return regions
    
    def _extract_audio_anomaly_segments(self, audio_data: Dict) -> List[Tuple[float, float]]:
        """提取音频异常片段（带空值检查）"""
        segments = []
        
        try:
            anomaly_segments = safe_get(audio_data, "anomaly_segments", [])
            if anomaly_segments:
                segments = safe_list(anomaly_segments)
        except Exception as e:
            logger.warning(f"Failed to extract audio anomaly segments: {e}")
        
        return segments
    
    def _extract_sensor_anomaly_points(self, analysis_result: Dict) -> Dict[str, List[int]]:
        """提取传感器异常点（带空值检查）"""
        points = {}
        
        try:
            raw_results = safe_get(analysis_result, "raw_results", {})
            sensor_results = safe_get(raw_results, "sensor", {})
            
            for sensor_name, result in safe_get(sensor_results, {}, {}).items():
                anomalies = safe_get(result, "anomalies", [])
                if anomalies:
                    points[sensor_name] = [
                        safe_get(a, "index", 0) for a in safe_list(anomalies)
                    ]
                    
        except Exception as e:
            logger.warning(f"Failed to extract sensor anomaly points: {e}")
        
        return points
    
    async def _update_network_status(self):
        """更新网络状态（带异常捕获）"""
        try:
            if self._transmitter is not None:
                if hasattr(self._transmitter, '_check_network_quality'):
                    self.status.network_quality = await self._transmitter._check_network_quality()
        except Exception as e:
            logger.warning(f"Failed to update network status: {e}")
    
    async def _cleanup(self):
        """清理资源（完善版本）"""
        logger.info("Cleaning up resources...")
        
        cleanup_errors = []
        
        # 1. 停止视觉检测器
        try:
            if self._vision_detector is not None:
                if hasattr(self._vision_detector, "stop"):
                    if asyncio.iscoroutinefunction(self._vision_detector.stop):
                        await asyncio.wait_for(self._vision_detector.stop(), timeout=5.0)
                    else:
                        self._vision_detector.stop()
                logger.info("Vision detector stopped")
        except Exception as e:
            cleanup_errors.append(f"Vision detector cleanup: {e}")
            logger.warning(f"Failed to stop vision detector: {e}")
        
        # 2. 停止音频检测器
        try:
            if self._audio_detector is not None:
                if hasattr(self._audio_detector, "stop"):
                    if asyncio.iscoroutinefunction(self._audio_detector.stop):
                        await asyncio.wait_for(self._audio_detector.stop(), timeout=5.0)
                    else:
                        self._audio_detector.stop()
                logger.info("Audio detector stopped")
        except Exception as e:
            cleanup_errors.append(f"Audio detector cleanup: {e}")
            logger.warning(f"Failed to stop audio detector: {e}")
        
        # 3. 停止传感器预测器
        try:
            if self._sensor_predictor is not None:
                if hasattr(self._sensor_predictor, "stop"):
                    if asyncio.iscoroutinefunction(self._sensor_predictor.stop):
                        await asyncio.wait_for(self._sensor_predictor.stop(), timeout=5.0)
                    else:
                        self._sensor_predictor.stop()
                logger.info("Sensor predictor stopped")
        except Exception as e:
            cleanup_errors.append(f"Sensor predictor cleanup: {e}")
            logger.warning(f"Failed to stop sensor predictor: {e}")
        
        # 4. 停止预警管理器
        try:
            if self._alert_manager is not None:
                if hasattr(self._alert_manager, "stop"):
                    if asyncio.iscoroutinefunction(self._alert_manager.stop):
                        await asyncio.wait_for(self._alert_manager.stop(), timeout=5.0)
                    else:
                        self._alert_manager.stop()
                logger.info("Alert manager stopped")
        except Exception as e:
            cleanup_errors.append(f"Alert manager cleanup: {e}")
            logger.warning(f"Failed to stop alert manager: {e}")
        
        # 5. 保存RAG索引
        try:
            if self._rag_engine is not None:
                local_rag = safe_get(self._rag_engine, 'local_rag', None)
                if local_rag is not None and hasattr(local_rag, 'save_index'):
                    local_rag.save_index()
                    logger.info("RAG index saved")
        except Exception as e:
            cleanup_errors.append(f"RAG save: {e}")
            logger.warning(f"Failed to save RAG index: {e}")
        
        # 6. 清理模型引用（帮助GC）
        try:
            # 清空模型引用
            self._vision_detector = None
            self._audio_detector = None
            self._sensor_predictor = None
            self._fusion_engine = None
            self._rag_engine = None
            self._compressor = None
            self._transmitter = None
            self._alert_manager = None
            self._distiller = None
            self._quantizer = None
            
            # 尝试清理GPU内存
            torch = get_torch()
            if torch is not None:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    logger.info("CUDA cache cleared")
                    
        except Exception as e:
            cleanup_errors.append(f"Model cleanup: {e}")
            logger.warning(f"Failed to clean up models: {e}")
        
        # 7. 总结清理结果
        if cleanup_errors:
            logger.warning(f"Cleanup completed with {len(cleanup_errors)} errors")
            for error in cleanup_errors:
                logger.warning(f"  - {error}")
        else:
            logger.info("Cleanup completed successfully")
    
    def _atexit_cleanup(self):
        """程序退出时的清理"""
        if self._cleanup_done:
            return
        
        logger.info("Running atexit cleanup...")
        
        try:
            # 如果系统还在运行，尝试停止
            if self.status.is_running:
                logger.warning("System still running at exit, attempting cleanup")
                self._should_stop = True
                
                # 尝试同步执行清理
                import asyncio
                try:
                    loop = asyncio.get_event_loop()
                    if loop.is_running():
                        # 如果循环在运行，安排任务但不等待
                        loop.create_task(self._cleanup())
                    else:
                        # 否则运行
                        loop.run_until_complete(asyncio.wait_for(self._cleanup(), timeout=10.0))
                except Exception as e:
                    logger.warning(f"Failed to run atexit cleanup: {e}")
                    
        except Exception as e:
            logger.error(f"Atexit cleanup error: {e}")
        
        self._cleanup_done = True
    
    # ========== 回调函数管理（增强版：去重、注销、ID追踪） ==========
    
    def register_anomaly_callback(self, callback: Callable) -> bool:
        """
        注册异常检测回调（带去重）
        
        Args:
            callback: 回调函数，签名为 callback(anomaly_id, analysis_result, compressed_data)
        
        Returns:
            是否成功注册（False表示已注册过）
        """
        try:
            # 使用id()去重
            callback_id = id(callback)
            
            if callback_id in self._callback_ids:
                logger.warning(f"Callback already registered: {getattr(callback, '__name__', callback_id)}")
                return False
            
            self._anomaly_callbacks.append(callback)
            self._callback_ids.add(callback_id)
            logger.info(f"Registered anomaly callback: {getattr(callback, '__name__', callback_id)}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to register anomaly callback: {e}")
            return False
    
    def unregister_anomaly_callback(self, callback: Callable) -> bool:
        """
        注销异常检测回调
        
        Args:
            callback: 要注销的回调函数
        
        Returns:
            是否成功注销
        """
        try:
            callback_id = id(callback)
            
            if callback_id not in self._callback_ids:
                logger.warning(f"Callback not registered: {getattr(callback, '__name__', callback_id)}")
                return False
            
            # 从列表中移除
            self._anomaly_callbacks = [
                cb for cb in self._anomaly_callbacks
                if id(cb) != callback_id
            ]
            
            # 从ID集合移除
            self._callback_ids.discard(callback_id)
            
            logger.info(f"Unregistered anomaly callback: {getattr(callback, '__name__', callback_id)}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to unregister anomaly callback: {e}")
            return False
    
    def register_status_callback(self, callback: Callable) -> bool:
        """
        注册状态变化回调（带去重）
        
        Args:
            callback: 回调函数，签名为 callback(status, timestamp)
        
        Returns:
            是否成功注册
        """
        try:
            callback_id = id(callback)
            
            if callback_id in self._callback_ids:
                logger.warning(f"Callback already registered: {getattr(callback, '__name__', callback_id)}")
                return False
            
            self._status_callbacks.append(callback)
            self._callback_ids.add(callback_id)
            logger.info(f"Registered status callback: {getattr(callback, '__name__', callback_id)}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to register status callback: {e}")
            return False
    
    def unregister_status_callback(self, callback: Callable) -> bool:
        """
        注销状态变化回调
        
        Args:
            callback: 要注销的回调函数
        
        Returns:
            是否成功注销
        """
        try:
            callback_id = id(callback)
            
            if callback_id not in self._callback_ids:
                logger.warning(f"Callback not registered: {getattr(callback, '__name__', callback_id)}")
                return False
            
            # 从列表中移除
            self._status_callbacks = [
                cb for cb in self._status_callbacks
                if id(cb) != callback_id
            ]
            
            # 从ID集合移除
            self._callback_ids.discard(callback_id)
            
            logger.info(f"Unregistered status callback: {getattr(callback, '__name__', callback_id)}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to unregister status callback: {e}")
            return False
    
    def clear_all_callbacks(self):
        """清除所有回调"""
        try:
            count_anomaly = len(self._anomaly_callbacks)
            count_status = len(self._status_callbacks)
            
            self._anomaly_callbacks.clear()
            self._status_callbacks.clear()
            self._callback_ids.clear()
            
            logger.info(f"Cleared all callbacks: {count_anomaly} anomaly, {count_status} status")
            
        except Exception as e:
            logger.error(f"Failed to clear callbacks: {e}")
    
    async def _notify_anomaly_detected(
        self,
        anomaly_id: str,
        analysis_result: Dict,
        compressed_data: Dict
    ):
        """通知所有异常回调（带异常隔离）"""
        for callback in list(self._anomaly_callbacks):  # 使用列表副本防止修改
            try:
                if asyncio.iscoroutinefunction(callback):
                    await asyncio.wait_for(
                        callback(anomaly_id, analysis_result, compressed_data),
                        timeout=10.0  # 回调超时
                    )
                else:
                    # 同步回调在线程池中运行
                    import functools
                    loop = asyncio.get_event_loop()
                    await loop.run_in_executor(
                        None,
                        functools.partial(callback, anomaly_id, analysis_result, compressed_data)
                    )
                    
            except asyncio.TimeoutError:
                logger.warning(f"Anomaly callback timeout: {getattr(callback, '__name__', 'unknown')}")
            except Exception as e:
                logger.error(f"Error in anomaly callback: {e}")
                logger.error(traceback.format_exc())
    
    async def _notify_status_change(self, status: str):
        """通知所有状态回调（带异常隔离）"""
        timestamp = time.time()
        
        for callback in list(self._status_callbacks):
            try:
                if asyncio.iscoroutinefunction(callback):
                    await asyncio.wait_for(
                        callback(status, timestamp),
                        timeout=5.0
                    )
                else:
                    callback(status, timestamp)
                    
            except asyncio.TimeoutError:
                logger.warning(f"Status callback timeout: {getattr(callback, '__name__', 'unknown')}")
            except Exception as e:
                logger.error(f"Error in status callback: {e}")
    
    def get_status(self) -> SystemStatus:
        """
        获取系统状态
        
        Returns:
            系统状态对象
        """
        return self.status
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """
        获取性能统计
        
        Returns:
            性能统计字典
        """
        stats = dict(self._performance_stats)
        
        # 计算最近100次的统计
        recent_times = stats.get('last_100_times', [])
        if recent_times:
            stats['recent_avg_ms'] = float(np.mean(recent_times))
            stats['recent_min_ms'] = float(np.min(recent_times))
            stats['recent_max_ms'] = float(np.max(recent_times))
            stats['recent_std_ms'] = float(np.std(recent_times))
        
        return stats
    
    # ========== 模型优化接入（知识蒸馏和量化） ==========
    
    def apply_quantization(self, model, model_type: str = 'vision'):
        """
        应用模型量化
        
        Args:
            model: 要量化的模型
            model_type: 模型类型 ('vision', 'audio', 'sensor')
        
        Returns:
            量化后的模型
        """
        try:
            if self._quantizer is None:
                logger.warning("Quantizer not initialized")
                return model
            
            quantization_type = safe_get(self.config, 'optimization.quantization_type', 'dynamic')
            
            if quantization_type == 'dynamic':
                if hasattr(self._quantizer, 'quantize_dynamic'):
                    return self._quantizer.quantize_dynamic(model)
            elif quantization_type == 'static':
                if hasattr(self._quantizer, 'quantize_static'):
                    # 静态量化需要校准数据，这里简化处理
                    return model
            elif quantization_type == 'qat':
                if hasattr(self._quantizer, 'quantize_aware_training'):
                    # QAT需要训练，这里简化处理
                    return model
            
            return model
            
        except Exception as e:
            logger.warning(f"Failed to apply quantization: {e}")
            return model
    
    def apply_knowledge_distillation(
        self,
        student_model,
        teacher_model,
        train_data=None,
        num_epochs: int = 10
    ):
        """
        应用知识蒸馏
        
        Args:
            student_model: 学生模型
            teacher_model: 教师模型
            train_data: 训练数据
            num_epochs: 训练轮数
        
        Returns:
            蒸馏后的学生模型
        """
        try:
            if self._distiller is None:
                logger.warning("Distiller not initialized")
                return student_model
            
            if hasattr(self._distiller, 'distill_knowledge'):
                return self._distiller.distill_knowledge(
                    teacher_model,
                    student_model,
                    train_data,
                    num_epochs
                )
            
            return student_model
            
        except Exception as e:
            logger.warning(f"Failed to apply knowledge distillation: {e}")
            return student_model
    
    # ========== 单帧处理（增强版：模块状态校验） ==========
    
    async def process_single_frame(
        self,
        image: Optional[np.ndarray] = None,
        audio: Optional[np.ndarray] = None,
        sensor_data: Optional[Dict[str, np.ndarray]] = None,
        timestamp: Optional[float] = None
    ) -> Dict:
        """
        处理单帧数据（用于离线分析或测试）- 增强版
        
        增强特性：
        - 模块状态校验
        - 输入数据验证
        - 完整异常捕获
        
        Args:
            image: 图像帧
            audio: 音频数据
            sensor_data: 传感器数据
            timestamp: 时间戳
        
        Returns:
            分析结果
        """
        try:
            # 1. 基础参数设置
            if timestamp is None:
                timestamp = time.time()
            
            # 2. 输入数据验证
            if image is None and audio is None and sensor_data is None:
                logger.warning("No input data provided for processing")
                return {
                    "timestamp": timestamp,
                    "is_anomaly": False,
                    "error": "No input data provided",
                    "vision_results": None,
                    "audio_results": None,
                    "sensor_results": None
                }
            
            # 3. 模块状态检查
            vision_available = (
                self._vision_detector is not None and
                self.status.modules_status.get("vision", False)
            )
            audio_available = (
                self._audio_detector is not None and
                self.status.modules_status.get("audio", False)
            )
            sensor_available = (
                self._sensor_predictor is not None and
                self.status.modules_status.get("sensor", False)
            )
            fusion_available = self._fusion_engine is not None
            
            # 4. 分别处理各模态
            vision_results = None
            audio_results = None
            sensor_results = None
            
            # 视觉检测
            if image is not None:
                if vision_available:
                    try:
                        # 检查图像数据有效性
                        if hasattr(image, 'shape') and len(image.shape) >= 2:
                            if hasattr(self._vision_detector, 'detect'):
                                vision_results = self._vision_detector.detect(image)
                                # 转换为字典格式（如果需要）
                                if hasattr(self._vision_detector, 'detections_to_dict') and vision_results:
                                    vision_results = self._vision_detector.detections_to_dict(vision_results)
                        else:
                            logger.warning("Invalid image shape")
                    except Exception as e:
                        logger.warning(f"Vision detection failed: {e}")
                else:
                    logger.warning("Vision detector not available, skipping vision processing")
            
            # 音频检测
            if audio is not None:
                if audio_available:
                    try:
                        if hasattr(self._audio_detector, 'detect_frame'):
                            audio_results = self._audio_detector.detect_frame(audio)
                    except Exception as e:
                        logger.warning(f"Audio detection failed: {e}")
                else:
                    logger.warning("Audio detector not available, skipping audio processing")
            
            # 传感器预测
            if sensor_data is not None:
                if sensor_available:
                    try:
                        if hasattr(self._sensor_predictor, 'predict_and_detect'):
                            sensor_results = self._sensor_predictor.predict_and_detect(
                                sensor_data, timestamp
                            )
                    except Exception as e:
                        logger.warning(f"Sensor prediction failed: {e}")
                else:
                    logger.warning("Sensor predictor not available, skipping sensor processing")
            
            # 5. 多模态融合
            if fusion_available:
                try:
                    result = self._fusion_engine.fuse_and_analyze(
                        vision_results=vision_results,
                        audio_results=audio_results,
                        sensor_results=sensor_results,
                        timestamp=timestamp
                    )
                    
                    # 添加模块可用性信息
                    result['modules_available'] = {
                        'vision': vision_available,
                        'audio': audio_available,
                        'sensor': sensor_available,
                        'fusion': fusion_available
                    }
                    
                    return result
                    
                except Exception as e:
                    logger.error(f"Fusion analysis failed: {e}")
                    logger.error(traceback.format_exc())
                    # 回退到简单结果
                    return {
                        "timestamp": timestamp,
                        "is_anomaly": False,
                        "error": f"Fusion analysis failed: {e}",
                        "vision_results": vision_results,
                        "audio_results": audio_results,
                        "sensor_results": sensor_results
                    }
            
            # 6. 没有融合引擎时，返回原始结果
            return {
                "timestamp": timestamp,
                "is_anomaly": False,
                "warning": "Fusion engine not available",
                "vision_results": vision_results,
                "audio_results": audio_results,
                "sensor_results": sensor_results,
                "modules_available": {
                    'vision': vision_available,
                    'audio': audio_available,
                    'sensor': sensor_available,
                    'fusion': fusion_available
                }
            }
            
        except Exception as e:
            error_msg = f"Process single frame failed: {e}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            self.status.record_error(error_msg)
            
            return {
                "timestamp": time.time() if timestamp is None else timestamp,
                "is_anomaly": False,
                "error": error_msg,
                "vision_results": None,
                "audio_results": None,
                "sensor_results": None
            }
    
    # ========== 其他实用方法 ==========
    
    def is_initialized(self) -> bool:
        """检查系统是否已初始化"""
        return self._is_initialized
    
    def is_running(self) -> bool:
        """检查系统是否正在运行"""
        return self.status.is_running
    
    def get_config(self) -> SystemConfig:
        """获取系统配置"""
        return self.config
    
    def get_available_modalities(self) -> List[str]:
        """
        获取可用的感知模态
        
        Returns:
            可用模态列表
        """
        modalities = []
        
        if self.status.modules_status.get("vision", False):
            modalities.append("vision")
        if self.status.modules_status.get("audio", False):
            modalities.append("audio")
        if self.status.modules_status.get("sensor", False):
            modalities.append("sensor")
        
        return modalities
    
    def health_check(self) -> Dict[str, Any]:
        """
        健康检查
        
        Returns:
            健康状态报告
        """
        report = {
            "timestamp": time.time(),
            "system_id": safe_get(self.config, 'system_id', 'unknown'),
            "is_initialized": self._is_initialized,
            "is_running": self.status.is_running,
            "uptime_seconds": 0.0,
            "modules": {},
            "performance": {},
            "errors": {}
        }
        
        # 运行时间
        if self.status.start_time is not None:
            report["uptime_seconds"] = time.time() - self.status.start_time
        
        # 模块状态
        report["modules"] = dict(self.status.modules_status)
        
        # 性能统计
        report["performance"] = self.get_performance_stats()
        
        # 错误统计
        report["errors"] = {
            "total_count": self.status.error_count,
            "last_error_time": self.status.last_error_time,
            "last_error_message": self.status.last_error_message
        }
        
        # 回调统计
        report["callbacks"] = {
            "anomaly_callbacks": len(self._anomaly_callbacks),
            "status_callbacks": len(self._status_callbacks),
            "total_unique_callbacks": len(self._callback_ids)
        }
        
        # 网络状态
        report["network"] = {
            "quality": self.status.network_quality
        }
        
        # 检测统计
        report["detection"] = {
            "processed_frames": self.status.processed_frames,
            "detected_anomalies": self.status.detected_anomalies,
            "last_anomaly_time": self.status.last_anomaly_time
        }
        
        return report
