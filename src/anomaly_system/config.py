"""
系统配置模块

定义系统的所有配置参数和默认值。
"""

import os
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json


@dataclass
class VisionConfig:
    """视觉检测配置"""
    
    # 模型配置
    model_size: str = "nano"  # nano, small, medium
    input_size: int = 320
    confidence_threshold: float = 0.25
    nms_threshold: float = 0.45
    
    # 复杂环境增强
    enable_low_light_enhance: bool = True
    enable_dehaze: bool = True
    enable_denoise: bool = True
    
    # 检测类别
    target_classes: List[str] = field(default_factory=lambda: [
        "person", "car", "fire", "smoke", "fall", "intruder"
    ])
    
    # 硬件配置
    device: str = "cpu"
    use_tensorrt: bool = False
    use_openvino: bool = False
    num_threads: int = 4


@dataclass
class AudioConfig:
    """音频分析配置"""
    
    # 音频参数
    sample_rate: int = 16000
    frame_duration: float = 0.5  # 秒
    n_mfcc: int = 13
    n_mels: int = 64
    f_max: int = 8000
    
    # 异常检测
    anomaly_threshold: float = 0.5
    adaptation_rate: float = 0.01
    window_size: int = 100
    
    # 事件类型
    event_types: List[str] = field(default_factory=lambda: [
        "glass_break", "scream", "explosion", "fire_alarm", 
        "smoke_alarm", "suspicious_sound"
    ])
    
    # 静音检测
    silence_threshold_db: float = -40.0


@dataclass
class SensorConfig:
    """传感器配置"""
    
    # 支持的传感器类型
    sensor_types: List[str] = field(default_factory=lambda: [
        "temperature", "humidity", "pressure", "smoke", "co", 
        "vibration", "motion", "light"
    ])
    
    # 预测配置
    prediction_horizon: int = 10  # 预测未来时间步
    history_window: int = 50  # 使用历史时间步
    
    # 异常检测
    anomaly_detection_method: str = "3sigma"  # 3sigma, isolation_forest, autoencoder
    deviation_threshold: float = 3.0  # 3 sigma
    
    # 采样配置
    sampling_interval: Dict[str, float] = field(default_factory=lambda: {
        "temperature": 1.0,  # 秒
        "humidity": 1.0,
        "pressure": 5.0,
        "smoke": 0.5,
        "co": 0.5,
        "vibration": 0.1,
        "motion": 0.2,
        "light": 1.0
    })


@dataclass
class MultimodalFusionConfig:
    """多模态融合配置"""
    
    # 融合策略
    fusion_strategy: str = "attention"  # simple, attention, transformer
    
    # 模态权重（简单加权融合时使用）
    modality_weights: Dict[str, float] = field(default_factory=lambda: {
        "vision": 0.4,
        "audio": 0.3,
        "sensor": 0.3
    })
    
    # 注意力融合配置
    attention_config: Dict[str, Any] = field(default_factory=lambda: {
        "hidden_dim": 256,
        "num_heads": 4,
        "dropout": 0.1
    })
    
    # Transformer融合配置
    transformer_config: Dict[str, Any] = field(default_factory=lambda: {
        "d_model": 256,
        "nhead": 4,
        "num_layers": 2,
        "dim_feedforward": 512
    })
    
    # 风险等级配置
    risk_levels: Dict[str, Dict] = field(default_factory=lambda: {
        "low": {"threshold": 0.3, "action": "monitor"},
        "medium": {"threshold": 0.6, "action": "alert"},
        "high": {"threshold": 0.9, "action": "alarm"}
    })
    
    # 上下文管理
    context_window: int = 300  # 秒，5分钟
    max_history: int = 100  # 事件数量


@dataclass
class ModelOptimizationConfig:
    """模型优化配置（小样本微调、知识蒸馏、量化）"""
    
    # 小样本微调
    finetune_method: str = "lora"  # lora, prototypical, maml
    support_set_size: int = 5  # N-way K-shot
    
    # LoRA配置
    lora_config: Dict[str, Any] = field(default_factory=lambda: {
        "r": 8,
        "alpha": 16,
        "dropout": 0.05,
        "target_modules": ["query", "value"]
    })
    
    # 知识蒸馏
    distillation_temperature: float = 4.0
    distillation_alpha: float = 0.7  # 软标签权重
    
    # 量化
    quantization_type: str = "dynamic"  # dynamic, static, qat
    target_bits: int = 8
    
    # 动态路由
    routing_threshold: float = 0.8  # 置信度阈值，低于此值使用大模型


@dataclass
class RAGConfig:
    """RAG知识库配置"""
    
    # 本地RAG
    local_index_path: str = "./data/rag_index"
    embedding_model: str = "all-MiniLM-L6-v2"
    index_type: str = "hnsw"  # hnsw, flat
    
    # 检索配置
    top_k: int = 5
    local_confidence_threshold: float = 0.7
    
    # 云端RAG
    cloud_enabled: bool = False
    cloud_api_endpoint: str = ""
    cloud_api_key: str = ""
    cloud_model: str = "gpt-3.5-turbo"
    
    # 缓存配置
    cache_ttl: int = 86400  # 秒，24小时
    
    # 知识库分类
    knowledge_categories: List[str] = field(default_factory=lambda: [
        "safety_regulations",  # 安全规范
        "emergency_plans",      # 应急预案
        "historical_cases",     # 历史案例
        "cloud_analysis"        # 云端分析缓存
    ])


@dataclass
class CompressionConfig:
    """数据压缩配置"""
    
    # 压缩级别
    compression_level: str = "medium"  # low, medium, high
    
    # 视频压缩
    video_quality: Dict[str, int] = field(default_factory=lambda: {
        "low": 28,    # 低质量，高压缩
        "medium": 23, # 中等质量
        "high": 18    # 高质量，低压缩
    })
    video_codec: str = "hevc"  # hevc, h264
    
    # 音频压缩
    audio_bitrate: Dict[str, int] = field(default_factory=lambda: {
        "low": 128,
        "medium": 96,
        "high": 64
    })
    audio_codec: str = "opus"
    
    # 传感器数据压缩
    sensor_precision: Dict[str, int] = field(default_factory=lambda: {
        "low": 4,    # 高
        "medium": 3, # 中
        "high": 2    # 低精度
    })
    normal_downsample_rate: int = 10
    anomaly_neighbor_frames: int = 5  # 异常点前后保留的帧数


@dataclass
class TransmissionConfig:
    """数据传输配置"""
    
    # 服务器配置
    server_url: str = "https://api.example.com/upload"
    api_key: str = ""
    
    # 传输策略
    max_retries: int = 5
    retry_delay: int = 2  # 秒，初始延迟
    timeout: int = 30  # 秒
    
    # 弱网适配
    network_check_interval: int = 60  # 秒
    
    # 网络质量对应的传输策略
    network_strategies: Dict[str, Dict] = field(default_factory=lambda: {
        "good": {
            "upload_vision": True,
            "upload_audio": True,
            "upload_sensor": True,
            "vision_quality": "full"
        },
        "poor": {
            "upload_vision": True,
            "upload_audio": False,
            "upload_sensor": True,
            "vision_quality": "keyframes"
        },
        "very_poor": {
            "upload_vision": False,
            "upload_audio": False,
            "upload_sensor": True,
            "vision_quality": "none"
        }
    })
    
    # 加密配置
    encryption_enabled: bool = True
    encryption_key: Optional[str] = None


@dataclass
class SystemConfig:
    """系统整体配置"""
    
    # 系统标识
    system_id: str = "anomaly-intel-001"
    location: str = "default_location"
    
    # 运行模式
    mode: str = "edge"  # edge, cloud, hybrid
    
    # 日志配置
    log_level: str = "INFO"
    log_file: Optional[str] = "./logs/anomaly_system.log"
    log_max_size: int = 10 * 1024 * 1024  # 10MB
    log_backup_count: int = 5
    
    # 数据存储
    data_dir: str = "./data"
    raw_data_dir: str = "./data/raw"
    processed_data_dir: str = "./data/processed"
    model_dir: str = "./models"
    
    # 预警配置
    alert_enabled: bool = True
    alert_channels: List[str] = field(default_factory=lambda: [
        "local_sound", "local_light", "http_callback"
    ])
    alert_callback_url: Optional[str] = None
    
    # 各模块配置
    vision: VisionConfig = field(default_factory=VisionConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    sensor: SensorConfig = field(default_factory=SensorConfig)
    fusion: MultimodalFusionConfig = field(default_factory=MultimodalFusionConfig)
    optimization: ModelOptimizationConfig = field(default_factory=ModelOptimizationConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    transmission: TransmissionConfig = field(default_factory=TransmissionConfig)
    
    def __post_init__(self):
        """初始化后处理"""
        # 创建必要的目录
        self._ensure_directories()
    
    def _ensure_directories(self):
        """确保所有必要的目录存在"""
        directories = [
            self.data_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.model_dir,
            self.rag.local_index_path,
            os.path.dirname(self.log_file) if self.log_file else None
        ]
        
        for directory in directories:
            if directory:
                Path(directory).mkdir(parents=True, exist_ok=True)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "SystemConfig":
        """从字典创建配置"""
        # 处理嵌套配置
        vision_config = VisionConfig(**config_dict.pop("vision", {}))
        audio_config = AudioConfig(**config_dict.pop("audio", {}))
        sensor_config = SensorConfig(**config_dict.pop("sensor", {}))
        fusion_config = MultimodalFusionConfig(**config_dict.pop("fusion", {}))
        optimization_config = ModelOptimizationConfig(**config_dict.pop("optimization", {}))
        rag_config = RAGConfig(**config_dict.pop("rag", {}))
        compression_config = CompressionConfig(**config_dict.pop("compression", {}))
        transmission_config = TransmissionConfig(**config_dict.pop("transmission", {}))
        
        return cls(
            vision=vision_config,
            audio=audio_config,
            sensor=sensor_config,
            fusion=fusion_config,
            optimization=optimization_config,
            rag=rag_config,
            compression=compression_config,
            transmission=transmission_config,
            **config_dict
        )
    
    @classmethod
    def from_file(cls, config_path: str) -> "SystemConfig":
        """从配置文件加载"""
        config_path = Path(config_path)
        
        if config_path.suffix == ".json":
            with open(config_path, "r", encoding="utf-8") as f:
                config_dict = json.load(f)
        elif config_path.suffix in [".yaml", ".yml"]:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                config_dict = yaml.safe_load(f)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")
        
        return cls.from_dict(config_dict)
    
    def to_file(self, config_path: str):
        """保存配置到文件"""
        config_path = Path(config_path)
        config_dict = self.to_dict()
        
        if config_path.suffix == ".json":
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)
        elif config_path.suffix in [".yaml", ".yml"]:
            import yaml
            with open(config_path, "w", encoding="utf-8") as f:
                yaml.dump(config_dict, f, allow_unicode=True, default_flow_style=False)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")


def get_default_config() -> SystemConfig:
    """获取默认配置"""
    return SystemConfig()


def load_config(config_path: Optional[str] = None) -> SystemConfig:
    """
    加载配置
    
    优先级：
    1. 指定的配置文件
    2. 环境变量 ANOMALY_CONFIG_PATH
    3. 默认配置
    """
    if config_path is None:
        config_path = os.environ.get("ANOMALY_CONFIG_PATH")
    
    if config_path and Path(config_path).exists():
        return SystemConfig.from_file(config_path)
    
    return get_default_config()
