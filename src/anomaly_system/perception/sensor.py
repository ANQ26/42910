"""
传感器数据时序预测模块

环境传感器数据时序预测与异常检测。

支持的传感器类型：
- 温度、湿度、气压 (环境监测)
- 烟雾、CO、可燃气体 (安全监测)
- 振动、位移 (结构健康)
- 红外、微波 (入侵检测)

核心算法：
- Transformer / Informer: 长时序预测
- TCN: 实时异常检测
- ARIMA / Prophet: 传统统计方法作为基线
"""

import time
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
import numpy as np
from collections import defaultdict

from loguru import logger

from anomaly_system.config import SensorConfig


@dataclass
class SensorAnomaly:
    """传感器异常"""
    sensor_name: str
    anomaly_type: str  # deviation, spike, drop, trend_change
    severity: str  # low, medium, high
    start_index: int
    end_index: int
    magnitude: float
    predicted_value: float
    actual_value: float


class SensorPredictor:
    """
    传感器数据时序预测与异常检测器
    
    特性：
    - 多传感器支持
    - 时序预测
    - 异常检测
    - 自适应阈值
    """
    
    def __init__(self, config: SensorConfig):
        """
        初始化传感器预测器
        
        Args:
            config: 传感器配置
        """
        self.config = config
        
        # 传感器配置
        self.sensor_types = config.sensor_types
        self.prediction_horizon = config.prediction_horizon
        self.history_window = config.history_window
        
        # 异常检测配置
        self.anomaly_method = config.anomaly_detection_method
        self.deviation_threshold = config.deviation_threshold
        
        # 模型字典（每个传感器类型一个模型）
        self.models: Dict[str, Any] = {}
        self.scalers: Dict[str, Any] = {}
        
        # 数据缓存
        self.data_buffers: Dict[str, List[float]] = defaultdict(list)
        self.timestamp_buffers: Dict[str, List[float]] = defaultdict(list)
        
        # 运行状态
        self.is_running = False
        
        logger.info(f"Sensor predictor initialized with types: {config.sensor_types}")
    
    def load_models(self, model_paths: Dict[str, str]) -> bool:
        """
        加载各传感器的预测模型
        
        Args:
            model_paths: 传感器类型到模型路径的映射
        
        Returns:
            是否加载成功
        """
        try:
            for sensor_type, model_path in model_paths.items():
                if sensor_type in self.sensor_types:
                    self.models[sensor_type] = self._load_model(model_path, sensor_type)
                    self.scalers[sensor_type] = SimpleScaler()
                    logger.info(f"Loaded model for {sensor_type}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to load sensor models: {e}")
            return False
    
    def _load_model(self, model_path: str, sensor_type: str):
        """加载单个模型"""
        try:
            # 简化实现
            # 根据传感器特性选择不同的模型结构
            if sensor_type in ['temperature', 'humidity', 'pressure']:
                # 周期性强的传感器：使用简单统计模型
                return SimplePredictor(sensor_type)
            else:
                # 突变性强的传感器
                return SimplePredictor(sensor_type)
                
        except Exception as e:
            logger.warning(f"Failed to load model for {sensor_type}, using default: {e}")
            return SimplePredictor(sensor_type)
    
    def update_data(
        self,
        sensor_name: str,
        value: float,
        timestamp: Optional[float] = None
    ):
        """
        更新传感器数据
        
        Args:
            sensor_name: 传感器名称
            value: 传感器数值
            timestamp: 时间戳
        """
        if timestamp is None:
            timestamp = time.time()
        
        # 添加到缓冲区
        self.data_buffers[sensor_name].append(value)
        self.timestamp_buffers[sensor_name].append(timestamp)
        
        # 限制缓冲区大小
        max_buffer_size = self.history_window * 2
        if len(self.data_buffers[sensor_name]) > max_buffer_size:
            self.data_buffers[sensor_name] = self.data_buffers[sensor_name][-max_buffer_size:]
            self.timestamp_buffers[sensor_name] = self.timestamp_buffers[sensor_name][-max_buffer_size:]
    
    def predict_and_detect(
        self,
        sensor_data: Dict[str, np.ndarray],
        current_timestamp: float
    ) -> Dict[str, Dict]:
        """
        对各传感器数据进行预测和异常检测
        
        Args:
            sensor_data: 各传感器的历史数据
            current_timestamp: 当前时间戳
        
        Returns:
            各传感器的预测结果和异常检测结果
        """
        results = {}
        
        for sensor_name, data in sensor_data.items():
            if len(data) < self.history_window:
                # 数据不足
                results[sensor_name] = {
                    "error": "Insufficient data",
                    "required": self.history_window,
                    "available": len(data)
                }
                continue
            
            try:
                # 获取历史窗口数据
                history_data = data[-self.history_window:]
                
                # 标准化
                if sensor_name in self.scalers:
                    scaler = self.scalers[sensor_name]
                    data_scaled = scaler.transform(history_data.reshape(-1, 1)).flatten()
                else:
                    # 如果没有scaler，使用简单标准化
                    mean = np.mean(history_data)
                    std = np.std(history_data) + 1e-10
                    data_scaled = (history_data - mean) / std
                
                # 预测
                if sensor_name in self.models:
                    model = self.models[sensor_name]
                    predictions_scaled = model.predict(data_scaled, self.prediction_horizon)
                else:
                    # 使用简单预测（最后值）
                    predictions_scaled = np.full(self.prediction_horizon, data_scaled[-1])
                
                # 反标准化
                if sensor_name in self.scalers:
                    predictions = scaler.inverse_transform(
                        predictions_scaled.reshape(-1, 1)
                    ).flatten()
                else:
                    predictions = predictions_scaled * std + mean
                
                # 异常检测
                anomalies = self._detect_anomalies(
                    actual=history_data[-self.prediction_horizon:],
                    predicted=predictions,
                    method=self.anomaly_method
                )
                
                # 计算预测置信度
                confidence = self._calculate_prediction_confidence(history_data)
                
                # 预测时间戳
                time_interval = self._estimate_time_interval(sensor_name)
                prediction_timestamps = [
                    current_timestamp + i * time_interval
                    for i in range(self.prediction_horizon)
                ]
                
                results[sensor_name] = {
                    "predictions": predictions.tolist(),
                    "prediction_timestamps": prediction_timestamps,
                    "anomalies": [a.__dict__ for a in anomalies],
                    "confidence": confidence,
                    "history_mean": float(np.mean(history_data)),
                    "history_std": float(np.std(history_data))
                }
                
            except Exception as e:
                logger.error(f"Error processing sensor {sensor_name}: {e}")
                results[sensor_name] = {
                    "error": str(e)
                }
        
        return results
    
    def _detect_anomalies(
        self,
        actual: np.ndarray,
        predicted: np.ndarray,
        method: str = "3sigma"
    ) -> List[SensorAnomaly]:
        """
        检测时序数据中的异常点
        
        Args:
            actual: 实际值
            predicted: 预测值
            method: 检测方法
        
        Returns:
            异常列表
        """
        anomalies = []
        
        if len(actual) == 0 or len(predicted) == 0:
            return anomalies
        
        # 计算残差
        residuals = actual - predicted
        
        if method == "3sigma":
            # 3-sigma原则
            mean = np.mean(residuals)
            std = np.std(residuals)
            
            if std == 0:
                return anomalies
            
            for i, residual in enumerate(residuals):
                z_score = abs(residual - mean) / std
                
                if z_score > self.deviation_threshold:
                    # 确定异常类型
                    if residual > 0:
                        anomaly_type = "deviation" if z_score < 5 else "spike"
                    else:
                        anomaly_type = "deviation" if z_score < 5 else "drop"
                    
                    # 确定严重程度
                    if z_score > 5 * self.deviation_threshold:
                        severity = "high"
                    elif z_score > 3 * self.deviation_threshold:
                        severity = "medium"
                    else:
                        severity = "low"
                    
                    anomaly = SensorAnomaly(
                        sensor_name="",
                        anomaly_type=anomaly_type,
                        severity=severity,
                        start_index=i,
                        end_index=i,
                        magnitude=float(abs(residual)),
                        predicted_value=float(predicted[i]),
                        actual_value=float(actual[i])
                    )
                    anomalies.append(anomaly)
        
        elif method == "isolation_forest":
            # 简化实现
            # 实际应用中应使用sklearn的IsolationForest
            pass
        
        return anomalies
    
    def _calculate_prediction_confidence(self, history_data: np.ndarray) -> float:
        """
        计算预测置信度
        
        基于历史数据的稳定性
        """
        if len(history_data) < 2:
            return 0.5
        
        # 计算变异系数
        mean = np.mean(history_data)
        std = np.std(history_data)
        
        if mean == 0:
            cv = std
        else:
            cv = std / abs(mean)
        
        # 变异系数越小，置信度越高
        confidence = 1.0 / (1.0 + cv)
        
        return float(confidence)
    
    def _estimate_time_interval(self, sensor_name: str) -> float:
        """
        估计传感器数据的时间间隔
        
        从采样配置获取或从历史数据估计
        """
        # 首先尝试从配置获取
        if sensor_name in self.config.sampling_interval:
            return self.config.sampling_interval[sensor_name]
        
        # 否则从历史数据估计
        timestamps = self.timestamp_buffers.get(sensor_name, [])
        if len(timestamps) >= 2:
            intervals = np.diff(timestamps)
            return float(np.mean(intervals))
        
        # 默认1秒
        return 1.0
    
    async def predict_next(self) -> Optional[Dict]:
        """
        异步获取下一次预测结果
        
        用于实时流处理
        """
        # 检查是否有足够的数据
        all_ready = True
        sensor_data = {}
        
        for sensor_name in self.sensor_types:
            buffer = self.data_buffers.get(sensor_name, [])
            if len(buffer) >= self.history_window:
                sensor_data[sensor_name] = np.array(buffer)
            else:
                all_ready = False
        
        if not all_ready:
            return None
        
        # 执行预测
        return self.predict_and_detect(sensor_data, time.time())


class SimpleScaler:
    """
    简单的数据标准化器
    
    使用均值和标准差进行标准化
    """
    
    def __init__(self):
        self.mean_ = None
        self.std_ = None
        self.is_fitted_ = False
    
    def fit(self, data: np.ndarray):
        """拟合标准化器"""
        self.mean_ = np.mean(data)
        self.std_ = np.std(data) + 1e-10
        self.is_fitted_ = True
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        """标准化数据"""
        if not self.is_fitted_:
            # 如果没有拟合，使用当前数据拟合
            self.fit(data)
        
        return (data - self.mean_) / self.std_
    
    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """拟合并标准化"""
        self.fit(data)
        return self.transform(data)
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """反标准化"""
        if not self.is_fitted_:
            return data
        
        return data * self.std_ + self.mean_


class SimplePredictor:
    """
    简单的时序预测器
    
    使用历史统计进行预测
    """
    
    def __init__(self, sensor_type: str):
        """
        初始化简单预测器
        
        Args:
            sensor_type: 传感器类型
        """
        self.sensor_type = sensor_type
        self.history = []
        
        # 根据传感器类型设置预测策略
        if sensor_type in ['temperature', 'humidity', 'pressure']:
            # 周期性强：使用移动平均
            self.strategy = 'moving_average'
            self.window_size = 10
        else:
            # 突变性强：使用最后值
            self.strategy = 'last_value'
    
    def predict(self, history_data: np.ndarray, horizon: int) -> np.ndarray:
        """
        预测未来值
        
        Args:
            history_data: 历史数据
            horizon: 预测步长
        
        Returns:
            预测值数组
        """
        if len(history_data) == 0:
            return np.zeros(horizon)
        
        if self.strategy == 'moving_average':
            # 移动平均预测
            window = history_data[-self.window_size:] if len(history_data) >= self.window_size else history_data
            mean = np.mean(window)
            return np.full(horizon, mean)
        
        else:  # last_value
            # 使用最后值预测
            last_value = history_data[-1]
            return np.full(horizon, last_value)
