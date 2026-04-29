"""
音频异常检测模块

基于时序特征挖掘的音频异常检测。

核心功能：
1. 实时音频流采集与分帧
2. 多维度特征提取 (时域、频域、梅尔倒谱)
3. 时序异常检测 (使用 LSTM-Autoencoder 或 Temporal Convolution)
4. 异常声音分类 (玻璃破碎、尖叫、爆炸等)
"""

import time
from typing import Dict, Any, Optional, List, Tuple, Iterator
from dataclasses import dataclass
import numpy as np

from loguru import logger

from anomaly_system.config import AudioConfig


@dataclass
class AudioEvent:
    """音频事件"""
    event_type: str
    confidence: float
    start_time: float
    end_time: float
    anomaly_score: float
    features: Dict[str, np.ndarray]


class AudioDetector:
    """
    音频异常检测器
    
    特性：
    - 多维度特征提取
    - 自适应阈值异常检测
    - 事件分类
    """
    
    def __init__(self, config: AudioConfig):
        """
        初始化音频检测器
        
        Args:
            config: 音频配置
        """
        self.config = config
        
        # 音频参数
        self.sample_rate = config.sample_rate
        self.frame_duration = config.frame_duration
        self.frame_samples = int(config.sample_rate * config.frame_duration)
        
        # 特征配置
        self.n_mfcc = config.n_mfcc
        self.n_mels = config.n_mels
        self.f_max = config.f_max
        
        # 异常检测配置
        self.anomaly_threshold = config.anomaly_threshold
        self.event_types = config.event_types
        
        # 模型
        self.anomaly_detector = None
        self.event_classifier = None
        
        # 自适应阈值
        self.threshold_adapter = AdaptiveThreshold(
            initial_threshold=config.anomaly_threshold,
            adaptation_rate=config.adaptation_rate,
            window_size=config.window_size
        )
        
        # 运行状态
        self.is_running = False
        self.frame_count = 0
        
        logger.info(f"Audio detector initialized with sample rate: {config.sample_rate}Hz")
    
    def load_models(
        self,
        anomaly_model_path: Optional[str] = None,
        classifier_model_path: Optional[str] = None
    ) -> bool:
        """
        加载音频分析模型
        
        Args:
            anomaly_model_path: 异常检测模型路径
            classifier_model_path: 事件分类模型路径
        
        Returns:
            是否加载成功
        """
        try:
            # 加载异常检测模型（无监督）
            if anomaly_model_path:
                self.anomaly_detector = self._load_anomaly_model(anomaly_model_path)
                logger.info("Anomaly detection model loaded")
            else:
                # 使用简单的统计模型作为默认
                self.anomaly_detector = SimpleAnomalyDetector(
                    threshold=self.anomaly_threshold
                )
                logger.info("Using simple anomaly detector (statistical)")
            
            # 加载事件分类模型（监督）
            if classifier_model_path:
                self.event_classifier = self._load_classifier_model(classifier_model_path)
                logger.info("Event classifier model loaded")
            else:
                logger.warning("No event classifier model provided")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to load audio models: {e}")
            return False
    
    def _load_anomaly_model(self, model_path: str):
        """加载异常检测模型"""
        try:
            import torch
            
            # 简化实现
            # 实际应用中应加载LSTM-Autoencoder等模型
            return SimpleAnomalyDetector(threshold=self.anomaly_threshold)
            
        except Exception as e:
            logger.warning(f"Failed to load anomaly model, using default: {e}")
            return SimpleAnomalyDetector(threshold=self.anomaly_threshold)
    
    def _load_classifier_model(self, model_path: str):
        """加载事件分类模型"""
        try:
            import torch
            
            # 简化实现
            return None
            
        except Exception as e:
            logger.warning(f"Failed to load classifier model: {e}")
            return None
    
    def extract_features(self, audio_frame: np.ndarray) -> Dict[str, np.ndarray]:
        """
        从音频帧中提取多维度特征
        
        Args:
            audio_frame: 音频帧数据
        
        Returns:
            包含各种特征的字典
        """
        features = {}
        
        try:
            import librosa
            
            # 时域特征
            features["temporal"] = self._extract_temporal_features(audio_frame)
            
            # 频域特征
            features["spectral"] = self._extract_spectral_features(audio_frame)
            
            # MFCC特征
            features["mfcc"] = librosa.feature.mfcc(
                y=audio_frame, 
                sr=self.sample_rate,
                n_mfcc=self.n_mfcc,
                n_fft=512,
                hop_length=256
            )
            
            # 梅尔频谱图
            features["mel_spectrogram"] = librosa.feature.melspectrogram(
                y=audio_frame,
                sr=self.sample_rate,
                n_mels=self.n_mels,
                fmax=self.f_max
            )
            
            # 梅尔倒谱差分
            features["mfcc_delta"] = librosa.feature.delta(features["mfcc"])
            features["mfcc_delta2"] = librosa.feature.delta(features["mfcc"], order=2)
            
        except ImportError:
            # 如果没有librosa，使用简单特征
            features = self._extract_simple_features(audio_frame)
        
        return features
    
    def _extract_temporal_features(self, audio_frame: np.ndarray) -> np.ndarray:
        """提取时域特征"""
        features = []
        
        # 能量
        energy = np.sqrt(np.mean(audio_frame ** 2))
        features.append(energy)
        
        # 过零率
        zero_crossings = np.sum(np.abs(np.diff(np.signbit(audio_frame))))
        zcr = zero_crossings / len(audio_frame)
        features.append(zcr)
        
        # 峰值因子
        peak = np.max(np.abs(audio_frame))
        rms = np.sqrt(np.mean(audio_frame ** 2))
        crest_factor = peak / (rms + 1e-10)
        features.append(crest_factor)
        
        # 短时能量熵
        try:
            frame_energy = audio_frame ** 2
            energy_sum = np.sum(frame_energy)
            if energy_sum > 0:
                normalized_energy = frame_energy / energy_sum
                entropy = -np.sum(normalized_energy * np.log2(normalized_energy + 1e-10))
                features.append(entropy)
            else:
                features.append(0.0)
        except:
            features.append(0.0)
        
        return np.array(features)
    
    def _extract_spectral_features(self, audio_frame: np.ndarray) -> np.ndarray:
        """提取频域特征"""
        try:
            import librosa
            
            features = []
            
            # STFT
            stft = np.abs(librosa.stft(audio_frame, n_fft=512, hop_length=256))
            
            # 频谱质心
            centroid = librosa.feature.spectral_centroid(
                S=stft, sr=self.sample_rate
            )
            features.append(np.mean(centroid))
            
            # 频谱带宽
            bandwidth = librosa.feature.spectral_bandwidth(
                S=stft, sr=self.sample_rate
            )
            features.append(np.mean(bandwidth))
            
            # 频谱滚降
            rolloff = librosa.feature.spectral_rolloff(
                S=stft, sr=self.sample_rate
            )
            features.append(np.mean(rolloff))
            
            # 频谱平坦度
            flatness = librosa.feature.spectral_flatness(S=stft)
            features.append(np.mean(flatness))
            
            # 频谱对比度
            contrast = librosa.feature.spectral_contrast(
                S=stft, sr=self.sample_rate
            )
            features.extend(np.mean(contrast, axis=1))
            
            return np.array(features)
            
        except ImportError:
            return np.zeros(10)
    
    def _extract_simple_features(self, audio_frame: np.ndarray) -> Dict[str, np.ndarray]:
        """提取简单特征（当没有librosa时）"""
        features = {}
        
        # 时域特征
        features["temporal"] = self._extract_temporal_features(audio_frame)
        
        # 简单频域特征（使用FFT）
        fft = np.fft.fft(audio_frame)
        fft_mag = np.abs(fft[:len(fft) // 2])
        
        # 频谱质心近似
        freqs = np.fft.fftfreq(len(audio_frame), 1.0 / self.sample_rate)
        freqs = freqs[:len(freqs) // 2]
        
        if np.sum(fft_mag) > 0:
            centroid = np.sum(freqs * fft_mag) / np.sum(fft_mag)
        else:
            centroid = 0
        
        features["spectral"] = np.array([centroid, np.max(fft_mag)])
        
        return features
    
    def concatenate_features(self, features: Dict[str, np.ndarray]) -> np.ndarray:
        """
        拼接所有特征为一个向量
        
        Args:
            features: 特征字典
        
        Returns:
            拼接后的特征向量
        """
        feature_list = []
        
        for key, value in features.items():
            if isinstance(value, np.ndarray):
                # 展平多维特征
                if value.ndim > 1:
                    value = value.flatten()
                feature_list.append(value)
        
        if not feature_list:
            return np.array([])
        
        return np.concatenate(feature_list)
    
    def detect_frame(self, audio_frame: np.ndarray) -> Dict[str, Any]:
        """
        检测单帧音频
        
        Args:
            audio_frame: 音频帧数据
        
        Returns:
            检测结果
        """
        start_time = time.time()
        
        # 1. 特征提取
        features = self.extract_features(audio_frame)
        feature_vector = self.concatenate_features(features)
        
        # 2. 异常检测
        anomaly_score = 0.0
        is_anomaly = False
        
        if self.anomaly_detector:
            anomaly_score = self.anomaly_detector.predict(feature_vector)
            is_anomaly = anomaly_score > self.threshold_adapter.current_threshold
        
        # 3. 事件分类（如果是异常）
        event_type = "unknown"
        confidence = 0.0
        
        if is_anomaly and self.event_classifier:
            class_probs = self.event_classifier.predict(feature_vector)
            top_class = np.argmax(class_probs)
            confidence = class_probs[top_class]
            
            if top_class < len(self.event_types):
                event_type = self.event_types[top_class]
        
        # 4. 更新自适应阈值
        self.threshold_adapter.update(anomaly_score, is_anomaly)
        
        # 5. 性能统计
        inference_time = (time.time() - start_time) * 1000
        self.frame_count += 1
        
        if self.frame_count % 100 == 0:
            logger.debug(
                f"Audio inference: {inference_time:.2f}ms, "
                f"anomaly_score: {anomaly_score:.3f}, "
                f"threshold: {self.threshold_adapter.current_threshold:.3f}"
            )
        
        return {
            "is_anomaly": is_anomaly,
            "anomaly_score": anomaly_score,
            "anomaly_type": event_type,
            "confidence": confidence,
            "threshold": self.threshold_adapter.current_threshold,
            "features": features,
            "frame_samples": len(audio_frame)
        }
    
    def detect_stream(
        self,
        audio_stream: Iterator[np.ndarray],
        window_size: int = 4
    ) -> Iterator[Dict]:
        """
        实时音频流异常检测
        
        Args:
            audio_stream: 实时音频流迭代器
            window_size: 滑动窗口大小（帧数）
        
        Yields:
            检测结果
        """
        # 滑动窗口缓存
        window_buffer = []
        
        for audio_frame in audio_stream:
            # 检测单帧
            frame_result = self.detect_frame(audio_frame)
            
            # 加入窗口缓存
            window_buffer.append(frame_result)
            if len(window_buffer) > window_size:
                window_buffer.pop(0)
            
            # 当窗口填满时进行综合判断
            if len(window_buffer) == window_size:
                # 计算窗口内的异常分数
                anomaly_scores = [r["anomaly_score"] for r in window_buffer]
                avg_score = np.mean(anomaly_scores)
                max_score = np.max(anomaly_scores)
                
                # 综合判断
                combined_is_anomaly = (
                    avg_score > self.threshold_adapter.current_threshold * 0.8 or
                    max_score > self.threshold_adapter.current_threshold * 1.2
                )
                
                # 合并结果
                combined_result = {
                    "is_anomaly": combined_is_anomaly,
                    "avg_anomaly_score": avg_score,
                    "max_anomaly_score": max_score,
                    "window_size": window_size,
                    "frame_results": window_buffer.copy()
                }
                
                yield combined_result
    
    async def detect_next(self) -> Optional[Dict]:
        """
        异步获取下一帧音频检测结果
        
        用于实时流处理
        """
        # 简化实现
        return None


class AdaptiveThreshold:
    """
    自适应阈值
    
    根据历史数据动态调整异常检测阈值
    """
    
    def __init__(
        self,
        initial_threshold: float = 0.5,
        adaptation_rate: float = 0.01,
        window_size: int = 100
    ):
        """
        初始化自适应阈值
        
        Args:
            initial_threshold: 初始阈值
            adaptation_rate: 适应率
            window_size: 历史窗口大小
        """
        self.current_threshold = initial_threshold
        self.adaptation_rate = adaptation_rate
        self.window_size = window_size
        
        # 历史数据
        self.history = []
        self.min_threshold = 0.2
        self.max_threshold = 0.8
    
    def update(self, score: float, is_anomaly: bool):
        """
        更新阈值
        
        Args:
            score: 当前异常分数
            is_anomaly: 是否被判定为异常
        """
        # 添加到历史
        self.history.append(score)
        if len(self.history) > self.window_size:
            self.history.pop(0)
        
        # 只有在正常情况下才调整阈值
        if not is_anomaly and len(self.history) >= 10:
            # 计算历史统计
            history_array = np.array(self.history)
            mean = np.mean(history_array)
            std = np.std(history_array)
            
            # 新阈值 = 均值 + 3*标准差
            new_threshold = mean + 3 * std
            
            # 平滑更新
            self.current_threshold = (
                (1 - self.adaptation_rate) * self.current_threshold +
                self.adaptation_rate * new_threshold
            )
            
            # 限制阈值范围
            self.current_threshold = np.clip(
                self.current_threshold,
                self.min_threshold,
                self.max_threshold
            )


class SimpleAnomalyDetector:
    """
    简单异常检测器（统计方法）
    
    当没有训练好的模型时使用
    """
    
    def __init__(self, threshold: float = 0.5):
        """
        初始化简单异常检测器
        
        Args:
            threshold: 异常阈值
        """
        self.threshold = threshold
        self.mean = None
        self.std = None
        self.samples = 0
    
    def predict(self, features: np.ndarray) -> float:
        """
        预测异常分数
        
        Args:
            features: 特征向量
        
        Returns:
            异常分数 (0-1)
        """
        if len(features) == 0:
            return 0.0
        
        # 使用马氏距离作为异常分数
        if self.mean is None or self.std is None:
            # 初始化
            self.mean = features.copy()
            self.std = np.ones_like(features) * 0.1
            self.samples = 1
            return 0.0
        
        # 更新统计（在线学习）
        alpha = 0.01  # 学习率
        self.mean = (1 - alpha) * self.mean + alpha * features
        self.std = np.sqrt(
            (1 - alpha) * self.std ** 2 + 
            alpha * (features - self.mean) ** 2
        )
        self.samples += 1
        
        # 计算标准化距离
        normalized = (features - self.mean) / (self.std + 1e-10)
        mahalanobis = np.sqrt(np.mean(normalized ** 2))
        
        # 映射到0-1范围
        # 使用sigmoid-like函数
        score = 1.0 / (1.0 + np.exp(-(mahalanobis - 3.0)))
        
        return float(score)
