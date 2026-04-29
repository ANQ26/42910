"""
多模态特征融合引擎

融合策略：
1. 早期融合：特征级融合
2. 中期融合：决策级融合
3. 晚期融合：结果级融合

支持的融合架构：
- 简单加权融合
- 注意力机制融合
- Transformer跨模态融合
"""

import time
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
import numpy as np
from collections import defaultdict

from loguru import logger

from anomaly_system.config import MultimodalFusionConfig


@dataclass
class FusionResult:
    """融合结果"""
    timestamp: float
    is_anomaly: bool
    event_type: str
    risk_level: str
    overall_anomaly_score: float
    modality_scores: Dict[str, float]
    context_analysis: Dict[str, Any]
    recommended_action: str
    raw_results: Dict[str, Any]


class MultimodalFusionEngine:
    """
    多模态特征融合与异常事件研判引擎
    
    特性：
    - 多种融合策略
    - 智能风险评估
    - 上下文关联分析
    """
    
    def __init__(self, config: MultimodalFusionConfig):
        """
        初始化融合引擎
        
        Args:
            config: 多模态融合配置
        """
        self.config = config
        
        # 融合策略
        self.fusion_strategy = config.fusion_strategy
        
        # 模态权重
        self.modality_weights = config.modality_weights.copy()
        
        # 风险等级配置
        self.risk_levels = config.risk_levels.copy()
        
        # 上下文管理
        self.context_manager = ContextManager(
            max_history=config.max_history,
            time_window=config.context_window
        )
        
        # 融合模型（简化实现）
        self.fusion_model = self._create_fusion_model()
        
        logger.info(f"Multimodal fusion engine initialized with strategy: {config.fusion_strategy}")
    
    def _create_fusion_model(self):
        """
        创建融合模型
        
        根据配置选择不同的融合策略
        """
        if self.fusion_strategy == 'simple':
            return SimpleWeightedFusion(self.modality_weights)
        elif self.fusion_strategy == 'attention':
            return AttentionFusion(
                hidden_dim=self.config.attention_config['hidden_dim'],
                num_heads=self.config.attention_config['num_heads']
            )
        else:  # transformer
            return TransformerFusion(
                d_model=self.config.transformer_config['d_model'],
                nhead=self.config.transformer_config['nhead'],
                num_layers=self.config.transformer_config['num_layers']
            )
    
    def fuse_and_analyze(
        self,
        vision_results: Optional[List[Dict]] = None,
        audio_results: Optional[Dict] = None,
        sensor_results: Optional[Dict[str, Dict]] = None,
        timestamp: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        融合多模态结果并进行异常事件研判
        
        Args:
            vision_results: 视觉检测结果
            audio_results: 音频分析结果
            sensor_results: 传感器分析结果
            timestamp: 当前时间戳
        
        Returns:
            融合后的异常事件分析结果
        """
        if timestamp is None:
            timestamp = time.time()
        
        # 1. 提取各模态的特征和异常分数
        modality_features = {}
        anomaly_scores = {}
        
        # 视觉模态
        if vision_results:
            vision_features = self._extract_vision_features(vision_results)
            modality_features['vision'] = vision_features
            anomaly_scores['vision'] = self._calculate_vision_anomaly_score(vision_results)
        
        # 音频模态
        if audio_results:
            audio_features = self._extract_audio_features(audio_results)
            modality_features['audio'] = audio_features
            anomaly_scores['audio'] = audio_results.get('anomaly_score', 0.0)
        
        # 传感器模态
        if sensor_results:
            sensor_features = self._extract_sensor_features(sensor_results)
            modality_features['sensor'] = sensor_features
            anomaly_scores['sensor'] = self._calculate_sensor_anomaly_score(sensor_results)
        
        # 2. 多模态融合
        if self.fusion_strategy == 'simple':
            # 简单加权融合
            overall_anomaly_score = self.fusion_model.fuse(anomaly_scores)
        else:
            # 更复杂的融合策略
            # 简化实现：使用分数融合
            overall_anomaly_score = self._calculate_overall_score(
                anomaly_scores,
                list(modality_features.keys())
            )
        
        # 3. 风险等级研判
        risk_level = self._assess_risk_level(overall_anomaly_score)
        
        # 4. 事件类型识别
        event_type = self._identify_event_type(
            vision_results, audio_results, sensor_results
        )
        
        # 5. 上下文分析（时序关联）
        context_analysis = self.context_manager.analyze(
            current_event={
                'timestamp': timestamp,
                'event_type': event_type,
                'risk_level': risk_level,
                'anomaly_score': overall_anomaly_score,
                'modalities': list(modality_features.keys())
            }
        )
        
        # 6. 生成建议操作
        recommended_action = self._get_recommended_action(risk_level, event_type)
        
        # 7. 构建结果
        result = {
            'timestamp': timestamp,
            'is_anomaly': overall_anomaly_score > self.risk_levels['low']['threshold'],
            'event_type': event_type,
            'risk_level': risk_level,
            'overall_anomaly_score': float(overall_anomaly_score),
            'modality_scores': {k: float(v) for k, v in anomaly_scores.items()},
            'context_analysis': context_analysis,
            'recommended_action': recommended_action,
            'raw_results': {
                'vision': vision_results,
                'audio': audio_results,
                'sensor': sensor_results
            }
        }
        
        # 8. 更新上下文
        self.context_manager.update(result)
        
        # 日志
        if result['is_anomaly']:
            logger.warning(
                f"Anomaly detected: type={event_type}, "
                f"risk={risk_level}, "
                f"score={overall_anomaly_score:.3f}, "
                f"modalities={list(modality_features.keys())}"
            )
        
        return result
    
    def _extract_vision_features(self, detections: List[Dict]) -> np.ndarray:
        """
        从视觉检测结果提取特征向量
        
        Args:
            detections: 检测结果列表
        
        Returns:
            特征向量
        """
        if not detections:
            return np.zeros(20)
        
        features = []
        
        # 检测数量
        features.append(len(detections))
        
        # 各类别计数
        class_counts = defaultdict(int)
        for det in detections:
            class_name = det.get('class_name', 'unknown')
            class_counts[class_name] += 1
        
        # 异常类别检测
        anomaly_classes = ['fire', 'smoke', 'intruder', 'fall', 'suspicious']
        for cls in anomaly_classes:
            features.append(class_counts.get(cls, 0))
        
        # 最高置信度
        max_confidence = max([d.get('confidence', 0) for d in detections], default=0)
        features.append(max_confidence)
        
        # 平均置信度
        avg_confidence = np.mean([d.get('confidence', 0) for d in detections])
        features.append(avg_confidence)
        
        # 目标大小统计
        areas = [d.get('area', 0) for d in detections]
        if areas:
            features.append(np.mean(areas))
            features.append(np.max(areas))
            features.append(np.min(areas))
        else:
            features.extend([0, 0, 0])
        
        # 填充到固定长度
        while len(features) < 20:
            features.append(0)
        
        return np.array(features[:20])
    
    def _extract_audio_features(self, audio_result: Dict) -> np.ndarray:
        """
        从音频结果提取特征
        
        Args:
            audio_result: 音频分析结果
        
        Returns:
            特征向量
        """
        features = []
        
        # 异常分数
        features.append(audio_result.get('anomaly_score', 0))
        
        # 是否异常
        features.append(1.0 if audio_result.get('is_anomaly', False) else 0.0)
        
        # 置信度
        features.append(audio_result.get('confidence', 0))
        
        # 事件类型编码
        event_type = audio_result.get('anomaly_type', 'unknown')
        event_types = ['glass_break', 'scream', 'explosion', 'fire_alarm', 'smoke_alarm', 'unknown']
        event_encoding = [0.0] * len(event_types)
        if event_type in event_types:
            event_encoding[event_types.index(event_type)] = 1.0
        features.extend(event_encoding)
        
        # 阈值
        features.append(audio_result.get('threshold', 0.5))
        
        # 填充到固定长度
        while len(features) < 15:
            features.append(0)
        
        return np.array(features[:15])
    
    def _extract_sensor_features(self, sensor_results: Dict[str, Dict]) -> np.ndarray:
        """
        从传感器结果提取特征
        
        Args:
            sensor_results: 各传感器的分析结果
        
        Returns:
            特征向量
        """
        features = []
        
        # 传感器类型列表
        sensor_types = ['temperature', 'humidity', 'pressure', 'smoke', 'co', 'vibration', 'motion', 'light']
        
        for sensor_type in sensor_types:
            if sensor_type in sensor_results:
                result = sensor_results[sensor_type]
                
                # 异常数量
                anomalies = result.get('anomalies', [])
                features.append(len(anomalies))
                
                # 置信度
                features.append(result.get('confidence', 0.5))
                
                # 是否有异常
                has_anomaly = 1.0 if len(anomalies) > 0 else 0.0
                features.append(has_anomaly)
                
                # 最大异常幅度
                if anomalies:
                    max_magnitude = max([a.get('magnitude', 0) for a in anomalies], default=0)
                    features.append(max_magnitude)
                else:
                    features.append(0.0)
            else:
                # 传感器不可用
                features.extend([0, 0.5, 0, 0])
        
        return np.array(features)
    
    def _calculate_vision_anomaly_score(self, detections: List[Dict]) -> float:
        """
        计算视觉异常分数
        
        Args:
            detections: 检测结果列表
        
        Returns:
            异常分数 (0-1)
        """
        if not detections:
            return 0.0
        
        # 异常类别权重
        anomaly_weights = {
            'fire': 1.0,
            'smoke': 0.9,
            'intruder': 0.85,
            'suspicious': 0.7,
            'fall': 0.95,
            'person': 0.3,
            'car': 0.2,
            'unknown': 0.5
        }
        
        max_score = 0.0
        avg_score = 0.0
        
        for det in detections:
            class_name = det.get('class_name', 'unknown')
            confidence = det.get('confidence', 0)
            
            # 基础分数 = 类别权重 * 置信度
            base_weight = anomaly_weights.get(class_name, 0.5)
            score = base_weight * confidence
            
            max_score = max(max_score, score)
            avg_score += score
        
        if detections:
            avg_score /= len(detections)
        
        # 综合分数：70%最大分数 + 30%平均分数
        final_score = max_score * 0.7 + avg_score * 0.3
        
        return min(final_score, 1.0)
    
    def _calculate_sensor_anomaly_score(self, sensor_results: Dict[str, Dict]) -> float:
        """
        计算传感器异常分数
        
        Args:
            sensor_results: 各传感器的分析结果
        
        Returns:
            异常分数 (0-1)
        """
        if not sensor_results:
            return 0.0
        
        # 传感器权重
        sensor_weights = {
            'smoke': 1.0,
            'co': 1.0,
            'vibration': 0.8,
            'motion': 0.7,
            'temperature': 0.6,
            'humidity': 0.3,
            'pressure': 0.3,
            'light': 0.2
        }
        
        max_score = 0.0
        total_weight = 0.0
        weighted_sum = 0.0
        
        for sensor_name, result in sensor_results.items():
            if 'error' in result:
                continue
            
            anomalies = result.get('anomalies', [])
            confidence = result.get('confidence', 0.5)
            
            if anomalies:
                # 有异常
                weight = sensor_weights.get(sensor_name, 0.5)
                
                # 计算该传感器的异常分数
                max_magnitude = max([a.get('magnitude', 0) for a in anomalies], default=0)
                # 归一化幅度
                normalized_magnitude = min(max_magnitude / 10.0, 1.0)
                
                sensor_score = weight * confidence * (0.5 + 0.5 * normalized_magnitude)
                
                max_score = max(max_score, sensor_score)
                weighted_sum += sensor_score * weight
                total_weight += weight
            else:
                # 无异常
                weight = sensor_weights.get(sensor_name, 0.5)
                sensor_score = (1 - confidence) * 0.1 * weight
                
                weighted_sum += sensor_score
                total_weight += weight
        
        if total_weight > 0:
            avg_score = weighted_sum / total_weight
        else:
            avg_score = 0.0
        
        # 综合分数
        final_score = max_score * 0.6 + avg_score * 0.4
        
        return min(final_score, 1.0)
    
    def _calculate_overall_score(
        self,
        anomaly_scores: Dict[str, float],
        available_modalities: List[str]
    ) -> float:
        """
        计算综合异常评分
        
        策略：
        - 加权平均
        - 考虑模态可信度
        - 异常增强：多个模态同时异常时分数提升
        """
        if not available_modalities:
            return 0.0
        
        # 基础权重
        base_weights = self.modality_weights
        
        # 归一化权重（只考虑可用模态）
        total_weight = sum(base_weights[m] for m in available_modalities)
        if total_weight == 0:
            # 平均分配
            normalized_weights = {m: 1.0 / len(available_modalities) for m in available_modalities}
        else:
            normalized_weights = {
                m: base_weights[m] / total_weight
                for m in available_modalities
            }
        
        # 加权平均
        weighted_sum = sum(
            anomaly_scores[m] * normalized_weights[m]
            for m in available_modalities
        )
        
        # 异常增强因子：多个模态同时异常时，分数提升
        anomaly_modalities = [
            m for m in available_modalities
            if anomaly_scores[m] > 0.5
        ]
        boost_factor = 1.0 + 0.1 * (len(anomaly_modalities) - 1)
        
        final_score = min(weighted_sum * boost_factor, 1.0)
        
        return final_score
    
    def _assess_risk_level(self, anomaly_score: float) -> str:
        """
        根据异常分数评估风险等级
        
        Args:
            anomaly_score: 异常分数
        
        Returns:
            风险等级 ('low', 'medium', 'high', 'normal')
        """
        if anomaly_score >= self.risk_levels['high']['threshold']:
            return 'high'
        elif anomaly_score >= self.risk_levels['medium']['threshold']:
            return 'medium'
        elif anomaly_score >= self.risk_levels['low']['threshold']:
            return 'low'
        else:
            return 'normal'
    
    def _identify_event_type(
        self,
        vision_results: Optional[List[Dict]],
        audio_results: Optional[Dict],
        sensor_results: Optional[Dict[str, Dict]]
    ) -> str:
        """
        识别异常事件类型
        
        Args:
            vision_results: 视觉检测结果
            audio_results: 音频分析结果
            sensor_results: 传感器分析结果
        
        Returns:
            事件类型
        """
        event_types = []
        event_scores = defaultdict(float)
        
        # 从视觉结果提取
        if vision_results:
            for detection in vision_results:
                class_name = detection.get('class_name', '')
                confidence = detection.get('confidence', 0.5)
                
                if class_name in ['fire', 'smoke']:
                    event_types.append('fire_emergency')
                    event_scores['fire_emergency'] += confidence
                elif class_name in ['fall', 'injury']:
                    event_types.append('medical_emergency')
                    event_scores['medical_emergency'] += confidence
                elif class_name in ['intruder', 'suspicious']:
                    event_types.append('security_breach')
                    event_scores['security_breach'] += confidence
        
        # 从音频结果提取
        if audio_results and audio_results.get('is_anomaly'):
            audio_type = audio_results.get('anomaly_type', '')
            confidence = audio_results.get('confidence', 0.5)
            
            if audio_type in ['glass_break', 'scream', 'explosion']:
                event_types.append('security_breach')
                event_scores['security_breach'] += confidence * 0.8
            elif audio_type in ['fire_alarm', 'smoke_alarm']:
                event_types.append('fire_emergency')
                event_scores['fire_emergency'] += confidence * 0.9
        
        # 从传感器结果提取
        if sensor_results:
            for sensor_name, result in sensor_results.items():
                if 'error' in result:
                    continue
                
                anomalies = result.get('anomalies', [])
                if not anomalies:
                    continue
                
                # 计算该传感器的贡献分数
                max_magnitude = max([a.get('magnitude', 0) for a in anomalies], default=1)
                score = min(max_magnitude / 5.0, 1.0) * 0.7
                
                if sensor_name in ['smoke', 'co', 'temperature']:
                    # 检查温度异常类型
                    for anomaly in anomalies:
                        if anomaly.get('anomaly_type') in ['spike', 'deviation']:
                            # 上升异常可能是火灾
                            event_types.append('fire_emergency')
                            event_scores['fire_emergency'] += score
                        elif anomaly.get('anomaly_type') == 'drop':
                            # 下降异常可能是其他问题
                            pass
                
                elif sensor_name in ['vibration', 'motion']:
                    event_types.append('intrusion')
                    event_scores['intrusion'] += score
        
        if not event_types and not event_scores:
            return 'unusual_activity'
        
        # 返回分数最高的事件类型
        if event_scores:
            return max(event_scores.keys(), key=lambda k: event_scores[k])
        
        # 如果只有类型没有分数，返回最频繁的
        from collections import Counter
        return Counter(event_types).most_common(1)[0][0]
    
    def _get_recommended_action(self, risk_level: str, event_type: str) -> str:
        """
        获取推荐操作
        
        Args:
            risk_level: 风险等级
            event_type: 事件类型
        
        Returns:
            推荐操作
        """
        # 基于风险等级的基本操作
        risk_actions = {
            'normal': 'monitor',
            'low': 'monitor',
            'medium': 'alert',
            'high': 'alarm'
        }
        
        base_action = risk_actions.get(risk_level, 'monitor')
        
        # 基于事件类型的特殊操作
        event_specific = {
            'fire_emergency': 'evacuate_and_call_fire_department',
            'medical_emergency': 'call_medical_assistance',
            'security_breach': 'activate_security_protocol',
            'intrusion': 'verify_and_alert_security',
            'unusual_activity': 'investigate_further'
        }
        
        if risk_level == 'high' and event_type in event_specific:
            return event_specific[event_type]
        
        return base_action


class SimpleWeightedFusion:
    """简单加权融合"""
    
    def __init__(self, weights: Dict[str, float]):
        self.weights = weights.copy()
    
    def fuse(self, scores: Dict[str, float]) -> float:
        """融合分数"""
        if not scores:
            return 0.0
        
        # 计算加权和
        total_weight = 0.0
        weighted_sum = 0.0
        
        for modality, score in scores.items():
            weight = self.weights.get(modality, 0.33)
            weighted_sum += score * weight
            total_weight += weight
        
        if total_weight == 0:
            return 0.0
        
        return weighted_sum / total_weight


class AttentionFusion:
    """注意力机制融合（简化实现）"""
    
    def __init__(self, hidden_dim: int = 256, num_heads: int = 4):
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
    
    def fuse(self, modality_features: Dict[str, np.ndarray]) -> float:
        """
        融合特征
        
        简化实现：使用动态权重
        """
        if not modality_features:
            return 0.0
        
        # 简单的动态权重：基于特征幅度
        weights = {}
        total_magnitude = 0.0
        
        for modality, features in modality_features.items():
            magnitude = np.linalg.norm(features)
            weights[modality] = magnitude
            total_magnitude += magnitude
        
        if total_magnitude == 0:
            return 0.0
        
        # 归一化权重
        for modality in weights:
            weights[modality] /= total_magnitude
        
        # 计算加权分数（简化）
        # 实际应用中应该使用特征融合而不是分数融合
        return 0.5  # 简化返回


class TransformerFusion:
    """Transformer融合（简化实现）"""
    
    def __init__(self, d_model: int = 256, nhead: int = 4, num_layers: int = 2):
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
    
    def fuse(self, modality_features: Dict[str, np.ndarray]) -> float:
        """融合特征（简化实现）"""
        if not modality_features:
            return 0.0
        
        return 0.5  # 简化返回
