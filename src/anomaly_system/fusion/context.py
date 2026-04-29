"""
上下文管理模块

用于时序关联分析和历史上下文管理。
"""

import time
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, asdict
from collections import deque
import numpy as np

from loguru import logger


@dataclass
class HistoricalEvent:
    """历史事件"""
    timestamp: float
    event_type: str
    risk_level: str
    anomaly_score: float
    modalities: List[str]
    context: Dict[str, Any]


class ContextManager:
    """
    上下文管理器
    
    功能：
    1. 历史事件存储
    2. 时序关联分析
    3. 事件升级检测
    4. 模式识别
    """
    
    def __init__(
        self,
        max_history: int = 100,
        time_window: float = 300.0  # 秒，5分钟
    ):
        """
        初始化上下文管理器
        
        Args:
            max_history: 最大历史事件数量
            time_window: 时间窗口大小（秒）
        """
        self.max_history = max_history
        self.time_window = time_window
        
        # 历史事件队列
        self.history: deque = deque(maxlen=max_history)
        
        # 事件统计
        self.event_counts: Dict[str, int] = {}
        self.risk_counts: Dict[str, int] = {'low': 0, 'medium': 0, 'high': 0, 'normal': 0}
        
        logger.info(f"Context manager initialized: max_history={max_history}, time_window={time_window}s")
    
    def update(self, event_data: Dict[str, Any]):
        """
        更新上下文
        
        Args:
            event_data: 事件数据
        """
        # 创建历史事件
        event = HistoricalEvent(
            timestamp=event_data.get('timestamp', time.time()),
            event_type=event_data.get('event_type', 'unknown'),
            risk_level=event_data.get('risk_level', 'normal'),
            anomaly_score=event_data.get('overall_anomaly_score', 0.0),
            modalities=event_data.get('modality_scores', {}).keys() if isinstance(event_data.get('modality_scores'), dict) else [],
            context={
                'is_anomaly': event_data.get('is_anomaly', False),
                'recommended_action': event_data.get('recommended_action', 'monitor')
            }
        )
        
        # 添加到历史
        self.history.append(event)
        
        # 更新统计
        self.event_counts[event.event_type] = self.event_counts.get(event.event_type, 0) + 1
        self.risk_counts[event.risk_level] = self.risk_counts.get(event.risk_level, 0) + 1
        
        # 清理过期事件
        self._cleanup_expired()
    
    def _cleanup_expired(self):
        """清理过期的历史事件"""
        current_time = time.time()
        cutoff_time = current_time - self.time_window
        
        # 从队列前端移除过期事件
        while self.history and self.history[0].timestamp < cutoff_time:
            expired = self.history.popleft()
            
            # 更新统计
            if expired.event_type in self.event_counts:
                self.event_counts[expired.event_type] -= 1
                if self.event_counts[expired.event_type] <= 0:
                    del self.event_counts[expired.event_type]
            
            if expired.risk_level in self.risk_counts:
                self.risk_counts[expired.risk_level] -= 1
    
    def analyze(self, current_event: Dict[str, Any]) -> Dict[str, Any]:
        """
        分析当前事件的上下文
        
        Args:
            current_event: 当前事件数据
        
        Returns:
            上下文分析结果
        """
        analysis = {
            'temporal_pattern': self._analyze_temporal_pattern(current_event),
            'escalation_risk': self._assess_escalation_risk(current_event),
            'correlated_events': self._find_correlated_events(current_event),
            'statistics': self._get_statistics(),
            'recommendation': self._generate_context_recommendation(current_event)
        }
        
        return analysis
    
    def _analyze_temporal_pattern(self, current_event: Dict[str, Any]) -> Dict[str, Any]:
        """
        分析时间模式
        
        检测：
        - 事件频率变化
        - 周期性模式
        - 突发事件
        """
        current_time = current_event.get('timestamp', time.time())
        event_type = current_event.get('event_type', 'unknown')
        
        # 查找同类型的历史事件
        same_type_events = [
            e for e in self.history
            if e.event_type == event_type
        ]
        
        pattern = {
            'frequency': 0,
            'trend': 'stable',
            'is_sudden': False,
            'time_since_last': None
        }
        
        if same_type_events:
            # 计算频率（事件/分钟）
            time_span = current_time - same_type_events[0].timestamp
            if time_span > 0:
                pattern['frequency'] = len(same_type_events) / (time_span / 60.0)
            
            # 计算距上次事件的时间
            last_event = same_type_events[-1]
            pattern['time_since_last'] = current_time - last_event.timestamp
            
            # 检测是否为突发事件（短时间内首次出现）
            if pattern['time_since_last'] is not None:
                if pattern['time_since_last'] > 300:  # 5分钟内首次出现
                    pattern['is_sudden'] = True
            
            # 分析趋势
            if len(same_type_events) >= 5:
                # 检查最近事件的时间间隔变化
                recent = same_type_events[-5:]
                intervals = [
                    recent[i + 1].timestamp - recent[i].timestamp
                    for i in range(len(recent) - 1)
                ]
                
                if intervals:
                    avg_interval = np.mean(intervals)
                    latest_interval = intervals[-1]
                    
                    if latest_interval < avg_interval * 0.5:
                        pattern['trend'] = 'increasing'  # 频率增加
                    elif latest_interval > avg_interval * 2.0:
                        pattern['trend'] = 'decreasing'  # 频率减少
        
        return pattern
    
    def _assess_escalation_risk(self, current_event: Dict[str, Any]) -> Dict[str, Any]:
        """
        评估事件升级风险
        
        基于：
        - 历史风险等级变化
        - 事件频率
        - 多模态关联
        """
        current_risk = current_event.get('risk_level', 'low')
        event_type = current_event.get('event_type', 'unknown')
        
        risk_order = {'normal': 0, 'low': 1, 'medium': 2, 'high': 3}
        
        escalation = {
            'risk_score': risk_order.get(current_risk, 0),
            'escalation_probability': 0.0,
            'escalation_factors': [],
            'mitigation_factors': []
        }
        
        # 基础分数
        if current_risk == 'high':
            escalation['escalation_probability'] = 0.3
        elif current_risk == 'medium':
            escalation['escalation_probability'] = 0.1
        else:
            escalation['escalation_probability'] = 0.02
        
        # 检查历史升级模式
        if len(self.history) >= 3:
            recent = list(self.history)[-3:]
            
            # 检查风险等级是否在上升
            risk_levels = [risk_order.get(e.risk_level, 0) for e in recent]
            is_increasing = all(
                risk_levels[i] <= risk_levels[i + 1]
                for i in range(len(risk_levels) - 1)
            )
            
            if is_increasing and len(risk_levels) >= 2:
                escalation['escalation_factors'].append('risk_level_increasing')
                escalation['escalation_probability'] *= 1.5
        
        # 检查事件频率
        same_type_count = sum(
            1 for e in self.history
            if e.event_type == event_type
        )
        
        if same_type_count >= 3:
            escalation['escalation_factors'].append('high_frequency')
            escalation['escalation_probability'] *= 1.3
        
        # 检查多模态
        modalities = current_event.get('modalities', [])
        if len(modalities) >= 2:
            escalation['escalation_factors'].append('multimodal_correlation')
            escalation['escalation_probability'] *= 1.4
        
        # 限制概率范围
        escalation['escalation_probability'] = min(
            escalation['escalation_probability'],
            0.95
        )
        
        return escalation
    
    def _find_correlated_events(self, current_event: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        查找关联事件
        
        关联条件：
        - 时间接近
        - 类型相关
        - 位置相关（如果有位置信息）
        """
        current_time = current_event.get('timestamp', time.time())
        event_type = current_event.get('event_type', 'unknown')
        
        # 时间窗口：前后10秒
        time_threshold = 10.0
        
        correlated = []
        
        for event in self.history:
            time_diff = abs(event.timestamp - current_time)
            
            if time_diff <= time_threshold:
                # 检查是否为相关类型
                correlation = self._calculate_correlation(event_type, event.event_type)
                
                if correlation > 0:
                    correlated.append({
                        'timestamp': event.timestamp,
                        'event_type': event.event_type,
                        'risk_level': event.risk_level,
                        'time_diff': time_diff,
                        'correlation_score': correlation
                    })
        
        # 按时间差排序
        correlated.sort(key=lambda x: x['time_diff'])
        
        return correlated
    
    def _calculate_correlation(self, type1: str, type2: str) -> float:
        """
        计算两种事件类型的相关性
        
        返回：
        - 1.0: 高度相关
        - 0.5: 中度相关
        - 0.0: 不相关
        """
        # 相关事件类型组
        correlated_groups = [
            {'fire_emergency', 'smoke', 'fire', 'fire_alarm', 'smoke_alarm', 'co', 'temperature'},
            {'security_breach', 'intrusion', 'intruder', 'suspicious', 'glass_break', 'motion', 'vibration'},
            {'medical_emergency', 'fall', 'injury', 'scream'},
        ]
        
        for group in correlated_groups:
            if type1 in group and type2 in group:
                return 1.0
        
        # 部分相关
        partial_correlations = {
            ('fire_emergency', 'medical_emergency'): 0.3,  # 火灾可能导致伤亡
            ('security_breach', 'medical_emergency'): 0.3,  # 入侵可能导致冲突
        }
        
        key = tuple(sorted([type1, type2]))
        if key in partial_correlations:
            return partial_correlations[key]
        
        return 0.0
    
    def _get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息
        """
        stats = {
            'total_events': len(self.history),
            'event_type_distribution': dict(self.event_counts),
            'risk_level_distribution': dict(self.risk_counts),
            'window_size_seconds': self.time_window
        }
        
        # 计算高风险比例
        total_anomalies = sum(
            1 for e in self.history
            if e.risk_level != 'normal'
        )
        
        if total_anomalies > 0:
            high_risk_count = self.risk_counts.get('high', 0)
            stats['high_risk_ratio'] = high_risk_count / total_anomalies
        else:
            stats['high_risk_ratio'] = 0.0
        
        return stats
    
    def _generate_context_recommendation(self, current_event: Dict[str, Any]) -> str:
        """
        基于上下文生成推荐
        """
        current_risk = current_event.get('risk_level', 'low')
        event_type = current_event.get('event_type', 'unknown')
        
        # 获取分析结果
        temporal_pattern = self._analyze_temporal_pattern(current_event)
        escalation = self._assess_escalation_risk(current_event)
        correlated = self._find_correlated_events(current_event)
        
        recommendations = []
        
        # 基础推荐
        if current_risk == 'high':
            recommendations.append("立即启动最高级别响应")
        elif current_risk == 'medium':
            recommendations.append("提高监控级别")
        else:
            recommendations.append("保持常规监控")
        
        # 时间模式相关推荐
        if temporal_pattern.get('is_sudden'):
            recommendations.append("注意：这是突发事件，需特别关注")
        
        if temporal_pattern.get('trend') == 'increasing':
            recommendations.append("事件频率正在增加，可能需要升级响应")
        
        # 升级风险相关推荐
        if escalation.get('escalation_probability', 0) > 0.5:
            recommendations.append("升级风险较高，建议提前准备应急方案")
        
        # 关联事件推荐
        if correlated:
            recommendations.append(f"检测到{len(correlated)}个关联事件，建议综合分析")
        
        return "；".join(recommendations)
    
    def get_recent_events(
        self,
        n: int = 10,
        event_type: Optional[str] = None,
        min_risk: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        获取最近的事件
        
        Args:
            n: 事件数量
            event_type: 事件类型过滤
            min_risk: 最低风险等级过滤
        
        Returns:
            事件列表
        """
        risk_order = {'normal': 0, 'low': 1, 'medium': 2, 'high': 3}
        min_risk_level = risk_order.get(min_risk, 0) if min_risk else 0
        
        events = []
        
        # 从最新事件开始遍历
        for event in reversed(self.history):
            # 类型过滤
            if event_type and event.event_type != event_type:
                continue
            
            # 风险等级过滤
            event_risk = risk_order.get(event.risk_level, 0)
            if event_risk < min_risk_level:
                continue
            
            events.append(asdict(event))
            
            if len(events) >= n:
                break
        
        return events
    
    def clear(self):
        """清空所有历史数据"""
        self.history.clear()
        self.event_counts.clear()
        self.risk_counts = {'low': 0, 'medium': 0, 'high': 0, 'normal': 0}
        
        logger.info("Context manager cleared")
