"""
预警管理模块

功能：
1. 本地化离线预警
2. 多渠道通知
3. 预警级别管理
"""

import asyncio
import time
import json
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass
from datetime import datetime
from collections import deque

from loguru import logger


@dataclass
class Alert:
    """预警信息"""
    id: str
    anomaly_id: str
    event_type: str
    risk_level: str
    timestamp: float
    message: str
    recommendations: List[str]
    is_acknowledged: bool = False
    acknowledged_time: Optional[float] = None


class AlertManager:
    """
    预警管理器
    
    特性：
    - 多级预警
    - 多渠道通知
    - 预警防抖
    - 历史记录
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化预警管理器
        
        Args:
            config: 系统配置
        """
        self.config = config
        
        # 预警配置
        self.alert_enabled = config.get('alert_enabled', True)
        self.alert_channels = config.get('alert_channels', ['local_sound'])
        self.alert_callback_url = config.get('alert_callback_url')
        
        # 预警防抖配置
        self.debounce_window = config.get('debounce_window', 60)  # 秒
        self.max_alerts_per_window = config.get('max_alerts_per_window', 5)
        
        # 预警历史
        self.alert_history: deque = deque(maxlen=1000)
        
        # 最近预警（用于防抖）
        self.recent_alerts: Dict[str, List[float]] = {}
        
        # 回调函数
        self.alert_callbacks: List[Callable] = []
        
        # 预警级别配置
        self.risk_actions = {
            'high': {
                'sound': True,
                'light': True,
                'notification': True,
                'callback': True,
                'sound_pattern': 'emergency',
                'light_pattern': 'flashing'
            },
            'medium': {
                'sound': True,
                'light': True,
                'notification': True,
                'callback': True,
                'sound_pattern': 'warning',
                'light_pattern': 'pulsing'
            },
            'low': {
                'sound': False,
                'light': True,
                'notification': False,
                'callback': True,
                'sound_pattern': None,
                'light_pattern': 'steady'
            },
            'normal': {
                'sound': False,
                'light': False,
                'notification': False,
                'callback': False,
                'sound_pattern': None,
                'light_pattern': None
            }
        }
        
        # 预警消息模板
        self.message_templates = {
            'fire_emergency': {
                'high': "⚠️ 紧急！检测到潜在火灾风险！请立即确认现场情况。",
                'medium': "⚠️ 检测到烟雾或温度异常，建议检查相关区域。",
                'low': "ℹ️ 检测到轻微温度或烟雾变化，持续监控中。"
            },
            'medical_emergency': {
                'high': "🚑 紧急！检测到医疗紧急情况！请立即提供援助。",
                'medium': "⚠️ 检测到异常活动，可能需要医疗援助。",
                'low': "ℹ️ 检测到不寻常活动，持续监控中。"
            },
            'security_breach': {
                'high': "🚨 安全警报！检测到入侵行为！请立即响应。",
                'medium': "⚠️ 检测到可疑活动，请查看监控。",
                'low': "ℹ️ 检测到异常传感器信号，请核实。"
            },
            'intrusion': {
                'high': "🚨 入侵警报！检测到非法闯入！",
                'medium': "⚠️ 检测到入侵传感器触发，请核实。",
                'low': "ℹ️ 传感器触发，可能是误报，请核实。"
            },
            'unusual_activity': {
                'high': "⚠️ 检测到高风险异常活动！",
                'medium': "⚠️ 检测到异常活动，建议关注。",
                'low': "ℹ️ 检测到不寻常活动，持续监控中。"
            }
        }
        
        logger.info(f"Alert manager initialized (enabled={self.alert_enabled})")
    
    async def trigger_alert(
        self,
        anomaly_id: str,
        event_type: str,
        risk_level: str,
        analysis_result: Dict[str, Any],
        rag_analysis: Optional[Dict[str, Any]] = None
    ) -> Optional[Alert]:
        """
        触发预警
        
        Args:
            anomaly_id: 异常ID
            event_type: 事件类型
            risk_level: 风险等级
            analysis_result: 分析结果
            rag_analysis: RAG分析结果
        
        Returns:
            预警对象（如果触发）
        """
        if not self.alert_enabled:
            return None
        
        if risk_level == 'normal':
            return None
        
        # 1. 检查防抖
        if self._should_debounce(event_type, risk_level):
            logger.debug(f"Alert debounced: {event_type}/{risk_level}")
            return None
        
        # 2. 生成预警消息
        message = self._generate_message(event_type, risk_level, analysis_result)
        
        # 3. 获取建议
        recommendations = self._get_recommendations(analysis_result, rag_analysis)
        
        # 4. 创建预警对象
        alert = Alert(
            id=f"alert_{int(time.time() * 1000)}",
            anomaly_id=anomaly_id,
            event_type=event_type,
            risk_level=risk_level,
            timestamp=time.time(),
            message=message,
            recommendations=recommendations
        )
        
        # 5. 执行预警动作
        await self._execute_alert_actions(alert)
        
        # 6. 记录到历史
        self.alert_history.append(alert)
        
        # 7. 记录到最近预警（用于防抖）
        if event_type not in self.recent_alerts:
            self.recent_alerts[event_type] = []
        self.recent_alerts[event_type].append(time.time())
        
        # 8. 通知回调
        await self._notify_callbacks(alert)
        
        logger.warning(
            f"Alert triggered: {alert.id} - "
            f"Type: {event_type}, "
            f"Risk: {risk_level}, "
            f"Message: {message[:50]}..."
        )
        
        return alert
    
    def _should_debounce(self, event_type: str, risk_level: str) -> bool:
        """
        检查是否应该防抖
        
        Args:
            event_type: 事件类型
            risk_level: 风险等级
        
        Returns:
            是否应该跳过预警
        """
        now = time.time()
        
        # 高风险预警不防抖
        if risk_level == 'high':
            return False
        
        # 清理过期记录
        if event_type in self.recent_alerts:
            cutoff = now - self.debounce_window
            self.recent_alerts[event_type] = [
                t for t in self.recent_alerts[event_type]
                if t > cutoff
            ]
            
            # 检查是否超过限制
            if len(self.recent_alerts[event_type]) >= self.max_alerts_per_window:
                return True
        
        return False
    
    def _generate_message(
        self,
        event_type: str,
        risk_level: str,
        analysis_result: Dict[str, Any]
    ) -> str:
        """
        生成预警消息
        
        Args:
            event_type: 事件类型
            risk_level: 风险等级
            analysis_result: 分析结果
        
        Returns:
            预警消息
        """
        # 使用模板
        templates = self.message_templates.get(event_type, self.message_templates['unusual_activity'])
        template = templates.get(risk_level, templates.get('medium', '检测到异常活动'))
        
        # 添加时间戳
        timestamp = datetime.fromtimestamp(analysis_result.get('timestamp', time.time()))
        time_str = timestamp.strftime('%Y-%m-%d %H:%M:%S')
        
        # 添加模态信息
        modalities = list(analysis_result.get('modality_scores', {}).keys())
        modality_str = ", ".join(modalities) if modalities else "未知"
        
        # 构建完整消息
        message = f"[{time_str}] {template} (检测模态: {modality_str})"
        
        return message
    
    def _get_recommendations(
        self,
        analysis_result: Dict[str, Any],
        rag_analysis: Optional[Dict[str, Any]]
    ) -> List[str]:
        """
        获取建议
        
        Args:
            analysis_result: 分析结果
            rag_analysis: RAG分析结果
        
        Returns:
            建议列表
        """
        recommendations = []
        
        # 优先使用RAG分析的建议
        if rag_analysis and 'recommendations' in rag_analysis:
            recommendations.extend(rag_analysis['recommendations'])
        
        # 然后使用分析结果的建议
        if 'recommended_action' in analysis_result:
            action = analysis_result['recommended_action']
            action_messages = {
                'monitor': "持续监控相关区域",
                'alert': "提高监控级别，通知相关人员",
                'alarm': "立即启动应急预案",
                'evacuate_and_call_fire_department': "立即疏散并拨打火警电话",
                'call_medical_assistance': "拨打急救电话",
                'activate_security_protocol': "启动安全协议",
                'verify_and_alert_security': "核实并通知安保人员",
                'investigate_further': "进一步调查"
            }
            if action in action_messages:
                recommendations.append(action_messages[action])
        
        # 添加默认建议
        if not recommendations:
            recommendations = [
                "保持警惕，持续监控",
                "记录异常情况",
                "必要时通知相关人员"
            ]
        
        return recommendations[:8]  # 最多8条
    
    async def _execute_alert_actions(self, alert: Alert):
        """
        执行预警动作
        
        Args:
            alert: 预警对象
        """
        risk_level = alert.risk_level
        actions = self.risk_actions.get(risk_level, self.risk_actions['medium'])
        
        # 1. 声音预警
        if actions.get('sound') and 'local_sound' in self.alert_channels:
            await self._trigger_sound_alert(
                alert.event_type,
                actions.get('sound_pattern')
            )
        
        # 2. 灯光预警
        if actions.get('light') and 'local_light' in self.alert_channels:
            await self._trigger_light_alert(
                alert.event_type,
                actions.get('light_pattern')
            )
        
        # 3. 系统通知
        if actions.get('notification') and 'system_notification' in self.alert_channels:
            await self._trigger_system_notification(alert)
        
        # 4. HTTP回调
        if actions.get('callback') and self.alert_callback_url:
            await self._trigger_http_callback(alert)
    
    async def _trigger_sound_alert(self, event_type: str, pattern: Optional[str]):
        """
        触发声音预警
        
        Args:
            event_type: 事件类型
            pattern: 声音模式
        """
        try:
            if pattern == 'emergency':
                # 紧急模式：连续急促
                logger.info("🔊 [SOUND ALERT] Emergency pattern triggered")
                # 实际实现应播放警报声音
            elif pattern == 'warning':
                # 警告模式：间歇
                logger.info("🔊 [SOUND ALERT] Warning pattern triggered")
            else:
                logger.info("🔊 [SOUND ALERT] Alert triggered")
                
        except Exception as e:
            logger.warning(f"Sound alert failed: {e}")
    
    async def _trigger_light_alert(self, event_type: str, pattern: Optional[str]):
        """
        触发灯光预警
        
        Args:
            event_type: 事件类型
            pattern: 灯光模式
        """
        try:
            if pattern == 'flashing':
                logger.info("💡 [LIGHT ALERT] Flashing pattern triggered")
            elif pattern == 'pulsing':
                logger.info("💡 [LIGHT ALERT] Pulsing pattern triggered")
            elif pattern == 'steady':
                logger.info("💡 [LIGHT ALERT] Steady light triggered")
                
        except Exception as e:
            logger.warning(f"Light alert failed: {e}")
    
    async def _trigger_system_notification(self, alert: Alert):
        """
        触发系统通知
        
        Args:
            alert: 预警对象
        """
        try:
            logger.info(
                f"📱 [SYSTEM NOTIFICATION] {alert.risk_level.upper()}: "
                f"{alert.message}"
            )
            # 实际实现应调用系统通知API
            
        except Exception as e:
            logger.warning(f"System notification failed: {e}")
    
    async def _trigger_http_callback(self, alert: Alert):
        """
        触发HTTP回调
        
        Args:
            alert: 预警对象
        """
        if not self.alert_callback_url:
            return
        
        try:
            import aiohttp
            
            payload = {
                'alert_id': alert.id,
                'anomaly_id': alert.anomaly_id,
                'event_type': alert.event_type,
                'risk_level': alert.risk_level,
                'timestamp': alert.timestamp,
                'message': alert.message,
                'recommendations': alert.recommendations
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.alert_callback_url,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=10)
                ) as response:
                    if response.status in [200, 201, 202]:
                        logger.debug(f"HTTP callback successful for alert {alert.id}")
                    else:
                        logger.warning(f"HTTP callback failed: status {response.status}")
                        
        except Exception as e:
            logger.warning(f"HTTP callback failed: {e}")
    
    async def _notify_callbacks(self, alert: Alert):
        """
        通知所有注册的回调函数
        
        Args:
            alert: 预警对象
        """
        for callback in self.alert_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(alert)
                else:
                    callback(alert)
            except Exception as e:
                logger.error(f"Error in alert callback: {e}")
    
    def register_callback(self, callback: Callable):
        """
        注册预警回调
        
        Args:
            callback: 回调函数，签名为 callback(alert)
        """
        self.alert_callbacks.append(callback)
        logger.info(f"Registered alert callback: {callback.__name__}")
    
    def acknowledge_alert(self, alert_id: str) -> bool:
        """
        确认预警
        
        Args:
            alert_id: 预警ID
        
        Returns:
            是否成功
        """
        for alert in self.alert_history:
            if alert.id == alert_id:
                alert.is_acknowledged = True
                alert.acknowledged_time = time.time()
                logger.info(f"Alert acknowledged: {alert_id}")
                return True
        
        logger.warning(f"Alert not found: {alert_id}")
        return False
    
    def get_recent_alerts(
        self,
        n: int = 10,
        risk_level: Optional[str] = None,
        event_type: Optional[str] = None
    ) -> List[Alert]:
        """
        获取最近的预警
        
        Args:
            n: 数量
            risk_level: 风险等级过滤
            event_type: 事件类型过滤
        
        Returns:
            预警列表
        """
        alerts = []
        
        for alert in reversed(self.alert_history):
            # 过滤
            if risk_level and alert.risk_level != risk_level:
                continue
            if event_type and alert.event_type != event_type:
                continue
            
            alerts.append(alert)
            
            if len(alerts) >= n:
                break
        
        return alerts
    
    def get_alert_statistics(self, time_window: float = 3600) -> Dict[str, Any]:
        """
        获取预警统计
        
        Args:
            time_window: 时间窗口（秒）
        
        Returns:
            统计信息
        """
        now = time.time()
        cutoff = now - time_window
        
        stats = {
            'total_alerts': 0,
            'by_risk_level': {'high': 0, 'medium': 0, 'low': 0},
            'by_event_type': {},
            'acknowledged_rate': 0.0,
            'time_window_seconds': time_window
        }
        
        total_in_window = 0
        acknowledged = 0
        
        for alert in self.alert_history:
            if alert.timestamp >= cutoff:
                total_in_window += 1
                
                # 风险等级统计
                if alert.risk_level in stats['by_risk_level']:
                    stats['by_risk_level'][alert.risk_level] += 1
                
                # 事件类型统计
                if alert.event_type not in stats['by_event_type']:
                    stats['by_event_type'][alert.event_type] = 0
                stats['by_event_type'][alert.event_type] += 1
                
                # 确认统计
                if alert.is_acknowledged:
                    acknowledged += 1
        
        stats['total_alerts'] = total_in_window
        if total_in_window > 0:
            stats['acknowledged_rate'] = acknowledged / total_in_window
        
        return stats
