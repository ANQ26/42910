"""
弱网环境下的安全传输模块

核心功能：
1. 断点续传
2. 自适应比特率
3. 数据加密
4. 智能重试
"""

import asyncio
import time
import json
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict
import numpy as np

from loguru import logger


@dataclass
class UploadTrack:
    """上传追踪"""
    anomaly_id: str
    segment_type: str
    segment_data: bytes
    failed_time: float
    retry_count: int
    priority: str


class WeakNetworkTransmitter:
    """
    弱网环境传输器
    
    特性：
    - 网络质量检测
    - 自适应传输策略
    - 断点续传
    - 指数退避重试
    - 数据加密
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化传输器
        
        Args:
            config: 传输配置
        """
        self.config = config
        
        # 服务器配置
        self.server_url = config.get('server_url', 'https://api.example.com/upload')
        self.api_key = config.get('api_key', '')
        
        # 传输配置
        self.max_retries = config.get('max_retries', 5)
        self.retry_delay = config.get('retry_delay', 2)  # 秒
        self.timeout = config.get('timeout', 30)
        
        # 网络状态
        self.network_quality = 'unknown'  # unknown, good, poor, very_poor
        self.last_network_check = 0
        self.network_check_interval = config.get('network_check_interval', 60)
        
        # 上传追踪
        self.upload_tracker: Dict[str, List[UploadTrack]] = defaultdict(list)
        
        # 加密配置
        self.encryption_enabled = config.get('encryption_enabled', True)
        self.encryption_key = config.get('encryption_key')
        
        # 网络策略
        self.network_strategies = config.get('network_strategies', {
            'good': {
                'upload_vision': True,
                'upload_audio': True,
                'upload_sensor': True,
                'vision_quality': 'full'
            },
            'poor': {
                'upload_vision': True,
                'upload_audio': False,
                'upload_sensor': True,
                'vision_quality': 'keyframes'
            },
            'very_poor': {
                'upload_vision': False,
                'upload_audio': False,
                'upload_sensor': True,
                'vision_quality': 'none'
            }
        })
        
        logger.info(f"Weak network transmitter initialized (server: {self.server_url})")
    
    async def check_network_quality(self) -> str:
        """
        检测网络质量
        
        Returns:
            网络质量等级
        """
        now = time.time()
        
        # 如果最近检测过，使用缓存结果
        if now - self.last_network_check < self.network_check_interval:
            return self.network_quality
        
        try:
            import aiohttp
            
            # 简单的网络检测：发送小测试包
            ping_url = self.server_url.replace('/upload', '/ping')
            
            async with aiohttp.ClientSession() as session:
                start_time = time.time()
                
                async with session.get(
                    ping_url,
                    timeout=aiohttp.ClientTimeout(total=5)
                ) as response:
                    if response.status == 200:
                        rtt = (time.time() - start_time) * 1000  # 毫秒
                        
                        # 根据RTT判断网络质量
                        if rtt < 100:
                            self.network_quality = 'good'
                        elif rtt < 500:
                            self.network_quality = 'poor'
                        else:
                            self.network_quality = 'very_poor'
                        
                        logger.debug(f"Network quality: {self.network_quality} (RTT: {rtt:.1f}ms)")
                    else:
                        self.network_quality = 'very_poor'
                        
        except Exception as e:
            logger.warning(f"Network check failed: {e}")
            self.network_quality = 'very_poor'
        
        self.last_network_check = now
        return self.network_quality
    
    async def upload_anomaly_data(
        self,
        anomaly_id: str,
        compressed_data: Dict[str, Any],
        priority: str = 'normal'
    ) -> Dict[str, Any]:
        """
        上传异常数据
        
        Args:
            anomaly_id: 异常ID
            compressed_data: 压缩后的数据
            priority: 优先级 (high, normal, low)
        
        Returns:
            上传结果
        """
        upload_result = {
            'anomaly_id': anomaly_id,
            'success': False,
            'uploaded_segments': [],
            'failed_segments': [],
            'error': None
        }
        
        try:
            # 1. 检查网络质量
            network_quality = await self.check_network_quality()
            
            # 2. 准备上传包
            upload_segments = self._prepare_upload_segments(
                compressed_data,
                network_quality,
                priority
            )
            
            if not upload_segments:
                logger.warning(f"No segments to upload for anomaly {anomaly_id}")
                upload_result['success'] = True
                return upload_result
            
            # 3. 上传各段
            for segment in upload_segments:
                segment_type = segment['type']
                
                success = await self._upload_segment(
                    anomaly_id=anomaly_id,
                    segment_type=segment_type,
                    segment_data=segment.get('data'),
                    metadata=segment.get('metadata', {}),
                    priority=priority
                )
                
                if success:
                    upload_result['uploaded_segments'].append(segment_type)
                else:
                    upload_result['failed_segments'].append(segment_type)
                    
                    # 高优先级数据：追踪以便稍后重试
                    if priority == 'high':
                        self._track_for_retry(
                            anomaly_id=anomaly_id,
                            segment_type=segment_type,
                            segment_data=segment.get('data', b''),
                            priority=priority
                        )
            
            # 4. 标记成功（如果没有失败段或允许部分成功）
            upload_result['success'] = len(upload_result['failed_segments']) == 0
            
            # 5. 发送确认
            if upload_result['success']:
                await self._send_confirmation(anomaly_id)
            
            logger.info(
                f"Upload for anomaly {anomaly_id}: "
                f"{len(upload_result['uploaded_segments'])} uploaded, "
                f"{len(upload_result['failed_segments'])} failed"
            )
            
        except Exception as e:
            logger.error(f"Upload failed for anomaly {anomaly_id}: {e}")
            upload_result['error'] = str(e)
        
        return upload_result
    
    def _prepare_upload_segments(
        self,
        compressed_data: Dict[str, Any],
        network_quality: str,
        priority: str
    ) -> List[Dict[str, Any]]:
        """
        准备上传分段
        
        Args:
            compressed_data: 压缩数据
            network_quality: 网络质量
            priority: 优先级
        
        Returns:
            分段列表
        """
        segments = []
        
        # 获取当前网络策略
        strategy = self.network_strategies.get(network_quality, self.network_strategies['poor'])
        
        # 高优先级忽略网络限制
        if priority == 'high':
            strategy = self.network_strategies['good']
        
        # 1. 元数据（总是上传）
        if 'metadata' in compressed_data:
            segments.append({
                'type': 'metadata',
                'data': json.dumps(compressed_data['metadata']).encode('utf-8'),
                'priority': 'critical'
            })
        
        # 2. 视觉数据
        if strategy.get('upload_vision', True) and 'vision' in compressed_data:
            vision_data = compressed_data['vision']
            vision_quality = strategy.get('vision_quality', 'full')
            
            if vision_quality == 'full':
                # 上传完整视觉数据
                segments.append({
                    'type': 'vision_full',
                    'data': vision_data.get('compressed_data'),
                    'metadata': vision_data.get('metadata', {}),
                    'priority': 'high'
                })
            elif vision_quality == 'keyframes':
                # 只上传关键帧
                segments.append({
                    'type': 'vision_keyframes',
                    'data': vision_data.get('compressed_data'),
                    'metadata': vision_data.get('metadata', {}),
                    'priority': 'medium'
                })
        
        # 3. 音频数据
        if strategy.get('upload_audio', True) and 'audio' in compressed_data:
            audio_data = compressed_data['audio']
            segments.append({
                'type': 'audio',
                'data': audio_data.get('compressed_data'),
                'metadata': audio_data.get('metadata', {}),
                'priority': 'medium'
            })
        
        # 4. 传感器数据
        if strategy.get('upload_sensor', True) and 'sensor' in compressed_data:
            sensor_data = compressed_data['sensor']
            segments.append({
                'type': 'sensor',
                'data': json.dumps(sensor_data).encode('utf-8'),
                'priority': 'high'
            })
        
        # 5. 分析结果
        if 'analysis' in compressed_data:
            segments.append({
                'type': 'analysis',
                'data': json.dumps(compressed_data['analysis']).encode('utf-8'),
                'priority': 'high'
            })
        
        # 过滤掉空数据段
        segments = [s for s in segments if s.get('data')]
        
        return segments
    
    async def _upload_segment(
        self,
        anomaly_id: str,
        segment_type: str,
        segment_data: Optional[bytes],
        metadata: Dict[str, Any],
        priority: str
    ) -> bool:
        """
        上传单个分段
        
        Args:
            anomaly_id: 异常ID
            segment_type: 分段类型
            segment_data: 分段数据
            metadata: 元数据
            priority: 优先级
        
        Returns:
            是否成功
        """
        if segment_data is None:
            return True
        
        # 加密数据
        encrypted_data = self._encrypt_data(segment_data)
        
        # 准备请求头
        headers = {
            'X-API-Key': self.api_key,
            'X-Anomaly-ID': anomaly_id,
            'X-Segment-Type': segment_type,
            'X-Priority': priority,
            'Content-Type': 'application/octet-stream'
        }
        
        # 添加元数据到查询参数
        params = {}
        if metadata:
            for key, value in metadata.items():
                if isinstance(value, (str, int, float)):
                    params[f'meta_{key}'] = str(value)
        
        # 指数退避重试
        last_error = None
        
        for attempt in range(self.max_retries):
            try:
                import aiohttp
                
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        self.server_url,
                        data=encrypted_data,
                        headers=headers,
                        params=params,
                        timeout=aiohttp.ClientTimeout(total=self.timeout)
                    ) as response:
                        if response.status in [200, 201, 202]:
                            logger.debug(
                                f"Successfully uploaded {segment_type} "
                                f"for anomaly {anomaly_id} (attempt {attempt + 1})"
                            )
                            return True
                        else:
                            # 读取错误响应
                            try:
                                error_text = await response.text()
                            except:
                                error_text = f"HTTP {response.status}"
                            
                            last_error = f"Server error: {error_text}"
                            logger.warning(
                                f"Upload failed with status {response.status}: {error_text}"
                            )
                            
                            # 某些错误不需要重试
                            if response.status in [400, 401, 403, 404]:
                                break
                            
            except aiohttp.ClientError as e:
                last_error = f"Network error: {str(e)}"
                logger.warning(
                    f"Network error during upload (attempt {attempt + 1}/{self.max_retries}): {e}"
                )
                
            except asyncio.TimeoutError:
                last_error = "Request timeout"
                logger.warning(
                    f"Upload timeout (attempt {attempt + 1}/{self.max_retries})"
                )
            
            # 等待后重试（指数退避）
            if attempt < self.max_retries - 1:
                wait_time = self.retry_delay * (2 ** attempt)
                logger.debug(f"Waiting {wait_time}s before retry...")
                await asyncio.sleep(wait_time)
        
        logger.error(
            f"Failed to upload {segment_type} for anomaly {anomaly_id} "
            f"after {self.max_retries} attempts: {last_error}"
        )
        return False
    
    def _encrypt_data(self, data: bytes) -> bytes:
        """
        加密数据
        
        Args:
            data: 原始数据
        
        Returns:
            加密后的数据
        """
        if not self.encryption_enabled:
            return data
        
        try:
            from cryptography.fernet import Fernet
            
            if self.encryption_key:
                try:
                    cipher = Fernet(self.encryption_key.encode('utf-8'))
                    
                    if isinstance(data, str):
                        data = data.encode('utf-8')
                    
                    # 添加版本标识
                    version = b'ENC1'
                    encrypted = cipher.encrypt(data)
                    
                    return version + encrypted
                    
                except Exception as e:
                    logger.warning(f"Encryption failed: {e}")
                    
        except ImportError:
            logger.warning("cryptography library not installed, skipping encryption")
        
        # 返回原始数据
        if isinstance(data, str):
            return data.encode('utf-8')
        return data
    
    def _track_for_retry(
        self,
        anomaly_id: str,
        segment_type: str,
        segment_data: bytes,
        priority: str
    ):
        """
        追踪失败的上传以便稍后重试
        
        Args:
            anomaly_id: 异常ID
            segment_type: 分段类型
            segment_data: 分段数据
            priority: 优先级
        """
        track = UploadTrack(
            anomaly_id=anomaly_id,
            segment_type=segment_type,
            segment_data=segment_data,
            failed_time=time.time(),
            retry_count=0,
            priority=priority
        )
        
        self.upload_tracker[anomaly_id].append(track)
        logger.info(f"Tracked failed upload: {anomaly_id}/{segment_type}")
    
    async def retry_failed_uploads(self):
        """重试失败的上传"""
        if not self.upload_tracker:
            return
        
        anomalies_to_remove = []
        
        for anomaly_id, tracks in self.upload_tracker.items():
            tracks_to_remove = []
            
            for i, track in enumerate(tracks):
                # 检查是否应该重试（指数退避）
                time_since_failure = time.time() - track.failed_time
                wait_time = (2 ** track.retry_count) * 60  # 分钟
                
                if time_since_failure >= wait_time:
                    # 尝试重试
                    logger.info(f"Retrying upload: {anomaly_id}/{track.segment_type}")
                    
                    success = await self._upload_segment(
                        anomaly_id=anomaly_id,
                        segment_type=track.segment_type,
                        segment_data=track.segment_data,
                        metadata={},
                        priority=track.priority
                    )
                    
                    if success:
                        tracks_to_remove.append(i)
                    else:
                        # 更新重试计数和时间
                        track.retry_count += 1
                        track.failed_time = time.time()
                        
                        # 如果重试次数太多，放弃
                        if track.retry_count >= 10:
                            logger.warning(
                                f"Giving up on {track.segment_type} for {anomaly_id} "
                                f"after 10 retries"
                            )
                            tracks_to_remove.append(i)
            
            # 移除已成功或放弃的
            for idx in reversed(tracks_to_remove):
                tracks.pop(idx)
            
            # 如果没有更多段，移除整个异常
            if not tracks:
                anomalies_to_remove.append(anomaly_id)
        
        for anomaly_id in anomalies_to_remove:
            del self.upload_tracker[anomaly_id]
    
    async def _send_confirmation(self, anomaly_id: str):
        """
        发送上传确认
        
        Args:
            anomaly_id: 异常ID
        """
        try:
            import aiohttp
            
            confirm_url = self.server_url.replace('/upload', '/confirm')
            
            headers = {
                'X-API-Key': self.api_key,
                'X-Anomaly-ID': anomaly_id,
                'Content-Type': 'application/json'
            }
            
            payload = {
                'anomaly_id': anomaly_id,
                'status': 'complete',
                'timestamp': time.time()
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    confirm_url,
                    json=payload,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=10)
                ) as response:
                    if response.status == 200:
                        logger.info(f"Upload confirmed for anomaly {anomaly_id}")
                        
        except Exception as e:
            logger.warning(f"Failed to send confirmation: {e}")
    
    def get_status(self) -> Dict[str, Any]:
        """
        获取传输器状态
        
        Returns:
            状态信息
        """
        pending_count = sum(len(tracks) for tracks in self.upload_tracker.values())
        
        return {
            'network_quality': self.network_quality,
            'last_network_check': self.last_network_check,
            'pending_uploads': pending_count,
            'server_url': self.server_url,
            'encryption_enabled': self.encryption_enabled
        }
