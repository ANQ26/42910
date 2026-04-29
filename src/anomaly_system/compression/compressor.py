"""
异常数据压缩模块

低码率压缩策略：
1. 视觉数据：关键帧提取 + 智能裁剪 + 高效编码
2. 音频数据：事件提取 + 静音去除 + 高效编码
3. 传感器数据：差值编码 + 阈值采样 + 有损压缩
"""

import time
import zlib
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
import numpy as np

from loguru import logger


@dataclass
class CompressionResult:
    """压缩结果"""
    original_size_bytes: int
    compressed_size_bytes: int
    compression_ratio: float
    compressed_data: bytes
    metadata: Dict[str, Any]


class AnomalyDataCompressor:
    """
    异常数据压缩器
    
    特性：
    - 智能压缩策略
    - 异常区域保留
    - 可配置压缩级别
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化压缩器
        
        Args:
            config: 压缩配置
        """
        self.config = config
        
        # 压缩级别
        compression_level = config.get('compression_level', 'medium')
        
        # 各类型压缩配置
        self.compression_levels = {
            'low': {
                'video_quality': 28,    # 低质量，高压缩
                'audio_bitrate': 128,   # kbps
                'sensor_precision': 4,   # 高
                'video_codec': 'h264'
            },
            'medium': {
                'video_quality': 23,
                'audio_bitrate': 96,
                'sensor_precision': 3,
                'video_codec': 'h264'
            },
            'high': {
                'video_quality': 18,    # 高质量，低压缩
                'audio_bitrate': 64,
                'sensor_precision': 2,
                'video_codec': 'hevc'
            }
        }
        
        self.level_config = self.compression_levels[compression_level]
        
        # 视频配置
        self.video_quality = self.level_config['video_quality']
        self.video_codec = self.level_config['video_codec']
        
        # 音频配置
        self.audio_bitrate = self.level_config['audio_bitrate']
        
        # 传感器配置
        self.sensor_precision = self.level_config['sensor_precision']
        
        # 采样配置
        self.normal_downsample_rate = config.get('normal_downsample_rate', 10)
        self.anomaly_neighbor_frames = config.get('anomaly_neighbor_frames', 5)
        
        logger.info(f"Data compressor initialized with level: {compression_level}")
    
    def compress_video_frames(
        self,
        frames: List[np.ndarray],
        anomaly_regions: Optional[List[List[int]]] = None,
        timestamps: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        压缩视频帧
        
        Args:
            frames: 帧列表
            anomaly_regions: 异常区域列表（每个帧的[x1, y1, x2, y2]）
            timestamps: 时间戳列表
        
        Returns:
            压缩结果
        """
        if not frames:
            return {
                'compressed_data': None,
                'metadata': {'error': 'No frames to compress'}
            }
        
        start_time = time.time()
        
        # 1. 关键帧提取
        key_frame_indices = self._extract_key_frames(frames, anomaly_regions)
        key_frames = [frames[i] for i in key_frame_indices]
        
        # 2. 智能裁剪
        crop_regions = []
        processed_frames = []
        
        if anomaly_regions:
            for i, frame_idx in enumerate(key_frame_indices):
                if frame_idx < len(anomaly_regions) and anomaly_regions[frame_idx]:
                    region = anomaly_regions[frame_idx]
                    if region:
                        # 扩展边界
                        expanded_region = self._expand_region(
                            region,
                            frames[0].shape[:2],
                            expansion_ratio=0.2
                        )
                        cropped = self._crop_frame(key_frames[i], expanded_region)
                        processed_frames.append(cropped)
                        crop_regions.append(expanded_region)
                        continue
                
                processed_frames.append(key_frames[i])
                crop_regions.append(None)
        else:
            processed_frames = key_frames
            crop_regions = [None] * len(key_frames)
        
        # 3. 帧编码
        compressed_buffer = self._encode_frames(processed_frames)
        
        # 4. 计算统计
        original_size = sum(frame.nbytes for frame in frames)
        compressed_size = len(compressed_buffer) if compressed_buffer else 0
        compression_ratio = original_size / compressed_size if compressed_size > 0 else 0
        
        compression_time = (time.time() - start_time) * 1000
        
        logger.debug(
            f"Video compression: {len(frames)} -> {len(processed_frames)} frames, "
            f"ratio: {compression_ratio:.2f}x, "
            f"time: {compression_time:.1f}ms"
        )
        
        return {
            'compressed_data': compressed_buffer,
            'metadata': {
                'original_frame_count': len(frames),
                'compressed_frame_count': len(processed_frames),
                'key_frame_indices': key_frame_indices,
                'crop_regions': crop_regions,
                'original_size_bytes': original_size,
                'compressed_size_bytes': compressed_size,
                'compression_ratio': compression_ratio,
                'compression_time_ms': compression_time,
                'timestamps': [timestamps[i] for i in key_frame_indices] if timestamps else None
            }
        }
    
    def _extract_key_frames(
        self,
        frames: List[np.ndarray],
        anomaly_regions: Optional[List[List[int]]]
    ) -> List[int]:
        """
        提取关键帧
        
        Args:
            frames: 帧列表
            anomaly_regions: 异常区域
        
        Returns:
            关键帧索引列表
        """
        if len(frames) <= 10:
            return list(range(len(frames)))
        
        key_indices = set()
        
        # 总是包含第一帧和最后一帧
        key_indices.add(0)
        key_indices.add(len(frames) - 1)
        
        # 包含异常附近的帧
        if anomaly_regions:
            for i, region in enumerate(anomaly_regions):
                if region:
                    # 添加异常帧及其前后帧
                    for offset in range(-self.anomaly_neighbor_frames, self.anomaly_neighbor_frames + 1):
                        idx = i + offset
                        if 0 <= idx < len(frames):
                            key_indices.add(idx)
        
        # 如果关键帧太少，均匀采样
        if len(key_indices) < 5:
            step = len(frames) // 5
            for i in range(1, 5):
                idx = i * step
                key_indices.add(idx)
        
        return sorted(key_indices)
    
    def _expand_region(
        self,
        region: List[int],
        frame_shape: Tuple[int, int],
        expansion_ratio: float = 0.2
    ) -> List[int]:
        """
        扩展裁剪区域边界
        
        Args:
            region: [x1, y1, x2, y2]
            frame_shape: (height, width)
            expansion_ratio: 扩展比例
        
        Returns:
            扩展后的区域
        """
        h, w = frame_shape
        x1, y1, x2, y2 = region
        
        # 计算宽高
        width = x2 - x1
        height = y2 - y1
        
        # 扩展
        expand_w = int(width * expansion_ratio)
        expand_h = int(height * expansion_ratio)
        
        # 新坐标
        new_x1 = max(0, x1 - expand_w)
        new_y1 = max(0, y1 - expand_h)
        new_x2 = min(w, x2 + expand_w)
        new_y2 = min(h, y2 + expand_h)
        
        return [new_x1, new_y1, new_x2, new_y2]
    
    def _crop_frame(self, frame: np.ndarray, region: List[int]) -> np.ndarray:
        """裁剪帧"""
        x1, y1, x2, y2 = region
        return frame[y1:y2, x1:x2].copy()
    
    def _encode_frames(self, frames: List[np.ndarray]) -> bytes:
        """
        编码帧
        
        Args:
            frames: 帧列表
        
        Returns:
            压缩后的字节
        """
        if not frames:
            return b''
        
        try:
            import cv2
            
            compressed_frames = []
            
            # JPEG质量参数
            # 较低的quality值 = 更高的压缩
            jpeg_quality = max(10, 100 - self.video_quality * 3)
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
            
            for frame in frames:
                # JPEG编码
                _, encoded = cv2.imencode('.jpg', frame, encode_param)
                compressed_frames.append(encoded.tobytes())
            
            # 添加帧头信息
            result = bytearray()
            
            # 魔数和版本
            result.extend(b'VIDC')  # Video Compressed
            result.extend((1).to_bytes(2, byteorder='little'))  # 版本
            
            # 帧数量
            result.extend(len(compressed_frames).to_bytes(4, byteorder='little'))
            
            # 帧偏移表
            offset = 4 + 2 + 4  # 魔数 + 版本 + 帧数量
            offset += len(compressed_frames) * 8  # 偏移表
            
            for frame_data in compressed_frames:
                # 偏移和大小
                result.extend(offset.to_bytes(4, byteorder='little'))
                result.extend(len(frame_data).to_bytes(4, byteorder='little'))
                offset += len(frame_data)
            
            # 帧数据
            for frame_data in compressed_frames:
                result.extend(frame_data)
            
            return bytes(result)
            
        except ImportError:
            # 简单替代：使用zlib压缩
            import pickle
            
            # 序列化帧
            serialized = pickle.dumps(frames)
            compressed = zlib.compress(serialized, level=9)
            
            return compressed
    
    def compress_audio_data(
        self,
        audio_data: np.ndarray,
        sample_rate: int,
        anomaly_segments: Optional[List[Tuple[float, float]]] = None
    ) -> Dict[str, Any]:
        """
        压缩音频数据
        
        Args:
            audio_data: 音频数据
            sample_rate: 采样率
            anomaly_segments: 异常片段列表 [(start_time, end_time), ...]
        
        Returns:
            压缩结果
        """
        if len(audio_data) == 0:
            return {
                'compressed_data': None,
                'metadata': {'error': 'No audio data'}
            }
        
        start_time = time.time()
        
        # 1. 检测非静音片段
        non_silent_segments = self._detect_non_silent(audio_data, sample_rate)
        
        # 2. 合并异常片段
        if anomaly_segments:
            segments_to_keep = self._merge_segments(
                non_silent_segments,
                anomaly_segments,
                sample_rate,
                len(audio_data)
            )
        else:
            segments_to_keep = non_silent_segments
        
        # 3. 提取需要保留的音频
        if segments_to_keep:
            extracted_audio = []
            extracted_segments_info = []
            
            for start_sample, end_sample in segments_to_keep:
                segment = audio_data[start_sample:end_sample]
                extracted_audio.append(segment)
                extracted_segments_info.append({
                    'start_time': start_sample / sample_rate,
                    'end_time': end_sample / sample_rate,
                    'start_sample': start_sample,
                    'end_sample': end_sample
                })
            
            concatenated = np.concatenate(extracted_audio)
        else:
            # 保留一小段
            concatenated = audio_data[:min(len(audio_data), sample_rate)]
            extracted_segments_info = [{
                'start_time': 0,
                'end_time': min(len(audio_data), sample_rate) / sample_rate,
                'start_sample': 0,
                'end_sample': min(len(audio_data), sample_rate)
            }]
        
        # 4. 音频编码
        compressed_audio = self._encode_audio(concatenated, sample_rate)
        
        # 5. 统计
        original_size = audio_data.nbytes
        compressed_size = len(compressed_audio)
        compression_ratio = original_size / compressed_size if compressed_size > 0 else 0
        
        compression_time = (time.time() - start_time) * 1000
        
        logger.debug(
            f"Audio compression: {len(audio_data)/sample_rate:.1f}s -> {len(concatenated)/sample_rate:.1f}s, "
            f"ratio: {compression_ratio:.2f}x, "
            f"time: {compression_time:.1f}ms"
        )
        
        return {
            'compressed_data': compressed_audio,
            'metadata': {
                'sample_rate': sample_rate,
                'original_duration': len(audio_data) / sample_rate,
                'compressed_duration': len(concatenated) / sample_rate,
                'retained_segments': extracted_segments_info,
                'original_size_bytes': original_size,
                'compressed_size_bytes': compressed_size,
                'compression_ratio': compression_ratio,
                'compression_time_ms': compression_time
            }
        }
    
    def _detect_non_silent(
        self,
        audio_data: np.ndarray,
        sample_rate: int,
        threshold_db: float = -40.0
    ) -> List[Tuple[int, int]]:
        """
        检测非静音片段
        
        Args:
            audio_data: 音频数据
            sample_rate: 采样率
            threshold_db: 阈值（dB）
        
        Returns:
            非静音片段列表 [(start_sample, end_sample), ...]
        """
        frame_size = int(0.02 * sample_rate)  # 20ms
        hop_size = int(0.01 * sample_rate)   # 10ms
        
        # 转换为能量阈值
        threshold_energy = 10 ** (threshold_db / 20.0)
        
        non_silent_ranges = []
        in_non_silent = False
        start_sample = 0
        
        # 最小静音长度（用于合并相邻非静音片段）
        min_silence_samples = int(0.1 * sample_rate)  # 100ms
        
        for i in range(0, len(audio_data) - frame_size, hop_size):
            frame = audio_data[i:i + frame_size]
            energy = np.sqrt(np.mean(frame ** 2))
            
            if energy > threshold_energy and not in_non_silent:
                in_non_silent = True
                start_sample = i
            elif energy <= threshold_energy and in_non_silent:
                in_non_silent = False
                non_silent_ranges.append((start_sample, i + frame_size))
        
        # 处理最后一个非静音片段
        if in_non_silent:
            non_silent_ranges.append((start_sample, len(audio_data)))
        
        # 合并相邻的非静音片段
        if not non_silent_ranges:
            return []
        
        merged = [list(non_silent_ranges[0])]
        
        for current in non_silent_ranges[1:]:
            last = merged[-1]
            
            # 检查间隔是否过小
            gap = current[0] - last[1]
            if gap < min_silence_samples:
                # 合并
                last[1] = current[1]
            else:
                merged.append(list(current))
        
        return [(s, e) for s, e in merged]
    
    def _merge_segments(
        self,
        non_silent: List[Tuple[int, int]],
        anomaly: List[Tuple[float, float]],
        sample_rate: int,
        total_samples: int
    ) -> List[Tuple[int, int]]:
        """
        合并非静音和异常片段
        
        Args:
            non_silent: 非静音片段（样本索引）
            anomaly: 异常片段（时间秒）
            sample_rate: 采样率
            total_samples: 总样本数
        
        Returns:
            合并后的片段列表
        """
        all_segments = list(non_silent)
        
        # 转换异常片段为样本索引
        for start_time, end_time in anomaly:
            start_sample = max(0, int(start_time * sample_rate))
            end_sample = min(total_samples, int(end_time * sample_rate))
            all_segments.append((start_sample, end_sample))
        
        if not all_segments:
            return []
        
        # 排序
        all_segments.sort()
        
        # 合并重叠片段
        merged = [list(all_segments[0])]
        
        for current in all_segments[1:]:
            last = merged[-1]
            
            if current[0] <= last[1]:
                # 重叠，合并
                last[1] = max(last[1], current[1])
            else:
                merged.append(list(current))
        
        return [(s, e) for s, e in merged]
    
    def _encode_audio(
        self,
        audio_data: np.ndarray,
        sample_rate: int
    ) -> bytes:
        """
        编码音频数据
        
        Args:
            audio_data: 音频数据
            sample_rate: 采样率
        
        Returns:
            压缩后的字节
        """
        try:
            # 简单实现：16-bit量化 + zlib压缩
            
            # 归一化到16-bit整数范围
            if audio_data.dtype in [np.float32, np.float64]:
                # 假设是[-1, 1]范围
                audio_int16 = (audio_data * 32767).astype(np.int16)
            else:
                audio_int16 = audio_data.astype(np.int16)
            
            # 添加头部信息
            result = bytearray()
            
            # 魔数
            result.extend(b'AUDC')  # Audio Compressed
            result.extend((1).to_bytes(2, byteorder='little'))  # 版本
            
            # 采样率
            result.extend(sample_rate.to_bytes(4, byteorder='little'))
            
            # 样本数量
            result.extend(len(audio_int16).to_bytes(4, byteorder='little'))
            
            # 位深度
            result.extend((16).to_bytes(2, byteorder='little'))
            
            # 压缩音频数据
            audio_bytes = audio_int16.tobytes()
            compressed = zlib.compress(audio_bytes, level=9)
            
            # 压缩后大小
            result.extend(len(compressed).to_bytes(4, byteorder='little'))
            
            # 压缩数据
            result.extend(compressed)
            
            return bytes(result)
            
        except Exception as e:
            logger.warning(f"Audio encoding failed: {e}")
            # 返回原始数据
            return audio_data.tobytes()
    
    def compress_sensor_data(
        self,
        sensor_data: Dict[str, np.ndarray],
        timestamps: Optional[Dict[str, np.ndarray]] = None,
        anomaly_points: Optional[Dict[str, List[int]]] = None
    ) -> Dict[str, Any]:
        """
        压缩传感器数据
        
        Args:
            sensor_data: 各传感器数据 {sensor_name: data_array}
            timestamps: 各传感器时间戳
            anomaly_points: 异常点索引
        
        Returns:
            压缩结果
        """
        compressed_results = {}
        total_original = 0
        total_compressed = 0
        
        for sensor_name, data in sensor_data.items():
            if len(data) == 0:
                continue
            
            start_time = time.time()
            
            # 获取该传感器的异常点
            sensor_anomalies = anomaly_points.get(sensor_name, []) if anomaly_points else []
            sensor_timestamps = timestamps.get(sensor_name) if timestamps else None
            
            # 1. 自适应采样
            sampled_indices = self._adaptive_sample(
                len(data),
                sensor_anomalies,
                self.normal_downsample_rate
            )
            
            # 2. 提取采样数据
            sampled_data = data[sampled_indices]
            sampled_timestamps = (
                sensor_timestamps[sampled_indices] 
                if sensor_timestamps is not None else None
            )
            
            # 3. 差值编码
            if len(sampled_data) > 1:
                diff_data = np.diff(sampled_data, prepend=sampled_data[0])
            else:
                diff_data = sampled_data
            
            # 4. 量化
            quantized = self._quantize_data(diff_data, self.sensor_precision)
            
            # 5. 压缩
            compressed_bytes = zlib.compress(quantized.tobytes(), level=9)
            
            # 统计
            original_size = data.nbytes
            compressed_size = len(compressed_bytes)
            compression_ratio = original_size / compressed_size if compressed_size > 0 else 0
            compression_time = (time.time() - start_time) * 1000
            
            total_original += original_size
            total_compressed += compressed_size
            
            logger.debug(
                f"Sensor {sensor_name} compression: {len(data)} -> {len(sampled_indices)} points, "
                f"ratio: {compression_ratio:.2f}x"
            )
            
            compressed_results[sensor_name] = {
                'compressed_data': compressed_bytes,
                'metadata': {
                    'original_length': len(data),
                    'sampled_length': len(sampled_indices),
                    'sampled_indices': sampled_indices,
                    'sampled_timestamps': (
                        sampled_timestamps.tolist() 
                        if sampled_timestamps is not None else None
                    ),
                    'precision': self.sensor_precision,
                    'original_size_bytes': original_size,
                    'compressed_size_bytes': compressed_size,
                    'compression_ratio': compression_ratio,
                    'compression_time_ms': compression_time
                }
            }
        
        # 整体统计
        overall_ratio = total_original / total_compressed if total_compressed > 0 else 0
        
        return {
            'sensors': compressed_results,
            'overall_statistics': {
                'total_original_bytes': total_original,
                'total_compressed_bytes': total_compressed,
                'overall_compression_ratio': overall_ratio
            }
        }
    
    def _adaptive_sample(
        self,
        total_length: int,
        anomaly_indices: List[int],
        normal_downsample_rate: int
    ) -> List[int]:
        """
        自适应采样
        
        Args:
            total_length: 总长度
            anomaly_indices: 异常点索引
            normal_downsample_rate: 正常点降采样率
        
        Returns:
            采样索引列表
        """
        sampled = set()
        
        # 添加所有异常点及其邻近点
        neighbor_range = self.anomaly_neighbor_frames
        for idx in anomaly_indices:
            for offset in range(-neighbor_range, neighbor_range + 1):
                sample_idx = idx + offset
                if 0 <= sample_idx < total_length:
                    sampled.add(sample_idx)
        
        # 添加正常点的降采样
        for i in range(0, total_length, normal_downsample_rate):
            sampled.add(i)
        
        return sorted(sampled)
    
    def _quantize_data(self, data: np.ndarray, precision: int) -> np.ndarray:
        """
        量化数据
        
        Args:
            data: 数据
            precision: 精度级别（越高越精确）
        
        Returns:
            量化后的数据
        """
        if precision >= 4:
            # 高精度，使用float32
            return data.astype(np.float32)
        elif precision >= 3:
            # 中等精度，使用float16
            return data.astype(np.float16)
        else:
            # 低精度，使用8-bit线性量化
            min_val = np.min(data)
            max_val = np.max(data)
            
            if max_val == min_val:
                return np.zeros_like(data, dtype=np.uint8)
            
            # 线性量化到0-255
            quantized = ((data - min_val) / (max_val - min_val) * 255).astype(np.uint8)
            
            # 存储量化参数在元数据中
            # 这里简化处理，实际应保存min/max用于反量化
            
            return quantized
