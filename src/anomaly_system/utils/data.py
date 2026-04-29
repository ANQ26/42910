"""
数据处理工具模块

包含数据预处理、后处理等工具函数。
"""

from typing import List, Optional, Tuple
import numpy as np


def sliding_window(
    data: np.ndarray,
    window_size: int,
    step_size: int = 1,
    axis: int = 0
) -> np.ndarray:
    """
    滑动窗口生成
    
    Args:
        data: 输入数据
        window_size: 窗口大小
        step_size: 步长
        axis: 操作轴
    
    Returns:
        窗口化后的数据
    """
    if axis != 0:
        data = np.moveaxis(data, axis, 0)
    
    n_samples = len(data)
    n_windows = (n_samples - window_size) // step_size + 1
    
    if n_windows <= 0:
        return np.array([])
    
    # 创建索引
    indices = np.arange(window_size) + step_size * np.arange(n_windows)[:, np.newaxis]
    
    # 应用索引
    result = data[indices]
    
    if axis != 0:
        result = np.moveaxis(result, 0, axis)
    
    return result


def normalize(
    data: np.ndarray,
    method: str = "minmax",
    axis: Optional[int] = None,
    epsilon: float = 1e-8
) -> Tuple[np.ndarray, dict]:
    """
    数据标准化
    
    Args:
        data: 输入数据
        method: 标准化方法 ('minmax', 'standard', 'robust')
        axis: 操作轴
        epsilon: 防止除零的小值
    
    Returns:
        标准化后的数据和参数
    """
    params = {'method': method}
    
    if method == "minmax":
        # Min-Max 标准化到 [0, 1]
        if axis is not None:
            data_min = np.min(data, axis=axis, keepdims=True)
            data_max = np.max(data, axis=axis, keepdims=True)
        else:
            data_min = np.min(data)
            data_max = np.max(data)
        
        params['min'] = data_min
        params['max'] = data_max
        
        normalized = (data - data_min) / (data_max - data_min + epsilon)
        
    elif method == "standard":
        # Z-score 标准化
        if axis is not None:
            mean = np.mean(data, axis=axis, keepdims=True)
            std = np.std(data, axis=axis, keepdims=True)
        else:
            mean = np.mean(data)
            std = np.std(data)
        
        params['mean'] = mean
        params['std'] = std
        
        normalized = (data - mean) / (std + epsilon)
        
    elif method == "robust":
        # 鲁棒标准化（使用中位数和IQR）
        if axis is not None:
            median = np.median(data, axis=axis, keepdims=True)
            q1 = np.percentile(data, 25, axis=axis, keepdims=True)
            q3 = np.percentile(data, 75, axis=axis, keepdims=True)
        else:
            median = np.median(data)
            q1 = np.percentile(data, 25)
            q3 = np.percentile(data, 75)
        
        iqr = q3 - q1
        params['median'] = median
        params['iqr'] = iqr
        
        normalized = (data - median) / (iqr + epsilon)
        
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return normalized, params


def denormalize(
    data: np.ndarray,
    params: dict,
    epsilon: float = 1e-8
) -> np.ndarray:
    """
    反标准化
    
    Args:
        data: 标准化后的数据
        params: 标准化参数
        epsilon: 防止除零的小值
    
    Returns:
        原始数据
    """
    method = params.get('method', 'minmax')
    
    if method == "minmax":
        data_min = params['min']
        data_max = params['max']
        denormalized = data * (data_max - data_min + epsilon) + data_min
        
    elif method == "standard":
        mean = params['mean']
        std = params['std']
        denormalized = data * (std + epsilon) + mean
        
    elif method == "robust":
        median = params['median']
        iqr = params['iqr']
        denormalized = data * (iqr + epsilon) + median
        
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return denormalized


def moving_average(
    data: np.ndarray,
    window_size: int,
    mode: str = "valid"
) -> np.ndarray:
    """
    移动平均平滑
    
    Args:
        data: 输入数据
        window_size: 窗口大小
        mode: 卷积模式 ('valid', 'same', 'full')
    
    Returns:
        平滑后的数据
    """
    if window_size <= 1:
        return data
    
    # 创建平均核
    kernel = np.ones(window_size) / window_size
    
    # 应用卷积
    if data.ndim == 1:
        smoothed = np.convolve(data, kernel, mode=mode)
    else:
        # 对最后一个轴应用
        smoothed = np.apply_along_axis(
            lambda x: np.convolve(x, kernel, mode=mode),
            axis=-1,
            arr=data
        )
    
    return smoothed


def detect_outliers(
    data: np.ndarray,
    method: str = "iqr",
    threshold: float = 1.5,
    axis: Optional[int] = None
) -> np.ndarray:
    """
    检测异常值
    
    Args:
        data: 输入数据
        method: 检测方法 ('iqr', 'zscore', 'modified_zscore')
        threshold: 阈值
        axis: 操作轴
    
    Returns:
        布尔数组，True表示异常值
    """
    if method == "iqr":
        # IQR方法
        if axis is not None:
            q1 = np.percentile(data, 25, axis=axis, keepdims=True)
            q3 = np.percentile(data, 75, axis=axis, keepdims=True)
        else:
            q1 = np.percentile(data, 25)
            q3 = np.percentile(data, 75)
        
        iqr = q3 - q1
        lower_bound = q1 - threshold * iqr
        upper_bound = q3 + threshold * iqr
        
        outliers = (data < lower_bound) | (data > upper_bound)
        
    elif method == "zscore":
        # Z-score方法
        if axis is not None:
            mean = np.mean(data, axis=axis, keepdims=True)
            std = np.std(data, axis=axis, keepdims=True)
        else:
            mean = np.mean(data)
            std = np.std(data)
        
        z_scores = np.abs((data - mean) / (std + 1e-8))
        outliers = z_scores > threshold
        
    elif method == "modified_zscore":
        # 修正Z-score（使用中位数）
        if axis is not None:
            median = np.median(data, axis=axis, keepdims=True)
            mad = np.median(np.abs(data - median), axis=axis, keepdims=True)
        else:
            median = np.median(data)
            mad = np.median(np.abs(data - median))
        
        modified_z = 0.6745 * np.abs(data - median) / (mad + 1e-8)
        outliers = modified_z > threshold
        
    else:
        raise ValueError(f"Unknown outlier detection method: {method}")
    
    return outliers


def interpolate_missing(
    data: np.ndarray,
    missing_mask: Optional[np.ndarray] = None,
    method: str = "linear"
) -> np.ndarray:
    """
    插值填充缺失值
    
    Args:
        data: 输入数据（NaN表示缺失）
        missing_mask: 缺失值掩码（可选）
        method: 插值方法 ('linear', 'nearest', 'time', 'spline', 'polynomial')
    
    Returns:
        填充后的数据
    """
    # 识别缺失值
    if missing_mask is None:
        missing_mask = np.isnan(data)
    
    if not np.any(missing_mask):
        return data.copy()
    
    # 简单实现：线性插值
    if data.ndim == 1:
        # 1D数据
        x = np.arange(len(data))
        valid_mask = ~missing_mask
        
        if method == "linear":
            from scipy.interpolate import interp1d
            
            try:
                f = interp1d(
                    x[valid_mask],
                    data[valid_mask],
                    kind='linear',
                    fill_value='extrapolate'
                )
                filled = f(x)
            except ImportError:
                # 简单的前后填充
                filled = data.copy()
                # 前向填充
                for i in range(1, len(filled)):
                    if missing_mask[i]:
                        filled[i] = filled[i-1]
                # 后向填充（处理开头的缺失）
                for i in range(len(filled)-2, -1, -1):
                    if missing_mask[i] and np.isnan(filled[i]):
                        filled[i] = filled[i+1]
        else:
            filled = data.copy()
    else:
        # 多维数据：逐维处理
        filled = data.copy()
        for i in range(data.shape[0]):
            filled[i] = interpolate_missing(data[i], missing_mask[i], method)
    
    return filled


def calculate_statistics(
    data: np.ndarray,
    axis: Optional[int] = None
) -> dict:
    """
    计算数据统计特征
    
    Args:
        data: 输入数据
        axis: 操作轴
    
    Returns:
        统计特征字典
    """
    stats = {}
    
    # 基本统计
    stats['mean'] = np.mean(data, axis=axis)
    stats['std'] = np.std(data, axis=axis)
    stats['var'] = np.var(data, axis=axis)
    stats['min'] = np.min(data, axis=axis)
    stats['max'] = np.max(data, axis=axis)
    stats['median'] = np.median(data, axis=axis)
    
    # 百分位数
    stats['q1'] = np.percentile(data, 25, axis=axis)
    stats['q3'] = np.percentile(data, 75, axis=axis)
    stats['iqr'] = stats['q3'] - stats['q1']
    
    # 形状统计
    stats['skewness'] = _calculate_skewness(data, axis)
    stats['kurtosis'] = _calculate_kurtosis(data, axis)
    
    # 能量和熵
    stats['rms'] = np.sqrt(np.mean(data ** 2, axis=axis))
    stats['energy'] = np.sum(data ** 2, axis=axis)
    
    # 零交叉率（如果是时间序列）
    if data.ndim == 1 or (axis is not None and axis == -1):
        stats['zero_crossing_rate'] = _zero_crossing_rate(data, axis)
    
    return stats


def _calculate_skewness(data: np.ndarray, axis: Optional[int]) -> np.ndarray:
    """计算偏度"""
    mean = np.mean(data, axis=axis, keepdims=True)
    std = np.std(data, axis=axis, keepdims=True) + 1e-8
    
    skewness = np.mean(((data - mean) / std) ** 3, axis=axis)
    return skewness


def _calculate_kurtosis(data: np.ndarray, axis: Optional[int]) -> np.ndarray:
    """计算峰度"""
    mean = np.mean(data, axis=axis, keepdims=True)
    std = np.std(data, axis=axis, keepdims=True) + 1e-8
    
    kurtosis = np.mean(((data - mean) / std) ** 4, axis=axis) - 3
    return kurtosis


def _zero_crossing_rate(data: np.ndarray, axis: Optional[int]) -> np.ndarray:
    """计算零交叉率"""
    if axis is None:
        # 1D数据
        signs = np.sign(data)
        # 处理零值
        signs[signs == 0] = 1
        crossings = np.diff(signs) != 0
        zcr = np.sum(crossings) / (len(data) - 1)
        return zcr
    else:
        # 多维数据
        signs = np.sign(data)
        signs[signs == 0] = 1
        crossings = np.diff(signs, axis=axis) != 0
        zcr = np.sum(crossings, axis=axis) / (data.shape[axis] - 1)
        return zcr
