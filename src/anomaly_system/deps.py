"""
统一依赖导入模块

提供安全的外部依赖导入，带有容错处理和可用性检查。
"""

import sys
import importlib
from typing import Any, Optional, Tuple, Dict, List
from dataclasses import dataclass
from loguru import logger


@dataclass
class DependencyInfo:
    """依赖信息"""
    name: str
    available: bool
    module: Optional[Any] = None
    error: Optional[str] = None


class DependencyManager:
    """
    依赖管理器
    
    统一管理所有外部依赖的导入，提供：
    1. 安全导入
    2. 可用性检查
    3. 容错处理
    4. 可选依赖回退
    """
    
    def __init__(self):
        """初始化依赖管理器"""
        self._dependencies: Dict[str, DependencyInfo] = {}
        self._import_cache: Dict[str, Any] = {}
        
        # 核心依赖（必须）
        self._core_deps = [
            'numpy',
            'loguru',
        ]
        
        # 重要依赖（推荐）
        self._important_deps = [
            'torch',
            'torchaudio',
            'torchvision',
            'librosa',
            'cv2',
            'aiohttp',
            'pydantic',
        ]
        
        # 可选依赖
        self._optional_deps = [
            'faiss',
            'faiss_cpu',
            'faiss_gpu',
            'sentence_transformers',
            'onnxruntime',
            'cryptography',
            'yaml',
            'scipy',
            'ultralytics',
            'sklearn',
            'click',
        ]
        
        logger.debug("Dependency manager initialized")
    
    def safe_import(
        self,
        module_name: str,
        alias: Optional[str] = None,
        required: bool = False,
        default: Optional[Any] = None
    ) -> Tuple[bool, Optional[Any]]:
        """
        安全导入模块
        
        Args:
            module_name: 模块名称
            alias: 别名（用于缓存）
            required: 是否必需
            default: 导入失败时的默认值
        
        Returns:
            (是否成功, 模块或默认值)
        """
        cache_key = alias or module_name
        
        # 检查缓存
        if cache_key in self._import_cache:
            return True, self._import_cache[cache_key]
        
        try:
            # 特殊处理
            if module_name == 'cv2':
                import cv2
                module = cv2
            elif module_name == 'yaml':
                import yaml
                module = yaml
            elif module_name == 'faiss':
                # 尝试导入faiss
                try:
                    import faiss
                    module = faiss
                except ImportError:
                    # 尝试faiss-cpu
                    try:
                        import faiss_cpu as faiss
                        module = faiss
                    except ImportError:
                        raise ImportError("faiss not available")
            elif module_name == 'sklearn':
                import sklearn
                module = sklearn
            else:
                module = importlib.import_module(module_name)
            
            # 缓存
            self._import_cache[cache_key] = module
            self._dependencies[module_name] = DependencyInfo(
                name=module_name,
                available=True,
                module=module
            )
            
            logger.debug(f"Successfully imported: {module_name}")
            return True, module
            
        except ImportError as e:
            error_msg = f"Failed to import {module_name}: {str(e)}"
            
            self._dependencies[module_name] = DependencyInfo(
                name=module_name,
                available=False,
                error=error_msg
            )
            
            if required:
                logger.critical(error_msg)
                raise ImportError(error_msg)
            else:
                logger.warning(error_msg)
                return False, default
    
    def is_available(self, module_name: str) -> bool:
        """
        检查模块是否可用
        
        Args:
            module_name: 模块名称
        
        Returns:
            是否可用
        """
        if module_name in self._dependencies:
            return self._dependencies[module_name].available
        return False
    
    def get_module(self, module_name: str) -> Optional[Any]:
        """
        获取已导入的模块
        
        Args:
            module_name: 模块名称
        
        Returns:
            模块对象或None
        """
        if module_name in self._import_cache:
            return self._import_cache[module_name]
        return None
    
    def check_all_dependencies(self) -> Dict[str, Any]:
        """
        检查所有依赖状态
        
        Returns:
            依赖状态报告
        """
        report = {
            'core_dependencies': {},
            'important_dependencies': {},
            'optional_dependencies': {},
            'summary': {
                'total': 0,
                'available': 0,
                'missing': 0
            }
        }
        
        # 检查核心依赖
        for dep in self._core_deps:
            available, _ = self.safe_import(dep, required=False)
            report['core_dependencies'][dep] = available
            report['summary']['total'] += 1
            if available:
                report['summary']['available'] += 1
            else:
                report['summary']['missing'] += 1
        
        # 检查重要依赖
        for dep in self._important_deps:
            available, _ = self.safe_import(dep, required=False)
            report['important_dependencies'][dep] = available
            report['summary']['total'] += 1
            if available:
                report['summary']['available'] += 1
            else:
                report['summary']['missing'] += 1
        
        # 检查可选依赖
        for dep in self._optional_deps:
            available, _ = self.safe_import(dep, required=False)
            report['optional_dependencies'][dep] = available
            report['summary']['total'] += 1
            if available:
                report['summary']['available'] += 1
            else:
                report['summary']['missing'] += 1
        
        return report
    
    def print_dependency_report(self):
        """打印依赖状态报告"""
        report = self.check_all_dependencies()
        
        print("\n" + "="*60)
        print("依赖状态报告")
        print("="*60)
        
        print("\n【核心依赖】")
        for dep, available in report['core_dependencies'].items():
            status = "✓ 可用" if available else "✗ 缺失"
            print(f"  {dep}: {status}")
        
        print("\n【重要依赖】")
        for dep, available in report['important_dependencies'].items():
            status = "✓ 可用" if available else "✗ 缺失"
            print(f"  {dep}: {status}")
        
        print("\n【可选依赖】")
        for dep, available in report['optional_dependencies'].items():
            status = "✓ 可用" if available else "○ 未安装"
            print(f"  {dep}: {status}")
        
        print("\n" + "="*60)
        summary = report['summary']
        print(f"总计: {summary['total']} | "
              f"可用: {summary['available']} | "
              f"缺失: {summary['missing']}")
        print("="*60 + "\n")


# 全局依赖管理器实例
_dependency_manager: Optional[DependencyManager] = None


def get_dependency_manager() -> DependencyManager:
    """获取全局依赖管理器"""
    global _dependency_manager
    if _dependency_manager is None:
        _dependency_manager = DependencyManager()
    return _dependency_manager


# ========== 统一导入区域 ==========

# numpy - 核心依赖
_numpy_available = False
np = None

try:
    import numpy as np
    _numpy_available = True
    logger.debug("numpy imported successfully")
except ImportError as e:
    logger.critical(f"Failed to import numpy: {e}")
    # 创建一个最小的numpy替代（仅用于类型提示和基本功能）
    class _DummyNumpy:
        """最小化的numpy替代类"""
        ndarray = list
        float32 = float
        float64 = float
        int8 = int
        int16 = int
        int32 = int
        int64 = int
        uint8 = int
        
        @staticmethod
        def array(data, dtype=None):
            return list(data)
        
        @staticmethod
        def zeros(shape, dtype=None):
            if isinstance(shape, int):
                return [0] * shape
            result = [0]
            for s in reversed(shape[1:]):
                result = [result.copy() for _ in range(s)]
            return result
        
        @staticmethod
        def ones(shape, dtype=None):
            if isinstance(shape, int):
                return [1] * shape
            result = [1]
            for s in reversed(shape[1:]):
                result = [result.copy() for _ in range(s)]
            return result
        
        @staticmethod
        def mean(data, axis=None, keepdims=False):
            if isinstance(data, (list, tuple)):
                if len(data) == 0:
                    return 0
                return sum(data) / len(data)
            return data
        
        @staticmethod
        def std(data, axis=None, keepdims=False, ddof=0):
            if isinstance(data, (list, tuple)):
                if len(data) == 0:
                    return 0
                mean_val = sum(data) / len(data)
                variance = sum((x - mean_val) ** 2 for x in data) / len(data)
                return variance ** 0.5
            return data
        
        @staticmethod
        def min(data, axis=None, keepdims=False):
            if isinstance(data, (list, tuple)):
                return min(data)
            return data
        
        @staticmethod
        def max(data, axis=None, keepdims=False):
            if isinstance(data, (list, tuple)):
                return max(data)
            return data
        
        @staticmethod
        def sum(data, axis=None, keepdims=False):
            if isinstance(data, (list, tuple)):
                return sum(data)
            return data
        
        @staticmethod
        def median(data, axis=None):
            if isinstance(data, (list, tuple)):
                sorted_data = sorted(data)
                n = len(sorted_data)
                mid = n // 2
                if n % 2 == 0:
                    return (sorted_data[mid-1] + sorted_data[mid]) / 2
                return sorted_data[mid]
            return data
        
        @staticmethod
        def percentile(data, q, axis=None):
            if isinstance(data, (list, tuple)):
                sorted_data = sorted(data)
                n = len(sorted_data)
                index = int(q / 100 * (n - 1))
                return sorted_data[index]
            return data
        
        @staticmethod
        def clip(data, a_min, a_max):
            if isinstance(data, (int, float)):
                return max(a_min, min(a_max, data))
            if isinstance(data, (list, tuple)):
                return [max(a_min, min(a_max, x)) for x in data]
            return data
        
        @staticmethod
        def abs(data):
            if isinstance(data, (int, float)):
                return abs(data)
            if isinstance(data, (list, tuple)):
                return [abs(x) for x in data]
            return data
        
        @staticmethod
        def sqrt(data):
            if isinstance(data, (int, float)):
                return data ** 0.5
            if isinstance(data, (list, tuple)):
                return [x ** 0.5 for x in data]
            return data
        
        @staticmethod
        def log2(data):
            import math
            if isinstance(data, (int, float)):
                return math.log2(data) if data > 0 else float('-inf')
            return data
        
        @staticmethod
        def concatenate(arrays, axis=0):
            result = []
            for arr in arrays:
                if isinstance(arr, (list, tuple)):
                    result.extend(arr)
                else:
                    result.append(arr)
            return result
        
        @staticmethod
        def stack(arrays, axis=0):
            return list(arrays)
        
        @staticmethod
        def vstack(arrays):
            return list(arrays)
        
        @staticmethod
        def expand_dims(data, axis):
            return [data]
        
        @staticmethod
        def squeeze(data, axis=None):
            if isinstance(data, (list, tuple)) and len(data) == 1:
                return data[0]
            return data
        
        @staticmethod
        def transpose(data, axes=None):
            return data
        
        @staticmethod
        def reshape(data, shape):
            return data
        
        @staticmethod
        def flatten(data):
            if isinstance(data, (list, tuple)):
                result = []
                for item in data:
                    if isinstance(item, (list, tuple)):
                        result.extend(item)
                    else:
                        result.append(item)
                return result
            return data
        
        @staticmethod
        def dot(a, b):
            if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
                return sum(x * y for x, y in zip(a, b))
            return a * b
        
        @staticmethod
        def linspace(start, stop, num=50):
            if num <= 0:
                return []
            if num == 1:
                return [start]
            step = (stop - start) / (num - 1)
            return [start + i * step for i in range(num)]
        
        @staticmethod
        def arange(start, stop=None, step=1):
            if stop is None:
                stop = start
                start = 0
            result = []
            current = start
            while current < stop:
                result.append(current)
                current += step
            return result
        
        @staticmethod
        def random_seed(seed):
            import random
            random.seed(seed)
        
        @staticmethod
        def rand(*shape):
            import random
            if len(shape) == 0:
                return random.random()
            result = [random.random() for _ in range(shape[0])]
            for s in shape[1:]:
                result = [[random.random() for _ in range(s)] for _ in range(len(result))]
            return result
        
        @staticmethod
        def randn(*shape):
            import random
            import math
            # Box-Muller transform
            def normal():
                u1 = random.random()
                u2 = random.random()
                return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
            
            if len(shape) == 0:
                return normal()
            result = [normal() for _ in range(shape[0])]
            for s in shape[1:]:
                result = [[normal() for _ in range(s)] for _ in range(len(result))]
            return result
        
        @staticmethod
        def where(condition, x=None, y=None):
            if x is None and y is None:
                if isinstance(condition, (list, tuple)):
                    return [i for i, cond in enumerate(condition) if cond]
                return []
            if isinstance(condition, (list, tuple)):
                return [x if cond else y for cond in condition]
            return x if condition else y
        
        @staticmethod
        def diff(data, n=1, axis=-1, prepend=None, append=None):
            if isinstance(data, (list, tuple)) and len(data) > 1:
                if prepend is not None:
                    data = [prepend] + list(data)
                if append is not None:
                    data = list(data) + [append]
                result = []
                for i in range(len(data) - 1):
                    if isinstance(data[i+1], (int, float)) and isinstance(data[i], (int, float)):
                        result.append(data[i+1] - data[i])
                    else:
                        result.append(0)
                return result
            return data
        
        @staticmethod
        def argsort(data, axis=-1, kind=None, order=None):
            if isinstance(data, (list, tuple)):
                return sorted(range(len(data)), key=data.__getitem__)
            return data
        
        @staticmethod
        def take(data, indices, axis=None, mode=None):
            if isinstance(data, (list, tuple)):
                if isinstance(indices, (int, np.integer)):
                    return data[indices]
                return [data[i] for i in indices]
            return data
        
        @staticmethod
        def isinf(data):
            if isinstance(data, (int, float)):
                return data == float('inf') or data == float('-inf')
            if isinstance(data, (list, tuple)):
                return [x == float('inf') or x == float('-inf') for x in data]
            return False
        
        @staticmethod
        def isnan(data):
            import math
            if isinstance(data, float):
                return math.isnan(data)
            if isinstance(data, (list, tuple)):
                return [math.isnan(x) if isinstance(x, float) else False for x in data]
            return False
        
        @staticmethod
        def sign(data):
            if isinstance(data, (int, float)):
                if data > 0:
                    return 1
                elif data < 0:
                    return -1
                return 0
            if isinstance(data, (list, tuple)):
                result = []
                for x in data:
                    if x > 0:
                        result.append(1)
                    elif x < 0:
                        result.append(-1)
                    else:
                        result.append(0)
                return result
            return data
        
        @staticmethod
        def power(data, exponent):
            if isinstance(data, (int, float)):
                return data ** exponent
            if isinstance(data, (list, tuple)):
                return [x ** exponent for x in data]
            return data
        
        @staticmethod
        def nanmean(data, axis=None, keepdims=False):
            if isinstance(data, (list, tuple)):
                valid = [x for x in data if not (isinstance(x, float) and x != x)]
                if len(valid) == 0:
                    return float('nan')
                return sum(valid) / len(valid)
            return data
    
    np = _DummyNumpy()
    logger.warning("Using dummy numpy - some functionality may be limited")


def check_numpy_available() -> bool:
    """检查numpy是否可用"""
    return _numpy_available


def safe_numpy_array(data, dtype=None) -> Any:
    """
    安全创建numpy数组
    
    Args:
        data: 数据
        dtype: 数据类型
    
    Returns:
        numpy数组或列表
    """
    if _numpy_available:
        return np.array(data, dtype=dtype)
    return list(data)


def safe_numpy_zeros(shape, dtype=None) -> Any:
    """
    安全创建全零数组
    
    Args:
        shape: 形状
        dtype: 数据类型
    
    Returns:
        numpy数组或列表
    """
    if _numpy_available:
        return np.zeros(shape, dtype=dtype)
    return np.zeros(shape, dtype=dtype)


def get_default_numpy(value: Any, default: Any = None) -> Any:
    """
    获取numpy值，带有默认值
    
    Args:
        value: 可能为None的值
        default: 默认值
    
    Returns:
        值或默认值
    """
    if value is None:
        return default if default is not None else safe_numpy_array([])
    return value


# ========== 其他依赖的安全导入函数 ==========

def get_cv2():
    """安全获取OpenCV"""
    dm = get_dependency_manager()
    available, cv2 = dm.safe_import('cv2', required=False)
    return cv2 if available else None


def get_torch():
    """安全获取PyTorch"""
    dm = get_dependency_manager()
    available, torch = dm.safe_import('torch', required=False)
    return torch if available else None


def get_librosa():
    """安全获取librosa"""
    dm = get_dependency_manager()
    available, librosa = dm.safe_import('librosa', required=False)
    return librosa if available else None


def get_faiss():
    """安全获取faiss"""
    dm = get_dependency_manager()
    available, faiss = dm.safe_import('faiss', required=False)
    return faiss if available else None


def get_sentence_transformers():
    """安全获取sentence_transformers"""
    dm = get_dependency_manager()
    available, st = dm.safe_import('sentence_transformers', required=False)
    return st if available else None


def get_onnxruntime():
    """安全获取onnxruntime"""
    dm = get_dependency_manager()
    available, ort = dm.safe_import('onnxruntime', required=False)
    return ort if available else None


def get_cryptography():
    """安全获取cryptography"""
    dm = get_dependency_manager()
    available, crypto = dm.safe_import('cryptography.fernet', required=False)
    return crypto if available else None


def get_yaml():
    """安全获取yaml"""
    dm = get_dependency_manager()
    available, yaml = dm.safe_import('yaml', required=False)
    return yaml if available else None


def get_scipy():
    """安全获取scipy"""
    dm = get_dependency_manager()
    available, scipy = dm.safe_import('scipy', required=False)
    return scipy if available else None


def get_ultralytics():
    """安全获取ultralytics"""
    dm = get_dependency_manager()
    available, ultralytics = dm.safe_import('ultralytics', required=False)
    return ultralytics if available else None


def get_sklearn():
    """安全获取sklearn"""
    dm = get_dependency_manager()
    available, sklearn = dm.safe_import('sklearn', required=False)
    return sklearn if available else None


def get_aiohttp():
    """安全获取aiohttp"""
    dm = get_dependency_manager()
    available, aiohttp = dm.safe_import('aiohttp', required=False)
    return aiohttp if available else None


# ========== 辅助函数 ==========

def safe_get(d: Dict, key: str, default: Any = None) -> Any:
    """
    安全获取字典值
    
    Args:
        d: 字典
        key: 键
        default: 默认值
    
    Returns:
        值或默认值
    """
    if d is None:
        return default
    return d.get(key, default)


def safe_len(data) -> int:
    """
    安全获取长度
    
    Args:
        data: 数据
    
    Returns:
        长度或0
    """
    if data is None:
        return 0
    try:
        return len(data)
    except (TypeError, AttributeError):
        return 0


def safe_list(data) -> List:
    """
    安全转换为列表
    
    Args:
        data: 数据
    
    Returns:
        列表或空列表
    """
    if data is None:
        return []
    if isinstance(data, list):
        return data
    try:
        return list(data)
    except (TypeError, ValueError):
        return [data]


def safe_float(value, default: float = 0.0) -> float:
    """
    安全转换为浮点数
    
    Args:
        value: 值
        default: 默认值
    
    Returns:
        浮点数或默认值
    """
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value, default: int = 0) -> int:
    """
    安全转换为整数
    
    Args:
        value: 值
        default: 默认值
    
    Returns:
        整数或默认值
    """
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def safe_bool(value, default: bool = False) -> bool:
    """
    安全转换为布尔值
    
    Args:
        value: 值
        default: 默认值
    
    Returns:
        布尔值或默认值
    """
    if value is None:
        return default
    try:
        return bool(value)
    except (TypeError, ValueError):
        return default


__all__ = [
    'np',
    'check_numpy_available',
    'safe_numpy_array',
    'safe_numpy_zeros',
    'get_default_numpy',
    'get_dependency_manager',
    'get_cv2',
    'get_torch',
    'get_librosa',
    'get_faiss',
    'get_sentence_transformers',
    'get_onnxruntime',
    'get_cryptography',
    'get_yaml',
    'get_scipy',
    'get_ultralytics',
    'get_sklearn',
    'get_aiohttp',
    'safe_get',
    'safe_len',
    'safe_list',
    'safe_float',
    'safe_int',
    'safe_bool',
]
