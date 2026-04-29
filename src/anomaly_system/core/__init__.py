"""
核心模块

包含系统的核心类和主要业务逻辑。
"""

from anomaly_system.core.system import AnomalyIntelligenceSystem
from anomaly_system.core.pipeline import DetectionPipeline

__all__ = ["AnomalyIntelligenceSystem", "DetectionPipeline"]
