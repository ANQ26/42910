"""
多模态异常感知与智能预警系统

一个融合机器学习、多模态特征融合与边缘计算前沿技术的
异常感知与智能预警系统，专门针对弱网、低算力、复杂环境设计。

核心功能：
- 改进YOLO视觉检测
- 音频时序特征挖掘
- 环境传感数据时序预测
- 小样本微调与动态特征蒸馏
- 本地边缘端实时推理
- 大模型RAG知识库联动分析
- 异常数据低码率压缩上传
"""

__version__ = "0.1.0"
__author__ = "Development Team"

from anomaly_system.config import SystemConfig
from anomaly_system.core import AnomalyIntelligenceSystem

__all__ = ["SystemConfig", "AnomalyIntelligenceSystem", "__version__"]
