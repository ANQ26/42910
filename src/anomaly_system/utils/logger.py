"""
日志工具模块

配置和系统日志配置和管理。
"""

import sys
import logging
from pathlib import Path
from typing import Optional

from loguru import logger


def setup_logger(config) -> None:
    """
    设置日志系统
    
    Args:
        config: 系统配置对象
    """
    # 移除默认处理器
    logger.remove()
    
    # 获取配置
    log_level = config.log_level
    log_file = config.log_file
    max_size = config.log_max_size
    backup_count = config.log_backup_count
    
    # 格式化字符串
    format_string = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>"
    )
    
    # 控制台输出
    logger.add(
        sys.stdout,
        level=log_level,
        format=format_string,
        colorize=True,
        enqueue=True
    )
    
    # 文件输出
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.add(
            str(log_path),
            level=log_level,
            format=format_string,
            rotation=max_size,
            retention=backup_count,
            compression="zip",
            enqueue=True
        )
    
    logger.info(f"Logger initialized with level: {log_level}")


def get_logger(name: str = "anomaly_system"):
    """
    获取日志器
    
    Args:
        name: 日志器名称
    
    Returns:
        日志器实例
    """
    return logger
