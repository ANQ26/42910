"""
命令行接口

提供系统的命令行操作入口。
"""

import asyncio
import click
import json
from pathlib import Path
from typing import Optional

from loguru import logger

from anomaly_system import __version__
from anomaly_system.config import SystemConfig, load_config
from anomaly_system.core import AnomalyIntelligenceSystem


def create_config_template(output_path: str):
    """
    创建配置文件模板
    
    Args:
        output_path: 输出路径
    """
    config = SystemConfig()
    
    # 转换为字典并添加注释
    config_dict = config.to_dict()
    
    # 写入文件
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    if output_file.suffix == '.json':
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
    else:
        # YAML格式
        try:
            import yaml
            with open(output_file, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, allow_unicode=True, default_flow_style=False)
        except ImportError:
            # 如果没有pyyaml，使用JSON
            with open(output_file.with_suffix('.json'), 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)
            logger.warning(f"PyYAML not installed, saved as JSON instead")
    
    logger.info(f"Config template created at: {output_path}")


@click.group()
@click.version_option(version=__version__)
@click.option('--config', '-c', type=str, help='配置文件路径')
@click.pass_context
def cli(ctx, config: Optional[str]):
    """
    多模态异常感知与智能预警系统
    
    融合机器学习、多模态特征融合与边缘计算前沿技术的
    异常感知与智能预警系统。
    """
    ctx.ensure_object(dict)
    ctx.obj['config_path'] = config


@cli.command()
@click.argument('output_path', type=str)
@click.pass_context
def init_config(ctx, output_path: str):
    """
    创建配置文件模板
    
    OUTPUT_PATH: 输出文件路径 (支持 .json 或 .yaml/.yml)
    """
    create_config_template(output_path)
    click.echo(f"✅ 配置文件模板已创建: {output_path}")


@cli.command()
@click.option('--config', '-c', type=str, help='配置文件路径')
@click.option('--debug', '-d', is_flag=True, help='调试模式')
@click.pass_context
def start(ctx, config: Optional[str], debug: bool):
    """
    启动异常检测系统
    """
    config_path = config or ctx.obj.get('config_path')
    
    if debug:
        logger.remove()
        import sys
        logger.add(sys.stderr, level="DEBUG")
    
    async def run():
        # 加载配置
        system_config = load_config(config_path)
        
        # 创建系统
        system = AnomalyIntelligenceSystem(system_config)
        
        # 初始化
        click.echo("🔧 初始化系统模块...")
        success = await system.initialize()
        
        if not success:
            click.echo("❌ 系统初始化失败")
            return
        
        # 启动系统
        click.echo("🚀 启动异常检测系统...")
        await system.start()
        
        # 显示状态
        stats = system.get_status()
        click.echo(f"\n✅ 系统已启动")
        click.echo(f"   系统ID: {system_config.system_id}")
        click.echo(f"   位置: {system_config.location}")
        click.echo(f"   网络质量: {stats.network_quality}")
        click.echo(f"\n按 Ctrl+C 停止系统...")
        
        try:
            # 保持运行
            while system.status.is_running:
                await asyncio.sleep(1)
        except KeyboardInterrupt:
            click.echo("\n\n⏹️ 正在停止系统...")
            await system.stop()
            click.echo("✅ 系统已停止")
    
    asyncio.run(run())


@cli.command()
@click.argument('image_path', type=str)
@click.option('--config', '-c', type=str, help='配置文件路径')
@click.option('--output', '-o', type=str, help='输出结果路径')
@click.pass_context
def analyze_image(ctx, image_path: str, config: Optional[str], output: Optional[str]):
    """
    分析单张图像
    
    IMAGE_PATH: 图像文件路径
    """
    config_path = config or ctx.obj.get('config_path')
    
    async def run():
        import cv2
        
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            click.echo(f"❌ 无法读取图像: {image_path}")
            return
        
        # 加载配置
        system_config = load_config(config_path)
        
        # 创建系统
        system = AnomalyIntelligenceSystem(system_config)
        await system.initialize()
        
        # 分析图像
        click.echo(f"🔍 分析图像: {image_path}")
        result = await system.process_single_frame(image=image)
        
        # 显示结果
        click.echo(f"\n📊 分析结果:")
        click.echo(f"   是否异常: {result.get('is_anomaly', False)}")
        click.echo(f"   事件类型: {result.get('event_type', 'unknown')}")
        click.echo(f"   风险等级: {result.get('risk_level', 'normal')}")
        click.echo(f"   异常分数: {result.get('overall_anomaly_score', 0):.3f}")
        
        # 显示模态分数
        modality_scores = result.get('modality_scores', {})
        if modality_scores:
            click.echo(f"\n   各模态分数:")
            for modality, score in modality_scores.items():
                click.echo(f"      {modality}: {score:.3f}")
        
        # 显示建议
        recommendations = result.get('recommendations', [])
        if recommendations:
            click.echo(f"\n   建议措施:")
            for i, rec in enumerate(recommendations, 1):
                click.echo(f"      {i}. {rec}")
        
        # 保存结果
        if output:
            output_file = Path(output)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_file, 'w', encoding='utf-8') as f:
                # 转换为可序列化格式
                serializable = {}
                for key, value in result.items():
                    try:
                        json.dumps(value)
                        serializable[key] = value
                    except (TypeError, ValueError):
                        serializable[key] = str(value)
                
                json.dump(serializable, f, indent=2, ensure_ascii=False, default=str)
            
            click.echo(f"\n💾 结果已保存: {output}")
        
        await system.stop()
    
    asyncio.run(run())


@cli.command()
@click.option('--config', '-c', type=str, help='配置文件路径')
@click.pass_context
def status(ctx, config: Optional[str]):
    """
    查看系统状态
    """
    config_path = config or ctx.obj.get('config_path')
    
    # 加载配置
    system_config = load_config(config_path)
    
    click.echo("📋 系统配置状态:")
    click.echo(f"   系统ID: {system_config.system_id}")
    click.echo(f"   位置: {system_config.location}")
    click.echo(f"   运行模式: {system_config.mode}")
    click.echo(f"\n   数据目录: {system_config.data_dir}")
    click.echo(f"   模型目录: {system_config.model_dir}")
    
    click.echo(f"\n📷 视觉检测配置:")
    click.echo(f"   模型大小: {system_config.vision.model_size}")
    click.echo(f"   输入尺寸: {system_config.vision.input_size}")
    click.echo(f"   设备: {system_config.vision.device}")
    
    click.echo(f"\n🔊 音频检测配置:")
    click.echo(f"   采样率: {system_config.audio.sample_rate}Hz")
    click.echo(f"   帧时长: {system_config.audio.frame_duration}s")
    
    click.echo(f"\n📡 传感器配置:")
    click.echo(f"   支持类型: {', '.join(system_config.sensor.sensor_types)}")
    click.echo(f"   预测窗口: {system_config.sensor.prediction_horizon}步")
    
    click.echo(f"\n☁️ RAG配置:")
    click.echo(f"   本地索引路径: {system_config.rag.local_index_path}")
    click.echo(f"   嵌入模型: {system_config.rag.embedding_model}")
    click.echo(f"   云端分析: {'启用' if system_config.rag.cloud_enabled else '禁用'}")
    
    click.echo(f"\n📤 传输配置:")
    click.echo(f"   服务器URL: {system_config.transmission.server_url}")
    click.echo(f"   加密: {'启用' if system_config.transmission.encryption_enabled else '禁用'}")


@cli.command()
@click.argument('query', type=str)
@click.option('--config', '-c', type=str, help='配置文件路径')
@click.option('--top-k', '-k', type=int, default=5, help='返回结果数量')
@click.pass_context
def search_knowledge(ctx, query: str, config: Optional[str], top_k: int):
    """
    搜索知识库
    
    QUERY: 搜索查询
    """
    from anomaly_system.rag import LocalRAGIndex
    
    config_path = config or ctx.obj.get('config_path')
    system_config = load_config(config_path)
    
    # 创建RAG索引
    rag = LocalRAGIndex(
        index_path=system_config.rag.local_index_path,
        embedding_model=system_config.rag.embedding_model
    )
    
    click.echo(f"🔍 初始化知识库...")
    rag.initialize()
    
    # 搜索
    click.echo(f"🔍 搜索: {query}")
    results = rag.search(query, top_k=top_k)
    
    if not results:
        click.echo("❌ 未找到相关内容")
        return
    
    click.echo(f"\n📚 找到 {len(results)} 条相关内容:\n")
    
    for i, result in enumerate(results, 1):
        click.echo(f"{'='*60}")
        click.echo(f"【结果 {i}】")
        click.echo(f"   相关度: {result.get('score', 0):.3f}")
        click.echo(f"   分类: {result.get('category', '未知')}")
        click.echo(f"   事件类型: {result.get('event_type', '未知')}")
        click.echo(f"   风险等级: {result.get('risk_level', '未知')}")
        click.echo(f"\n   内容: {result.get('content', '')[:300]}...")
        click.echo()
    
    # 显示统计
    stats = rag.get_statistics()
    click.echo(f"\n📊 知识库统计:")
    click.echo(f"   总文档数: {stats.get('total_documents', 0)}")
    click.echo(f"   嵌入维度: {stats.get('embedding_dimension', 0)}")


@cli.command()
@click.argument('documents_file', type=str)
@click.option('--config', '-c', type=str, help='配置文件路径')
@click.option('--category', '-cat', type=str, default='general', help='知识分类')
@click.pass_context
def add_knowledge(ctx, documents_file: str, config: Optional[str], category: str):
    """
    添加知识到知识库
    
    DOCUMENTS_FILE: 文档文件路径 (JSON格式)
    """
    from anomaly_system.rag import LocalRAGIndex
    
    config_path = config or ctx.obj.get('config_path')
    system_config = load_config(config_path)
    
    # 读取文档文件
    doc_file = Path(documents_file)
    if not doc_file.exists():
        click.echo(f"❌ 文件不存在: {documents_file}")
        return
    
    with open(doc_file, 'r', encoding='utf-8') as f:
        documents = json.load(f)
    
    if not isinstance(documents, list):
        documents = [documents]
    
    # 设置分类
    for doc in documents:
        if 'category' not in doc:
            doc['category'] = category
    
    # 创建RAG索引
    rag = LocalRAGIndex(
        index_path=system_config.rag.local_index_path,
        embedding_model=system_config.rag.embedding_model
    )
    
    click.echo(f"🔧 初始化知识库...")
    rag.initialize()
    
    # 添加文档
    click.echo(f"📝 添加 {len(documents)} 条知识...")
    success = rag.add_documents(documents)
    
    if success:
        click.echo(f"✅ 知识添加成功")
        # 保存索引
        rag.save_index()
        click.echo(f"💾 索引已保存")
    else:
        click.echo(f"❌ 知识添加失败")


def main():
    """主入口"""
    cli(obj={})


if __name__ == '__main__':
    main()
