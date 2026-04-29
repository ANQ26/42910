"""
混合RAG引擎模块

本地+云端联动的RAG引擎。

核心策略：
1. 优先使用本地RAG（低延迟、隐私保护）
2. 本地无法解答时，请求云端大模型
3. 智能缓存云端结果到本地
"""

import asyncio
import json
import time
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
import numpy as np

from loguru import logger

from anomaly_system.rag.local_index import LocalRAGIndex


@dataclass
class RAGAnalysisResult:
    """RAG分析结果"""
    event_data: Dict[str, Any]
    query: str
    local_results: List[Dict[str, Any]]
    local_confidence: float
    source: str  # local, cloud, local_fallback
    analysis: str
    risk_assessment: str
    recommendations: List[str]
    notes: str
    cloud_analysis: Optional[Dict[str, Any]] = None


class HybridRAGEngine:
    """
    混合RAG引擎
    
    特性：
    - 本地优先策略
    - 智能置信度评估
    - 云端 fallback
    - 结果缓存
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化混合RAG引擎
        
        Args:
            config: 配置字典
        """
        self.config = config
        
        # 本地RAG配置
        local_config = config.get('local_rag', {})
        self.local_rag = LocalRAGIndex(
            index_path=local_config.get('local_index_path', './data/rag_index'),
            embedding_model=local_config.get('embedding_model', 'all-MiniLM-L6-v2'),
            index_type=local_config.get('index_type', 'hnsw')
        )
        
        # 云端RAG配置
        cloud_config = config.get('cloud_rag', {})
        self.cloud_enabled = cloud_config.get('enabled', False)
        self.cloud_api_endpoint = cloud_config.get('api_endpoint', '')
        self.cloud_api_key = cloud_config.get('api_key', '')
        self.cloud_model = cloud_config.get('model', 'gpt-3.5-turbo')
        
        # 置信度阈值
        self.local_confidence_threshold = config.get('local_confidence_threshold', 0.7)
        self.top_k = config.get('top_k', 5)
        
        # 缓存配置
        self.cache_ttl = config.get('cache_ttl', 86400)  # 24小时
        self._cache: Dict[str, Dict[str, Any]] = {}
        
        # 知识库分类
        self.knowledge_categories = config.get('knowledge_categories', [
            'safety_regulations',
            'emergency_plans',
            'historical_cases',
            'cloud_analysis'
        ])
        
        logger.info(f"Hybrid RAG Engine initialized (cloud_enabled={self.cloud_enabled})")
    
    async def initialize(self) -> bool:
        """
        初始化RAG引擎
        
        Returns:
            是否初始化成功
        """
        logger.info("Initializing Hybrid RAG Engine...")
        
        # 初始化本地RAG
        success = self.local_rag.initialize()
        
        if success:
            logger.info("Hybrid RAG Engine initialized successfully")
        else:
            logger.warning("Hybrid RAG Engine initialized with warnings")
        
        return success
    
    async def analyze_event(
        self,
        event_data: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        分析异常事件
        
        流程：
        1. 生成查询
        2. 本地RAG搜索
        3. 如果置信度足够，直接返回
        4. 否则，请求云端分析
        5. 缓存结果
        
        Args:
            event_data: 事件数据
            context: 额外上下文
        
        Returns:
            分析结果
        """
        # 1. 生成查询
        query = self._generate_event_query(event_data)
        logger.debug(f"Generated RAG query: {query[:100]}...")
        
        # 2. 本地RAG搜索
        local_results = self.local_rag.search(
            query,
            top_k=self.top_k,
            filters={
                'event_type': [event_data.get('event_type', 'unknown')],
                'risk_level': [event_data.get('risk_level', 'medium')]
            }
        )
        
        # 3. 评估本地结果置信度
        local_confidence = self._calculate_local_confidence(local_results)
        
        # 构建基础结果
        result = {
            'event_data': event_data,
            'query': query,
            'local_results': local_results,
            'local_confidence': float(local_confidence),
            'source': 'local',
            'analysis': '',
            'risk_assessment': '',
            'recommendations': [],
            'notes': ''
        }
        
        # 4. 如果本地置信度足够，生成本地分析
        if local_confidence >= self.local_confidence_threshold:
            logger.info(f"Using local RAG results (confidence={local_confidence:.2f})")
            
            result['analysis'] = self._generate_local_analysis(event_data, local_results)
            result['recommendations'] = self._extract_recommendations(local_results)
            result['risk_assessment'] = self._assess_risk_from_local(event_data, local_results)
            result['notes'] = "基于本地知识库分析"
            
        else:
            # 5. 否则，请求云端分析
            logger.info(
                f"Local confidence {local_confidence:.2f} below threshold {self.local_confidence_threshold}, "
                f"requesting cloud analysis..."
            )
            
            if self.cloud_enabled:
                try:
                    cloud_analysis = await self._request_cloud_analysis(
                        event_data, query, local_results
                    )
                    
                    result['cloud_analysis'] = cloud_analysis
                    result['source'] = 'cloud'
                    
                    # 使用云端结果
                    result['analysis'] = cloud_analysis.get('analysis', '')
                    result['risk_assessment'] = cloud_analysis.get('risk_assessment', '')
                    result['recommendations'] = cloud_analysis.get('recommendations', [])
                    result['notes'] = cloud_analysis.get('notes', '')
                    
                    # 6. 缓存云端结果到本地
                    await self._cache_cloud_result(event_data, cloud_analysis)
                    
                except Exception as e:
                    logger.error(f"Cloud analysis failed: {e}")
                    # 使用本地后备
                    result['analysis'] = self._generate_fallback_analysis(event_data)
                    result['recommendations'] = self._get_default_recommendations(event_data)
                    result['source'] = 'local_fallback'
                    result['notes'] = "云端分析失败，使用本地后备方案"
            else:
                # 云端不可用，使用最佳本地结果
                logger.info("Cloud disabled, using best local results")
                result['analysis'] = self._generate_fallback_analysis(event_data)
                result['recommendations'] = self._get_default_recommendations(event_data)
                result['source'] = 'local_fallback'
                result['notes'] = "云端分析未启用，使用本地分析"
        
        return result
    
    def _generate_event_query(self, event_data: Dict[str, Any]) -> str:
        """
        根据事件数据生成搜索查询
        
        Args:
            event_data: 事件数据
        
        Returns:
            搜索查询字符串
        """
        event_type = event_data.get('event_type', 'unusual_activity')
        risk_level = event_data.get('risk_level', 'medium')
        
        # 构建描述性查询
        query_parts = []
        
        # 事件类型相关
        type_queries = {
            'fire_emergency': "火灾应急处理 消防预案 安全疏散 灭火措施",
            'medical_emergency': "医疗急救 突发疾病 急救流程 CPR 救护",
            'security_breach': "安全入侵 可疑人员 安保措施 警报处理",
            'intrusion': "入侵检测 非法闯入 报警处理 安防",
            'unusual_activity': "异常活动 可疑行为 安全监控"
        }
        
        if event_type in type_queries:
            query_parts.append(type_queries[event_type])
        
        # 风险等级相关
        if risk_level == 'high':
            query_parts.append("紧急 高危 立即处理 应急预案")
        elif risk_level == 'medium':
            query_parts.append("中等风险 关注 监控 预防措施")
        else:
            query_parts.append("低风险 观察 记录")
        
        # 模态相关
        modality_scores = event_data.get('modality_scores', {})
        if 'vision' in modality_scores:
            query_parts.append("视觉检测 图像分析 监控画面")
        if 'audio' in modality_scores:
            query_parts.append("音频异常 声音识别 声纹分析")
        if 'sensor' in modality_scores:
            query_parts.append("传感器数据 环境监测 物联网")
        
        return " ".join(query_parts)
    
    def _calculate_local_confidence(self, results: List[Dict[str, Any]]) -> float:
        """
        计算本地结果的置信度
        
        Args:
            results: 本地搜索结果
        
        Returns:
            置信度分数 (0-1)
        """
        if not results:
            return 0.0
        
        # 基于分数和结果数量
        scores = [r.get('score', 0) for r in results]
        
        # 平均分数
        avg_score = np.mean(scores)
        
        # 结果数量因子
        count_factor = min(len(results) / 5.0, 1.0)
        
        # 最高分数权重
        max_score = max(scores) if scores else 0
        
        # 综合置信度
        confidence = (
            max_score * 0.5 +  # 最高分占50%
            avg_score * 0.3 +  # 平均分占30%
            count_factor * 0.2  # 数量因子占20%
        )
        
        return min(confidence, 1.0)
    
    def _generate_local_analysis(
        self,
        event_data: Dict[str, Any],
        local_results: List[Dict[str, Any]]
    ) -> str:
        """
        基于本地结果生成分析
        
        Args:
            event_data: 事件数据
            local_results: 本地搜索结果
        
        Returns:
            分析文本
        """
        if not local_results:
            event_type = event_data.get('event_type', '异常事件')
            risk_level = event_data.get('risk_level', '中等')
            return f"检测到{event_type}，风险等级为{risk_level}。请根据现场情况采取适当措施。"
        
        # 提取关键信息
        key_points = []
        
        for i, result in enumerate(local_results[:3]):
            content = result.get('content', '')
            category = result.get('category', '')
            score = result.get('score', 0)
            
            # 提取前几句话
            sentences = content.split('。')
            relevant_sentences = []
            
            for sent in sentences:
                sent = sent.strip()
                if sent and len(sent) > 10:
                    relevant_sentences.append(sent)
                    if len(relevant_sentences) >= 2:
                        break
            
            if relevant_sentences:
                point = "".join(relevant_sentences) + "。"
                if category:
                    point = f"【{category}】{point}"
                key_points.append(point)
        
        if key_points:
            return "\n\n".join(key_points)
        
        return "本地知识库中找到相关信息，请参考推荐措施。"
    
    def _extract_recommendations(self, results: List[Dict[str, Any]]) -> List[str]:
        """
        从本地结果提取建议
        
        Args:
            results: 搜索结果
        
        Returns:
            建议列表
        """
        recommendations = []
        
        # 尝试从内容中提取建议
        keywords = ['建议', '应', '需要', '必须', '应当', '请', '推荐']
        
        for result in results:
            content = result.get('content', '')
            
            # 按句子分割
            sentences = content.split('。')
            
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                
                # 检查是否包含建议关键词
                for keyword in keywords:
                    if keyword in sent and len(sent) > 5:
                        # 清理句子
                        clean_sent = sent.replace('\n', ' ').strip()
                        if clean_sent and clean_sent not in recommendations:
                            recommendations.append(clean_sent)
                        break
        
        # 如果没有提取到，使用默认建议
        if not recommendations:
            recommendations = self._get_default_recommendations({})
        
        return recommendations[:8]  # 最多8条
    
    def _assess_risk_from_local(
        self,
        event_data: Dict[str, Any],
        local_results: List[Dict[str, Any]]
    ) -> str:
        """
        基于本地结果评估风险
        
        Args:
            event_data: 事件数据
            local_results: 本地结果
        
        Returns:
            风险评估文本
        """
        risk_level = event_data.get('risk_level', 'medium')
        event_type = event_data.get('event_type', 'unknown')
        
        base_assessment = f"当前检测到{event_type}，风险等级为{risk_level}。"
        
        if not local_results:
            return base_assessment + "建议保持警惕，持续监控相关指标。"
        
        # 检查历史案例中的风险描述
        high_risk_indicators = ['严重', '紧急', '立即', '高危', '致命', '爆炸', '火灾']
        
        has_high_risk = False
        for result in local_results:
            content = result.get('content', '').lower()
            for indicator in high_risk_indicators:
                if indicator in content:
                    has_high_risk = True
                    break
        
        if has_high_risk and risk_level != 'high':
            return (
                base_assessment + 
                "根据历史案例分析，该类型事件存在升级风险。"
                "建议密切关注事态发展，准备应急预案。"
            )
        
        return base_assessment + "建议根据推荐措施采取相应行动。"
    
    async def _request_cloud_analysis(
        self,
        event_data: Dict[str, Any],
        query: str,
        local_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        请求云端大模型分析
        
        Args:
            event_data: 事件数据
            query: 查询字符串
            local_results: 本地搜索结果
        
        Returns:
            云端分析结果
        """
        # 构建提示词
        system_prompt = """你是一个专业的安全监控分析师和应急响应专家。
根据检测到的异常事件和相关知识库，提供详细的分析和处置建议。
请按JSON格式返回结果。"""
        
        user_prompt = self._build_user_prompt(event_data, query, local_results)
        
        # 调用云端API
        # 这里提供简化实现，实际应用中应调用具体的大模型API
        
        # 模拟API调用延迟
        await asyncio.sleep(0.3)
        
        # 返回模拟结果（实际应替换为真实API调用）
        return self._generate_mock_cloud_analysis(event_data, local_results)
    
    def _build_user_prompt(
        self,
        event_data: Dict[str, Any],
        query: str,
        local_results: List[Dict[str, Any]]
    ) -> str:
        """
        构建用户提示词
        
        Args:
            event_data: 事件数据
            query: 查询
            local_results: 本地结果
        
        Returns:
            提示词字符串
        """
        event_type = event_data.get('event_type', '未知')
        risk_level = event_data.get('risk_level', '中等')
        anomaly_score = event_data.get('overall_anomaly_score', 0)
        modalities = list(event_data.get('modality_scores', {}).keys())
        
        prompt = f"""
检测到的异常事件信息：
- 事件类型：{event_type}
- 风险等级：{risk_level}
- 异常评分：{anomaly_score:.2f}
- 检测模态：{modalities}

本地知识库相关内容：
{self._format_local_results(local_results)}

请基于以上信息，提供以下分析（返回JSON格式）：
1. 事件分析：详细分析可能的原因、发展趋势和潜在影响
2. 风险评估：评估当前风险等级是否准确，是否存在升级可能性
3. 处置建议：分优先级的具体行动建议（至少4条）
4. 注意事项：需要特别关注的要点和预防措施

返回格式示例：
{{
    "analysis": "详细的事件分析...",
    "risk_assessment": "风险评估...",
    "recommendations": ["建议1", "建议2", "建议3", "建议4"],
    "notes": "注意事项..."
}}
"""
        
        return prompt
    
    def _format_local_results(self, results: List[Dict[str, Any]]) -> str:
        """
        格式化本地搜索结果
        
        Args:
            results: 搜索结果
        
        Returns:
            格式化的字符串
        """
        if not results:
            return "暂无相关本地知识库内容。"
        
        formatted = []
        
        for i, result in enumerate(results, 1):
            score = result.get('score', 0)
            category = result.get('category', '未知')
            event_type = result.get('event_type', '未知')
            content = result.get('content', '')[:500]  # 限制长度
            
            formatted.append(
                f"【相关内容{i}】\n"
                f"相关度: {score:.3f}\n"
                f"分类: {category}\n"
                f"事件类型: {event_type}\n"
                f"内容: {content}\n"
            )
        
        return "\n".join(formatted)
    
    def _generate_mock_cloud_analysis(
        self,
        event_data: Dict[str, Any],
        local_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        生成模拟的云端分析结果
        
        实际应用中应替换为真实API调用
        
        Args:
            event_data: 事件数据
            local_results: 本地结果
        
        Returns:
            模拟分析结果
        """
        event_type = event_data.get('event_type', 'unusual_activity')
        risk_level = event_data.get('risk_level', 'medium')
        
        # 基于事件类型的分析模板
        analysis_templates = {
            'fire_emergency': {
                'analysis': "根据多模态检测结果，当前检测到潜在的火灾风险。"
                           "视觉检测到烟雾或火焰特征，传感器数据显示异常。"
                           "建议立即确认现场情况并启动应急预案。",
                'risk_assessment': "当前风险等级评估为高风险。"
                                   "火灾具有快速蔓延的特点，可能造成严重后果。"
                                   "建议立即升级响应级别。",
                'recommendations': [
                    "立即确认现场情况，核实是否真的发生火灾",
                    "启动火灾应急预案，疏散相关区域人员",
                    "拨打火警电话，提供准确位置信息",
                    "切断非必要电源，关闭燃气阀门",
                    "使用灭火器尝试初期灭火（仅在安全情况下）",
                    "保持通讯畅通，随时报告火情变化"
                ],
                'notes': "注意观察烟雾颜色和气味，判断燃烧物质类型。"
                        "优先确保人员安全，不要冒险进入危险区域。"
            },
            'medical_emergency': {
                'analysis': "检测到医疗紧急情况，可能有人受伤或突发疾病。"
                           "建议立即评估伤者状况并提供必要援助。",
                'risk_assessment': "风险等级为中等到高，取决于具体伤情。"
                                   "建议尽快安排专业医疗救助。",
                'recommendations': [
                    "立即检查伤者的意识、呼吸和脉搏",
                    "拨打急救电话，详细描述伤情和位置",
                    "在专业人员到达前，提供必要的急救",
                    "保持伤者舒适，避免不必要移动",
                    "收集伤者病史信息（如果可能）",
                    "安排人员引导救护车到达"
                ],
                'notes': "如遇心脏骤停，立即开始CPR。"
                        "如遇大量出血，立即压迫止血。"
            },
            'security_breach': {
                'analysis': "检测到安全入侵事件，可能有可疑人员闯入。"
                           "多模态数据显示异常活动特征。",
                'risk_assessment': "安全风险等级为高，存在财产损失和人员安全威胁。"
                                   "建议立即启动安全响应程序。",
                'recommendations': [
                    "通过监控画面确认可疑人员位置和数量",
                    "通知安保人员前往现场核实",
                    "锁定关键出入口，防止嫌疑人逃脱",
                    "保存监控录像作为证据",
                    "如确认非法入侵，立即报警",
                    "通知相关区域人员注意安全"
                ],
                'notes': "在确保安全的前提下进行核实，避免单独 confrontation。"
                        "优先保护人员安全，其次是财产。"
            },
            'intrusion': {
                'analysis': "传感器检测到入侵信号，可能有人非法闯入。"
                           "建议结合视觉数据进一步确认。",
                'risk_assessment': "风险等级取决于入侵位置和规模。"
                                   "建议立即核实情况。",
                'recommendations': [
                    "检查入侵传感器触发的具体位置",
                    "查看对应区域的监控画面",
                    "通知安保人员前往检查",
                    "如发现可疑人员，按安全协议处理",
                    "检查是否有门窗被破坏的痕迹",
                    "记录所有发现，以备后续调查"
                ],
                'notes': "传感器可能因动物或环境因素误触发，请仔细核实。"
            }
        }
        
        # 默认模板
        default_template = {
            'analysis': f"检测到异常活动（{event_type}），风险等级为{risk_level}。"
                       "建议结合现场情况进行综合判断。",
            'risk_assessment': "当前风险等级需要持续关注。"
                               "建议监控相关指标变化，防止情况升级。",
            'recommendations': [
                "保持警惕，持续监控相关区域",
                "记录异常情况的详细信息",
                "必要时通知相关负责人",
                "检查系统运行状态是否正常",
                "准备相应的应急处置方案",
                "保持与相关部门的通信畅通"
            ],
            'notes': "注意观察是否有其他关联异常出现。"
                    "如情况持续或恶化，请及时升级响应级别。"
        }
        
        # 使用对应模板或默认模板
        return analysis_templates.get(event_type, default_template)
    
    async def _cache_cloud_result(
        self,
        event_data: Dict[str, Any],
        cloud_analysis: Dict[str, Any]
    ):
        """
        缓存云端分析结果到本地RAG
        
        Args:
            event_data: 事件数据
            cloud_analysis: 云端分析结果
        """
        # 构建文档
        content_parts = []
        
        if 'analysis' in cloud_analysis:
            content_parts.append(f"【事件分析】{cloud_analysis['analysis']}")
        
        if 'risk_assessment' in cloud_analysis:
            content_parts.append(f"【风险评估】{cloud_analysis['risk_assessment']}")
        
        if 'recommendations' in cloud_analysis:
            recs = cloud_analysis['recommendations']
            content_parts.append(f"【处置建议】{'；'.join(recs)}")
        
        if 'notes' in cloud_analysis:
            content_parts.append(f"【注意事项】{cloud_analysis['notes']}")
        
        doc = {
            'content': '\n\n'.join(content_parts),
            'category': 'cloud_analysis',
            'event_type': event_data.get('event_type', 'unknown'),
            'risk_level': event_data.get('risk_level', 'medium'),
            'metadata': {
                'original_analysis': cloud_analysis,
                'event_timestamp': event_data.get('timestamp', time.time()),
                'cached_at': time.time(),
                'source': 'cloud'
            }
        }
        
        # 添加到本地索引
        self.local_rag.add_documents([doc])
        logger.info("Cloud analysis cached to local RAG")
    
    def _generate_fallback_analysis(self, event_data: Dict[str, Any]) -> str:
        """
        生成本地后备分析
        
        Args:
            event_data: 事件数据
        
        Returns:
            分析文本
        """
        event_type = event_data.get('event_type', '异常事件')
        risk_level = event_data.get('risk_level', '中等')
        
        fallback_analyses = {
            'fire_emergency': "检测到潜在火灾风险，建议立即核实现场情况。"
                            "如确认火灾，请立即疏散人员并拨打火警电话。",
            'medical_emergency': "检测到医疗紧急情况，建议立即评估伤者状况。"
                                "如有需要，请拨打急救电话。",
            'security_breach': "检测到安全入侵风险，建议查看监控并通知安保人员。",
            'intrusion': "检测到入侵信号，建议核实传感器触发原因。"
        }
        
        default = f"检测到{event_type}，风险等级为{risk_level}。" \
                  f"建议根据现场情况采取适当措施，并持续监控。"
        
        return fallback_analyses.get(event_type, default)
    
    def _get_default_recommendations(self, event_data: Dict[str, Any]) -> List[str]:
        """
        获取默认建议
        
        Args:
            event_data: 事件数据
        
        Returns:
            建议列表
        """
        risk_level = event_data.get('risk_level', 'medium')
        event_type = event_data.get('event_type', 'unknown')
        
        if risk_level == 'high':
            return [
                "立即通知相关负责人和应急响应团队",
                "查看实时监控画面确认现场情况",
                "准备并启动相应的应急预案",
                "保持与相关部门的通信畅通",
                "确保人员安全，必要时组织疏散",
                "记录所有相关信息以备后续调查"
            ]
        elif risk_level == 'medium':
            return [
                "提高监控级别，密切关注事态发展",
                "通知相关人员注意观察",
                "检查相关设备和系统状态",
                "准备应急预案以防情况升级",
                "记录异常情况的详细信息",
                "保持通信畅通"
            ]
        else:
            return [
                "保持常规监控，注意观察变化",
                "记录异常情况",
                "检查系统是否正常运行",
                "如情况持续或恶化，及时上报"
            ]
    
    def add_knowledge(
        self,
        documents: List[Dict[str, Any]],
        category: str = "general"
    ) -> bool:
        """
        添加知识到本地RAG
        
        Args:
            documents: 文档列表
            category: 知识分类
        
        Returns:
            是否成功
        """
        # 设置分类
        for doc in documents:
            if 'category' not in doc:
                doc['category'] = category
        
        return self.local_rag.add_documents(documents)
    
    def get_local_rag_stats(self) -> Dict[str, Any]:
        """
        获取本地RAG统计信息
        
        Returns:
            统计信息
        """
        return self.local_rag.get_statistics()
