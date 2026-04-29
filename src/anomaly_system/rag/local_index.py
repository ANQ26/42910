"""
本地边缘RAG索引模块

支持离线分析的轻量级向量索引。

核心功能：
1. 轻量级向量索引 (FAISS Lite / HNSWLite)
2. 本地知识库存储 (SQLite)
3. 增量更新机制
4. 低内存占用优化
"""

import os
import json
import sqlite3
import time
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import numpy as np

from loguru import logger


class LocalRAGIndex:
    """
    本地RAG索引
    
    特性：
    - 轻量级嵌入模型
    - 高效向量搜索
    - SQLite元数据存储
    - 增量更新
    """
    
    def __init__(
        self,
        index_path: str = "./data/rag_index",
        embedding_model: str = "all-MiniLM-L6-v2",
        index_type: str = "hnsw"
    ):
        """
        初始化本地RAG索引
        
        Args:
            index_path: 索引存储路径
            embedding_model: 嵌入模型名称
            index_type: 索引类型 (hnsw, flat)
        """
        self.index_path = Path(index_path)
        self.embedding_model_name = embedding_model
        self.index_type = index_type
        
        # 确保目录存在
        self.index_path.mkdir(parents=True, exist_ok=True)
        
        # 组件
        self.embedding_model = None
        self.embedding_dim = None
        self.index = None
        self.metadata_db = None
        
        # 状态
        self.is_loaded = False
        self.is_initialized = False
        
        logger.info(f"Local RAG Index initialized at: {index_path}")
    
    def initialize(self) -> bool:
        """
        初始化RAG组件
        
        Returns:
            是否初始化成功
        """
        try:
            # 1. 初始化嵌入模型
            logger.info(f"Loading embedding model: {self.embedding_model_name}")
            
            try:
                from sentence_transformers import SentenceTransformer
                self.embedding_model = SentenceTransformer(self.embedding_model_name)
                self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
                logger.info(f"Embedding model loaded, dimension: {self.embedding_dim}")
            except ImportError:
                logger.warning("sentence-transformers not installed, using dummy embeddings")
                self.embedding_dim = 384  # 默认维度
                self.embedding_model = DummyEmbedder(self.embedding_dim)
            
            # 2. 初始化向量索引
            self._init_vector_index()
            
            # 3. 初始化元数据存储
            self._init_metadata_db()
            
            self.is_initialized = True
            logger.info("Local RAG Index initialized successfully")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize Local RAG Index: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _init_vector_index(self):
        """初始化向量索引"""
        try:
            import faiss
            
            index_file = self.index_path / "vector_index.faiss"
            
            if index_file.exists():
                # 加载现有索引
                logger.info(f"Loading existing vector index from: {index_file}")
                self.index = faiss.read_index(str(index_file))
                self.is_loaded = True
                logger.info(f"Vector index loaded, total vectors: {self.index.ntotal}")
            else:
                # 创建新索引
                logger.info(f"Creating new {self.index_type} index")
                
                if self.index_type == 'hnsw':
                    # HNSW索引 - 适合高维向量和实时搜索
                    self.index = faiss.IndexHNSWFlat(self.embedding_dim, 32)  # 32个邻居
                else:
                    # 扁平索引 - 适合小数据集
                    self.index = faiss.IndexFlatIP(self.embedding_dim)
                
                self.is_loaded = True
                logger.info("Vector index created")
                
        except ImportError:
            logger.warning("FAISS not installed, using simple index")
            self.index = SimpleVectorIndex(self.embedding_dim)
            self.is_loaded = True
    
    def _init_metadata_db(self):
        """初始化元数据数据库"""
        db_file = self.index_path / "metadata.db"
        
        self.metadata_db = sqlite3.connect(
            str(db_file),
            check_same_thread=False
        )
        
        # 创建表
        cursor = self.metadata_db.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vector_id INTEGER UNIQUE,
                content TEXT,
                category TEXT,
                event_type TEXT,
                risk_level TEXT,
                metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # 创建索引
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_category ON documents(category)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_event_type ON documents(event_type)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_risk_level ON documents(risk_level)')
        
        self.metadata_db.commit()
        
        logger.info(f"Metadata database initialized at: {db_file}")
    
    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        batch_size: int = 32
    ) -> bool:
        """
        向RAG索引添加文档
        
        Args:
            documents: 文档列表，每个文档格式：
                {
                    'content': '文本内容',
                    'category': '安全规范/应急预案/历史案例',
                    'event_type': '火灾/入侵/医疗紧急',
                    'risk_level': 'high/medium/low',
                    'metadata': {...}
                }
            batch_size: 批处理大小
        
        Returns:
            是否成功
        """
        if not self.is_initialized and not self.initialize():
            return False
        
        if not documents:
            logger.warning("No documents to add")
            return True
        
        try:
            total_added = 0
            
            # 分批处理
            for i in range(0, len(documents), batch_size):
                batch = documents[i:i + batch_size]
                
                # 提取内容
                contents = [doc.get('content', '') for doc in batch]
                
                # 生成嵌入
                embeddings = self._generate_embeddings(contents)
                
                # 添加到向量索引
                start_id = self.index.ntotal if hasattr(self.index, 'ntotal') else 0
                self._add_to_index(embeddings)
                
                # 存储元数据
                cursor = self.metadata_db.cursor()
                
                for idx, doc in enumerate(batch):
                    vector_id = start_id + idx
                    
                    cursor.execute('''
                        INSERT OR REPLACE INTO documents 
                        (vector_id, content, category, event_type, risk_level, metadata)
                        VALUES (?, ?, ?, ?, ?, ?)
                    ''', (
                        vector_id,
                        doc.get('content', ''),
                        doc.get('category', 'general'),
                        doc.get('event_type', 'unknown'),
                        doc.get('risk_level', 'medium'),
                        json.dumps(doc.get('metadata', {}), ensure_ascii=False)
                    ))
                
                self.metadata_db.commit()
                total_added += len(batch)
                
                logger.debug(f"Added batch of {len(batch)} documents, total: {total_added}")
            
            logger.info(f"Successfully added {total_added} documents to RAG index")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        生成文本嵌入
        
        Args:
            texts: 文本列表
        
        Returns:
            嵌入向量数组
        """
        if self.embedding_model is None:
            return np.zeros((len(texts), self.embedding_dim), dtype=np.float32)
        
        try:
            # 使用sentence-transformers
            embeddings = self.embedding_model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False
            )
            
            return embeddings.astype(np.float32)
            
        except Exception as e:
            logger.warning(f"Embedding generation failed: {e}")
            # 返回随机向量作为后备
            return np.random.rand(len(texts), self.embedding_dim).astype(np.float32)
    
    def _add_to_index(self, embeddings: np.ndarray):
        """添加向量到索引"""
        try:
            import faiss
            
            if isinstance(self.index, faiss.Index):
                self.index.add(embeddings)
            else:
                # SimpleVectorIndex
                self.index.add(embeddings)
                
        except ImportError:
            # SimpleVectorIndex
            self.index.add(embeddings)
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, List[str]]] = None
    ) -> List[Dict[str, Any]]:
        """
        语义搜索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            filters: 过滤条件 {category: [], event_type: [], risk_level: []}
        
        Returns:
            相关文档列表
        """
        if not self.is_initialized and not self.initialize():
            return []
        
        if hasattr(self.index, 'ntotal') and self.index.ntotal == 0:
            logger.warning("Vector index is empty")
            return []
        
        try:
            # 生成查询嵌入
            query_embedding = self._generate_embeddings([query])
            
            # 向量搜索（多搜索一些用于过滤）
            search_k = top_k * 3 if filters else top_k
            distances, indices = self._search_index(query_embedding, search_k)
            
            # 获取元数据
            results = []
            cursor = self.metadata_db.cursor()
            
            for idx, (distance, vector_id) in enumerate(zip(distances[0], indices[0])):
                if vector_id == -1:
                    continue
                
                # 查询元数据
                cursor.execute('''
                    SELECT content, category, event_type, risk_level, metadata
                    FROM documents WHERE vector_id = ?
                ''', (int(vector_id),))
                
                row = cursor.fetchone()
                if row:
                    doc = {
                        'vector_id': int(vector_id),
                        'content': row[0],
                        'category': row[1],
                        'event_type': row[2],
                        'risk_level': row[3],
                        'metadata': json.loads(row[4]) if row[4] else {},
                        'score': float(distance),
                        'rank': idx + 1
                    }
                    
                    # 应用过滤条件
                    if self._matches_filters(doc, filters):
                        results.append(doc)
                    
                    if len(results) >= top_k:
                        break
            
            # 按分数排序
            results.sort(key=lambda x: x['score'], reverse=True)
            
            logger.debug(f"Search for '{query[:30]}...' returned {len(results)} results")
            
            return results
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def _search_index(
        self,
        query_embedding: np.ndarray,
        top_k: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """搜索向量索引"""
        try:
            import faiss
            
            if isinstance(self.index, faiss.Index):
                distances, indices = self.index.search(query_embedding, top_k)
                return distances, indices
            else:
                # SimpleVectorIndex
                return self.index.search(query_embedding, top_k)
                
        except ImportError:
            # SimpleVectorIndex
            return self.index.search(query_embedding, top_k)
    
    def _matches_filters(
        self,
        doc: Dict[str, Any],
        filters: Optional[Dict[str, List[str]]]
    ) -> bool:
        """检查文档是否匹配过滤条件"""
        if not filters:
            return True
        
        for field, allowed_values in filters.items():
            if not allowed_values:
                continue
            
            doc_value = doc.get(field)
            if doc_value not in allowed_values:
                return False
        
        return True
    
    def save_index(self):
        """保存索引到磁盘"""
        if not self.is_initialized:
            logger.warning("Index not initialized, nothing to save")
            return
        
        try:
            import faiss
            
            # 保存向量索引
            index_file = self.index_path / "vector_index.faiss"
            
            if isinstance(self.index, faiss.Index):
                faiss.write_index(self.index, str(index_file))
            else:
                # SimpleVectorIndex - 保存为numpy
                np.savez(
                    str(index_file.with_suffix('.npz')),
                    vectors=self.index.vectors,
                    size=self.index.size
                )
            
            # 提交数据库
            self.metadata_db.commit()
            
            logger.info(f"Index saved to {self.index_path}")
            
        except Exception as e:
            logger.error(f"Failed to save index: {e}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取索引统计信息
        
        Returns:
            统计信息字典
        """
        stats = {
            'index_path': str(self.index_path),
            'embedding_model': self.embedding_model_name,
            'embedding_dimension': self.embedding_dim,
            'index_type': self.index_type,
            'is_initialized': self.is_initialized,
            'is_loaded': self.is_loaded
        }
        
        # 向量数量
        if self.index is not None:
            if hasattr(self.index, 'ntotal'):
                stats['total_vectors'] = self.index.ntotal
            elif hasattr(self.index, 'size'):
                stats['total_vectors'] = self.index.size
        
        # 文档统计
        if self.metadata_db is not None:
            try:
                cursor = self.metadata_db.cursor()
                
                # 总数
                cursor.execute('SELECT COUNT(*) FROM documents')
                stats['total_documents'] = cursor.fetchone()[0]
                
                # 按类别统计
                cursor.execute('''
                    SELECT category, COUNT(*) 
                    FROM documents 
                    GROUP BY category
                ''')
                stats['category_distribution'] = dict(cursor.fetchall())
                
                # 按事件类型统计
                cursor.execute('''
                    SELECT event_type, COUNT(*) 
                    FROM documents 
                    GROUP BY event_type
                ''')
                stats['event_type_distribution'] = dict(cursor.fetchall())
                
            except Exception as e:
                logger.warning(f"Failed to get document statistics: {e}")
        
        return stats
    
    def clear(self):
        """清空索引"""
        if self.index is not None:
            if hasattr(self.index, 'reset'):
                self.index.reset()
        
        if self.metadata_db is not None:
            cursor = self.metadata_db.cursor()
            cursor.execute('DELETE FROM documents')
            self.metadata_db.commit()
        
        logger.info("RAG index cleared")


class DummyEmbedder:
    """
    虚拟嵌入器（用于测试或没有sentence-transformers时）
    """
    
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self._cache = {}
    
    def encode(
        self,
        texts: List[str],
        normalize_embeddings: bool = True,
        **kwargs
    ) -> np.ndarray:
        """生成虚拟嵌入"""
        np.random.seed(42)  # 固定种子确保可复现
        
        embeddings = []
        for text in texts:
            # 使用文本哈希作为种子，确保相同文本得到相同嵌入
            text_hash = hash(text) & 0xffffffff
            rng = np.random.RandomState(text_hash)
            embedding = rng.randn(self.dimension).astype(np.float32)
            
            if normalize_embeddings:
                embedding = embedding / np.linalg.norm(embedding)
            
            embeddings.append(embedding)
        
        return np.array(embeddings)


class SimpleVectorIndex:
    """
    简单向量索引（FAISS的替代方案）
    
    使用暴力搜索，适合小规模数据
    """
    
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.vectors = np.zeros((0, dimension), dtype=np.float32)
        self.size = 0
    
    def add(self, vectors: np.ndarray):
        """添加向量"""
        if self.vectors.size == 0:
            self.vectors = vectors.astype(np.float32)
        else:
            self.vectors = np.vstack([self.vectors, vectors.astype(np.float32)])
        
        self.size = len(self.vectors)
    
    def search(
        self,
        query_vectors: np.ndarray,
        top_k: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        搜索相似向量
        
        使用余弦相似度
        """
        if self.size == 0:
            return np.array([[]]), np.array([[]])
        
        # 归一化查询向量
        query_norm = query_vectors / np.linalg.norm(query_vectors, axis=1, keepdims=True)
        
        # 归一化索引向量
        index_norm = self.vectors / np.linalg.norm(self.vectors, axis=1, keepdims=True)
        
        # 计算相似度（点积 = 余弦相似度，因为已归一化）
        similarities = np.dot(query_norm, index_norm.T)
        
        # 获取top-k
        top_k = min(top_k, self.size)
        indices = np.argsort(-similarities, axis=1)[:, :top_k]
        distances = np.take_along_axis(similarities, indices, axis=1)
        
        return distances, indices
    
    def reset(self):
        """重置索引"""
        self.vectors = np.zeros((0, self.dimension), dtype=np.float32)
        self.size = 0
