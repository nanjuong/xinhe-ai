"""
星河AI框架 - 独特的轻量级AI框架

融合星河神经网络、量子注意力、神经形态记忆等前沿技术
"""

from .xinghe_ai import XingHeAI, create_text_model, create_multimodal_model
from .xinghe_core import (
    XingHeCore,
    StarTopologyConnector,
    QuantumAttention,
    NeuromorphicMemory
)
from .adaptive_learning import (
    AdaptiveOptimizer,
    MetaLearner,
    CurriculumScheduler,
    SelfEvolvingNetwork,
    AdaptiveTrainer
)
from .multimodal import (
    MultimodalXingHe,
    ModalityTranslator,
    TextEncoder,
    ImageEncoder,
    AudioEncoder,
    TemporalEncoder
)
from .intelligent_optimization import (
    IntelligentOptimizer,
    PerformanceMonitor,
    NeuralArchitectureSearch,
    HyperparameterOptimizer,
    DynamicPruning,
    KnowledgeDistillation
)
from .multilingual import (
    MultiLanguageInterface,
    CrossLanguageOptimizer,
    AILearningSystem,
    LightweightIntegration,
    multilingual_interface,
    cross_language_optimizer,
    ai_learning_system,
    lightweight_integration,
    call_language,
    benchmark_task,
    ai_learn,
    register_lightweight_component,
    optimize_integration
)

__version__ = '1.0.0'
__author__ = '星河AI团队'
__description__ = '独特的轻量级AI框架，融合星河神经网络、量子注意力、神经形态记忆等前沿技术'

__all__ = [
    # 主框架
    'XingHeAI',
    'create_text_model',
    'create_multimodal_model',
    
    # 核心组件
    'XingHeCore',
    'StarTopologyConnector',
    'QuantumAttention',
    'NeuromorphicMemory',
    
    # 自适应学习
    'AdaptiveOptimizer',
    'MetaLearner',
    'CurriculumScheduler',
    'SelfEvolvingNetwork',
    'AdaptiveTrainer',
    
    # 多模态
    'MultimodalXingHe',
    'ModalityTranslator',
    'TextEncoder',
    'ImageEncoder',
    'AudioEncoder',
    'TemporalEncoder',
    
    # 智能优化
    'IntelligentOptimizer',
    'PerformanceMonitor',
    'NeuralArchitectureSearch',
    'HyperparameterOptimizer',
    'DynamicPruning',
    'KnowledgeDistillation',
    
    # 多语言支持
    'MultiLanguageInterface',
    'CrossLanguageOptimizer',
    'AILearningSystem',
    'LightweightIntegration',
    'multilingual_interface',
    'cross_language_optimizer',
    'ai_learning_system',
    'lightweight_integration',
    'call_language',
    'benchmark_task',
    'ai_learn',
    'register_lightweight_component',
    'optimize_integration'
]