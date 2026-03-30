"""
星河AI基础使用示例
展示如何使用星河AI框架进行文本和多模态任务
"""

import torch
import sys
sys.path.append('..')

from src.xinghe_ai import XingHeAI, create_text_model, create_multimodal_model

def example_1_text_classification():
    """示例1: 文本分类"""
    print("=" * 60)
    print("📝 示例1: 文本分类")
    print("=" * 60)
    
    # 创建文本模型
    model = create_text_model(
        vocab_size=30000,
        dim=512,
        num_layers=6,
        enable_adaptive_learning=True,
        enable_optimization=True
    )
    
    # 查看模型信息
    info = model.get_model_info()
    print(f"模型信息:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # 模拟训练
    print("\n开始训练...")
    # 注意：这里使用模拟数据，实际使用时需要真实数据
    train_results = model.train(
        train_data=None,
        epochs=2,
        batch_size=32,
        learning_rate=1e-3,
        verbose=True
    )
    
    # 预测示例
    sample_text = "这是一个测试文本"
    prediction = model.predict(sample_text)
    print(f"\n预测结果: {prediction}")
    
    # 生成文本
    generated = model.generate("今天天气", max_length=50)
    print(f"生成文本: {generated}")

def example_2_multimodal_fusion():
    """示例2: 多模态融合"""
    print("\n" + "=" * 60)
    print("🎨 示例2: 多模态融合")
    print("=" * 60)
    
    # 创建多模态模型
    model = create_multimodal_model(
        vocab_size=30000,
        dim=512,
        num_classes=1000,
        enable_adaptive_learning=True,
        enable_optimization=True
    )
    
    print(f"多模态模型信息:")
    info = model.get_model_info()
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # 模拟多模态输入
    print("\n执行多模态推理...")
    
    # 创建模拟输入
    batch_size = 2
    text_input = "这是一张美丽的图片"
    image_input = torch.randn(batch_size, 3, 224, 224)
    audio_input = torch.randn(batch_size, 80, 100)  # mel频谱
    temporal_input = torch.randn(batch_size, 50, 10)  # 时序数据
    
    # 多模态推理
    result = model.multimodal_inference(
        text=text_input,
        image=image_input,
        audio=audio_input,
        temporal=temporal_input
    )
    
    print(f"多模态推理结果:")
    print(f"  预测类别: {result['predictions']}")
    print(f"  融合特征形状: {result['fused_features'].shape}")
    print(f"  各模态特征: {list(result['modalities'].keys())}")

def example_3_adaptive_learning():
    """示例3: 自适应学习"""
    print("\n" + "=" * 60)
    print("🧠 示例3: 自适应学习")
    print("=" * 60)
    
    from src.adaptive_learning import (
        AdaptiveOptimizer, MetaLearner, 
        CurriculumScheduler, SelfEvolvingNetwork
    )
    
    # 创建简单模型
    model = SelfEvolvingNetwork(input_dim=128, output_dim=10, max_neurons=256)
    
    print(f"自进化网络:")
    print(f"  最大神经元数: {model.max_neurons}")
    print(f"  当前活跃神经元: {model.active_neurons}")
    
    # 模拟训练
    optimizer = AdaptiveOptimizer(model.parameters(), lr=1e-3)
    
    print(f"\n自适应优化器:")
    print(f"  初始学习率: {optimizer.lr}")
    print(f"  历史记录长度: {len(optimizer.loss_history)}")
    
    # 模拟训练步骤
    for step in range(10):
        # 模拟损失
        loss = 1.0 / (step + 1)
        
        # 自适应优化步骤
        optimizer.step(loss)
        
        # 模型进化
        accuracy = 1.0 - loss
        model.evolve(accuracy)
    
    print(f"\n训练后:")
    print(f"  活跃神经元: {model.active_neurons}")
    print(f"  学习率历史: {list(optimizer.loss_history)[-5:]}")

def example_4_intelligent_optimization():
    """示例4: 智能优化"""
    print("\n" + "=" * 60)
    print("⚡ 示例4: 智能优化")
    print("=" * 60)
    
    from src.intelligent_optimization import (
        IntelligentOptimizer, NeuralArchitectureSearch,
        HyperparameterOptimizer, DynamicPruning
    )
    
    # 创建一个简单模型用于优化
    simple_model = torch.nn.Sequential(
        torch.nn.Linear(512, 256),
        torch.nn.ReLU(),
        torch.nn.Linear(256, 128),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 10)
    )
    
    # 智能优化器
    optimizer = IntelligentOptimizer(
        simple_model,
        enable_nas=False,  # 关闭NAS因为比较耗时
        enable_pruning=True,
        enable_distillation=False
    )
    
    print(f"智能优化器配置:")
    print(f"  NAS: {optimizer.enable_nas}")
    print(f"  剪枝: {optimizer.enable_pruning}")
    print(f"  蒸馏: {optimizer.enable_distillation}")
    
    # 超参数优化
    print(f"\n超参数空间:")
    for param, (low, high) in optimizer.hpo.param_space.items():
        print(f"  {param}: [{low}, {high}]")
    
    # 建议超参数
    suggested_params = optimizer.hpo.suggest()
    print(f"\n建议的超参数:")
    for param, value in suggested_params.items():
        print(f"  {param}: {value}")
    
    # 动态剪枝
    if optimizer.enable_pruning:
        pruning = DynamicPruning(simple_model, target_sparsity=0.3)
        
        # 模拟梯度
        for name, param in simple_model.named_parameters():
            if param.requires_grad:
                param.grad = torch.randn_like(param)
        
        pruning.update_masks()
        pruning.apply_masks()
        sparsity = pruning.get_sparsity()
        
        print(f"\n剪枝结果:")
        print(f"  目标稀疏度: 30%")
        print(f"  实际稀疏度: {sparsity*100:.2f}%")

def example_5_core_components():
    """示例5: 核心组件展示"""
    print("\n" + "=" * 60)
    print("🌟 示例5: 核心组件展示")
    print("=" * 60)
    
    from src.xinghe_core import (
        StarTopologyConnector, QuantumAttention, 
        NeuromorphicMemory, XingHeCore
    )
    
    batch_size = 4
    seq_len = 10
    dim = 512
    
    # 星河拓扑连接器
    print("\n1. 星河拓扑连接器 (StarTopologyConnector)")
    star_connector = StarTopologyConnector(dim=dim, num_satellites=8)
    x = torch.randn(batch_size, seq_len, dim)
    output = star_connector(x)
    print(f"   输入形状: {x.shape}")
    print(f"   输出形状: {output.shape}")
    print(f"   卫星节点数: {star_connector.num_satellites}")
    
    # 量子注意力
    print("\n2. 量子注意力机制 (QuantumAttention)")
    quantum_attn = QuantumAttention(dim=dim, num_heads=8, num_states=4)
    output = quantum_attn(x)
    print(f"   输入形状: {x.shape}")
    print(f"   输出形状: {output.shape}")
    print(f"   量子态数量: {quantum_attn.num_states}")
    
    # 神经形态记忆
    print("\n3. 神经形态记忆 (NeuromorphicMemory)")
    memory = NeuromorphicMemory(dim=dim, stm_capacity=100, ltm_capacity=1000)
    output = memory(x, store=True)
    print(f"   输入形状: {x.shape}")
    print(f"   输出形状: {output.shape}")
    print(f"   短期记忆容量: {memory.stm_capacity}")
    print(f"   长期记忆容量: {memory.ltm_capacity}")
    
    # 完整星河核心
    print("\n4. 星河核心引擎 (XingHeCore)")
    core = XingHeCore(
        vocab_size=30000,
        dim=256,  # 使用较小维度以便快速演示
        num_layers=2,
        num_heads=4,
        num_satellites=4,
        num_quantum_states=2
    )
    
    input_ids = torch.randint(0, 30000, (batch_size, seq_len))
    outputs = core(input_ids)
    
    print(f"   输入token形状: {input_ids.shape}")
    print(f"   输出logits形状: {outputs['logits'].shape}")
    print(f"   隐藏状态形状: {outputs['hidden_states'].shape}")
    print(f"   总参数量: {sum(p.numel() for p in core.parameters()):,}")

if __name__ == "__main__":
    print("🌌 星河AI框架 - 综合示例")
    print("=" * 60)
    
    # 运行所有示例
    try:
        example_1_text_classification()
    except Exception as e:
        print(f"示例1出错: {e}")
    
    try:
        example_2_multimodal_fusion()
    except Exception as e:
        print(f"示例2出错: {e}")
    
    try:
        example_3_adaptive_learning()
    except Exception as e:
        print(f"示例3出错: {e}")
    
    try:
        example_4_intelligent_optimization()
    except Exception as e:
        print(f"示例4出错: {e}")
    
    try:
        example_5_core_components()
    except Exception as e:
        print(f"示例5出错: {e}")
    
    print("\n" + "=" * 60)
    print("✅ 所有示例运行完成!")
    print("=" * 60)