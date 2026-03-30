"""
星河AI高级功能示例
展示框架的高级特性和优化技术
"""

import torch
import torch.nn as nn
import sys
sys.path.append('..')

from src.xinghe_ai import XingHeAI
from src.multimodal import MultimodalXingHe, ModalityTranslator
from src.adaptive_learning import AdaptiveTrainer, SelfEvolvingNetwork
from src.intelligent_optimization import IntelligentOptimizer, PerformanceMonitor

def advanced_training_pipeline():
    """高级训练流程 - 整合所有优化技术"""
    print("=" * 70)
    print("🚀 高级训练流程示例")
    print("=" * 70)
    
    # 创建模型
    model = XingHeAI(
        mode='text',
        vocab_size=10000,
        dim=256,
        num_layers=4,
        enable_adaptive_learning=True,
        enable_optimization=True
    )
    
    print(f"模型配置:")
    print(f"  模式: {model.mode}")
    print(f"  词表大小: 10,000")
    print(f"  维度: 256")
    print(f"  层数: 4")
    print(f"  总参数: {sum(p.numel() for p in model.core_model.parameters()):,}")
    
    # 训练配置
    training_config = {
        'epochs': 5,
        'batch_size': 64,
        'learning_rate': 1e-3,
        'save_path': 'xinghe_model.pt'
    }
    
    print(f"\n训练配置:")
    for key, value in training_config.items():
        print(f"  {key}: {value}")
    
    # 执行训练
    print(f"\n开始训练...")
    # 注意：这里使用模拟数据
    results = model.train(**training_config)
    
    print(f"\n训练完成!")
    print(f"训练历史: {len(results['history'])} epochs")
    print(f"性能摘要: {results['summary']}")
    
    return model

def multimodal_translation_example():
    """多模态翻译示例 - 在不同模态间转换"""
    print("\n" + "=" * 70)
    print("🔄 多模态翻译示例")
    print("=" * 70)
    
    # 创建模态翻译器
    translator = ModalityTranslator(dim=512)
    
    # 模拟特征
    batch_size = 2
    text_features = torch.randn(batch_size, 512)
    image_features = torch.randn(batch_size, 512)
    audio_features = torch.randn(batch_size, 512)
    
    print("模态翻译器:")
    print(f"  维度: 512")
    
    # 文本到图像
    print(f"\n1. 文本 → 图像:")
    text_to_image = translator.translate(text_features, 'text', 'image')
    print(f"   输入形状: {text_features.shape}")
    print(f"   输出形状: {text_to_image.shape}")
    
    # 图像到文本
    print(f"\n2. 图像 → 文本:")
    image_to_text = translator.translate(image_features, 'image', 'text')
    print(f"   输入形状: {image_features.shape}")
    print(f"   输出形状: {image_to_text.shape}")
    
    # 音频到文本
    print(f"\n3. 音频 → 文本:")
    audio_to_text = translator.translate(audio_features, 'audio', 'text')
    print(f"   输入形状: {audio_features.shape}")
    print(f"   输出形状: {audio_to_text.shape}")
    
    # 通用翻译
    print(f"\n4. 通用翻译 (文本 → 图像):")
    universal_translation = translator.translate(
        text_features, 'text', 'image'
    )
    print(f"   输入形状: {text_features.shape}")
    print(f"   输出形状: {universal_translation.shape}")

def self_evolving_network_example():
    """自进化网络示例 - 自动调整网络结构"""
    print("\n" + "=" * 70)
    print("🧬 自进化网络示例")
    print("=" * 70)
    
    # 创建自进化网络
    model = SelfEvolvingNetwork(
        input_dim=128,
        output_dim=10,
        max_neurons=256
    )
    
    print(f"初始状态:")
    print(f"  最大神经元: {model.max_neurons}")
    print(f"  活跃神经元: {model.active_neurons}")
    print(f"  总参数: {sum(p.numel() for p in model.parameters()):,}")
    
    # 模拟训练过程
    print(f"\n模拟训练过程...")
    
    for epoch in range(10):
        # 模拟性能指标
        performance = 0.5 + 0.05 * epoch + 0.02 * torch.randn(1).item()
        
        # 网络进化
        model.evolve(performance)
        
        if epoch % 3 == 0:
            print(f"  Epoch {epoch + 1}: 性能={performance:.3f}, "
                  f"活跃神经元={model.active_neurons}")
    
    print(f"\n最终状态:")
    print(f"  活跃神经元: {model.active_neurons}")
    print(f"  进化历史: {len(model.evolution_history)} 步")

def performance_monitoring_example():
    """性能监控示例 - 实时监控训练过程"""
    print("\n" + "=" * 70)
    print("📊 性能监控示例")
    print("=" * 70)
    
    # 创建监控器
    monitor = PerformanceMonitor()
    
    print("性能监控器初始化完成")
    
    # 模拟训练过程
    print(f"\n模拟训练过程 (100 steps)...")
    
    for step in range(100):
        # 模拟指标
        loss = 1.0 * (0.95 ** step) + 0.05 * torch.randn(1).item()
        accuracy = min(0.95, 0.5 + 0.005 * step + 0.02 * torch.randn(1).item())
        lr = 1e-3 * (0.9 ** (step // 10))
        grad_norm = 1.0 + 0.5 * torch.randn(1).item()
        
        # 记录指标
        monitor.log_metrics({
            'loss': max(0.01, loss),
            'accuracy': max(0, min(1, accuracy)),
            'learning_rate': lr,
            'gradient_norm': max(0.1, grad_norm)
        })
        
        # 检查异常
        if step % 20 == 0:
            alerts = monitor.check_anomalies()
            if alerts:
                print(f"  Step {step}: 警告 - {', '.join(alerts)}")
    
    # 获取摘要
    summary = monitor.get_summary()
    
    print(f"\n训练摘要:")
    print(f"  总步数: {summary['total_steps']}")
    print(f"  训练时间: {summary['training_time']:.2f}秒")
    print(f"  平均损失: {summary['loss_mean']:.4f}")
    print(f"  平均准确率: {summary['accuracy_mean']:.4f}")
    print(f"  平均学习率: {summary['learning_rate_mean']:.6f}")
    print(f"  平均梯度范数: {summary['gradient_norm_mean']:.4f}")
    print(f"  警告数量: {summary['alerts']}")

def intelligent_optimization_pipeline():
    """智能优化流程 - NAS + 剪枝 + 超参优化"""
    print("\n" + "=" * 70)
    print("⚙️ 智能优化流程示例")
    print("=" * 70)
    
    # 创建一个简单模型用于优化
    base_model = nn.Sequential(
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(128, 10)
    )
    
    print(f"基础模型:")
    print(f"  总参数: {sum(p.numel() for p in base_model.parameters()):,}")
    
    # 创建智能优化器
    optimizer = IntelligentOptimizer(
        base_model,
        enable_nas=False,  # 关闭NAS以节省时间
        enable_pruning=True,
        enable_distillation=False,
        target_sparsity=0.4
    )
    
    print(f"\n优化器配置:")
    print(f"  NAS: {optimizer.enable_nas}")
    print(f"  剪枝: {optimizer.enable_pruning}")
    print(f"  蒸馏: {optimizer.enable_distillation}")
    print(f"  目标稀疏度: 40%")
    
    # 超参数优化
    print(f"\n超参数优化:")
    best_params = None
    best_perf = 0.0
    
    for i in range(5):
        params = optimizer.hpo.suggest()
        # 模拟性能评估
        performance = 0.6 + 0.1 * torch.randn(1).item()
        
        optimizer.hpo.update(params, performance)
        
        if performance > best_perf:
            best_perf = performance
            best_params = params
        
        print(f"  建议 {i+1}: lr={params['lr']:.6f}, "
              f"batch_size={params['batch_size']}, "
              f"性能={performance:.3f}")
    
    print(f"\n最佳超参数:")
    for key, value in best_params.items():
        print(f"  {key}: {value}")
    
    # 动态剪枝
    print(f"\n动态剪枝:")
    
    # 模拟梯度
    for name, param in base_model.named_parameters():
        if param.requires_grad:
            param.grad = torch.randn_like(param) * 0.01
    
    # 应用剪枝
    optimizer.pruning.update_masks()
    optimizer.pruning.apply_masks()
    sparsity = optimizer.pruning.get_sparsity()
    
    print(f"  当前稀疏度: {sparsity*100:.1f}%")
    print(f"  目标稀疏度: 40%")
    print(f"  剪枝历史: {len(optimizer.pruning.importance_history)} 层")

def model_comparison():
    """模型对比 - 展示不同配置的模型"""
    print("\n" + "=" * 70)
    print("🔍 模型配置对比")
    print("=" * 70)
    
    configs = [
        {
            'name': '轻量级',
            'vocab_size': 10000,
            'dim': 128,
            'num_layers': 2,
            'num_heads': 2
        },
        {
            'name': '标准',
            'vocab_size': 30000,
            'dim': 512,
            'num_layers': 6,
            'num_heads': 8
        },
        {
            'name': '大模型',
            'vocab_size': 50000,
            'dim': 1024,
            'num_layers': 12,
            'num_heads': 16
        }
    ]
    
    print(f"{'配置':<10} {'词表':<8} {'维度':<8} {'层数':<8} {'头数':<8} {'参数量':<15}")
    print("-" * 70)
    
    for config in configs:
        from src.xinghe_core import XingHeCore
        
        model = XingHeCore(
            vocab_size=config['vocab_size'],
            dim=config['dim'],
            num_layers=config['num_layers'],
            num_heads=config['num_heads']
        )
        
        param_count = sum(p.numel() for p in model.parameters())
        
        print(f"{config['name']:<10} {config['vocab_size']:<8} "
              f"{config['dim']:<8} {config['num_layers']:<8} "
              f"{config['num_heads']:<8} {param_count:<15,}")

if __name__ == "__main__":
    print("🌌 星河AI框架 - 高级功能示例")
    print("=" * 70)
    
    examples = [
        ("高级训练流程", advanced_training_pipeline),
        ("多模态翻译", multimodal_translation_example),
        ("自进化网络", self_evolving_network_example),
        ("性能监控", performance_monitoring_example),
        ("智能优化流程", intelligent_optimization_pipeline),
        ("模型对比", model_comparison)
    ]
    
    for name, func in examples:
        try:
            print(f"\n{'='*70}")
            print(f"运行: {name}")
            print(f"{'='*70}")
            func()
        except Exception as e:
            print(f"❌ {name} 出错: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("✅ 所有高级示例运行完成!")
    print("=" * 70)