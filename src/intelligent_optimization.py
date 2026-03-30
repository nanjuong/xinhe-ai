import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Callable
import numpy as np
from collections import deque
import time

class NeuralArchitectureSearch(nn.Module):
    """神经架构搜索 - 自动发现最优网络结构"""
    def __init__(self, input_dim: int, output_dim: int, max_layers: int = 10):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.max_layers = max_layers
        
        # 架构控制器
        self.architecture_controller = nn.Sequential(
            nn.Linear(input_dim + output_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, max_layers * 3)  # 每层: [是否使用, 神经元数, 激活函数]
        )
        
        # 激活函数选择
        self.activations = {
            0: nn.ReLU(),
            1: nn.GELU(),
            2: nn.SiLU(),
            3: nn.Mish()
        }
        
        # 已发现的架构
        self.discovered_architectures = []
        self.best_architecture = None
        self.best_performance = float('-inf')
    
    def sample_architecture(self, task_embedding: torch.Tensor) -> List[Dict]:
        """采样一个网络架构"""
        with torch.no_grad():
            # 生成架构参数
            arch_params = self.architecture_controller(task_embedding)
            arch_params = arch_params.view(self.max_layers, 3)
            
            architecture = []
            current_dim = self.input_dim
            
            for i in range(self.max_layers):
                # 是否使用这层
                use_layer = torch.sigmoid(arch_params[i, 0]) > 0.5
                
                if use_layer:
                    # 神经元数量 (16-512)
                    num_neurons = int(torch.sigmoid(arch_params[i, 1]) * 496 + 16)
                    
                    # 激活函数
                    activation_id = int(torch.argmax(F.softmax(arch_params[i, 2:], dim=0)))
                    
                    layer_config = {
                        'in_dim': current_dim,
                        'out_dim': num_neurons,
                        'activation': activation_id
                    }
                    architecture.append(layer_config)
                    current_dim = num_neurons
            
            # 输出层
            if architecture:
                architecture.append({
                    'in_dim': current_dim,
                    'out_dim': self.output_dim,
                    'activation': None
                })
        
        return architecture
    
    def build_network(self, architecture: List[Dict]) -> nn.Module:
        """根据架构配置构建网络"""
        layers = []
        
        for i, config in enumerate(architecture[:-1]):  # 除最后一层
            layers.append(nn.Linear(config['in_dim'], config['out_dim']))
            if config['activation'] is not None:
                layers.append(self.activations[config['activation']])
            layers.append(nn.LayerNorm(config['out_dim']))
            layers.append(nn.Dropout(0.1))
        
        # 输出层
        if architecture:
            layers.append(nn.Linear(architecture[-1]['in_dim'], architecture[-1]['out_dim']))
        
        return nn.Sequential(*layers)
    
    def evaluate_architecture(self, architecture: List[Dict], 
                            train_fn: Callable, val_fn: Callable) -> float:
        """评估架构性能"""
        network = self.build_network(architecture)
        
        # 快速训练
        performance = train_fn(network)
        
        # 验证
        val_performance = val_fn(network)
        
        return val_performance
    
    def search(self, num_iterations: int = 100, 
               train_fn: Callable = None, val_fn: Callable = None) -> List[Dict]:
        """执行架构搜索"""
        task_embedding = torch.randn(1, self.input_dim + self.output_dim)
        
        for iteration in range(num_iterations):
            # 采样架构
            architecture = self.sample_architecture(task_embedding)
            
            if not architecture:
                continue
            
            # 评估架构
            if train_fn and val_fn:
                performance = self.evaluate_architecture(architecture, train_fn, val_fn)
            else:
                performance = np.random.random()  # 模拟性能
            
            # 记录架构
            self.discovered_architectures.append({
                'architecture': architecture,
                'performance': performance
            })
            
            # 更新最佳架构
            if performance > self.best_performance:
                self.best_performance = performance
                self.best_architecture = architecture
        
        return self.best_architecture

class HyperparameterOptimizer:
    """超参数优化器 - 使用贝叶斯优化"""
    def __init__(self, param_space: Dict[str, Tuple]):
        self.param_space = param_space
        self.observations = []
        self.performances = []
        
        # 高斯过程代理模型
        self.gp_mean = 0.0
        self.gp_std = 1.0
    
    def suggest(self) -> Dict:
        """建议下一组超参数"""
        if len(self.observations) < 5:
            # 随机探索
            params = {}
            for param_name, (low, high) in self.param_space.items():
                if isinstance(low, int):
                    params[param_name] = np.random.randint(low, high + 1)
                else:
                    params[param_name] = np.random.uniform(low, high)
            return params
        
        # 使用贝叶斯优化
        # 这里简化实现，实际应使用高斯过程
        best_params = None
        best_expected_improvement = float('-inf')
        
        for _ in range(100):  # 随机采样候选
            candidate = {}
            for param_name, (low, high) in self.param_space.items():
                if isinstance(low, int):
                    candidate[param_name] = np.random.randint(low, high + 1)
                else:
                    candidate[param_name] = np.random.uniform(low, high)
            
            # 计算期望改进
            ei = self._expected_improvement(candidate)
            
            if ei > best_expected_improvement:
                best_expected_improvement = ei
                best_params = candidate
        
        return best_params
    
    def _expected_improvement(self, params: Dict) -> float:
        """计算期望改进"""
        # 简化的EI计算
        if not self.performances:
            return 1.0
        
        best_so_far = max(self.performances)
        
        # 基于距离估计EI
        distances = []
        for obs in self.observations:
            dist = sum((obs[k] - params[k]) ** 2 for k in params.keys())
            distances.append(np.sqrt(dist))
        
        min_distance = min(distances) if distances else 1.0
        
        # 距离越远，探索价值越高
        exploration_value = 1.0 / (1.0 + min_distance)
        
        return exploration_value
    
    def update(self, params: Dict, performance: float):
        """更新观察结果"""
        self.observations.append(params)
        self.performances.append(performance)

class DynamicPruning:
    """动态剪枝 - 根据重要性动态移除不重要的连接"""
    def __init__(self, model: nn.Module, target_sparsity: float = 0.5):
        self.model = model
        self.target_sparsity = target_sparsity
        self.masks = {}
        self.importance_history = {}
        
        self._initialize_masks()
    
    def _initialize_masks(self):
        """初始化剪枝掩码"""
        for name, param in self.model.named_parameters():
            if 'weight' in name and param.dim() > 1:
                self.masks[name] = torch.ones_like(param, dtype=torch.bool)
                self.importance_history[name] = deque(maxlen=100)
    
    def compute_importance(self, param: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        """计算参数重要性（基于梯度幅度）"""
        importance = (param * grad).abs()
        return importance
    
    def update_masks(self):
        """更新剪枝掩码"""
        for name, param in self.model.named_parameters():
            if name not in self.masks:
                continue
            
            if param.grad is not None:
                # 计算重要性
                importance = self.compute_importance(param, param.grad)
                self.importance_history[name].append(importance.mean().item())
                
                # 根据重要性更新掩码
                flat_importance = importance.view(-1)
                k = int(flat_importance.numel() * (1 - self.target_sparsity))
                
                if k > 0:
                    threshold = torch.topk(flat_importance, k)[0][-1]
                    self.masks[name] = (importance >= threshold)
    
    def apply_masks(self):
        """应用剪枝掩码"""
        for name, param in self.model.named_parameters():
            if name in self.masks:
                param.data *= self.masks[name].float()
    
    def get_sparsity(self) -> float:
        """获取当前稀疏度"""
        total_params = 0
        zero_params = 0
        
        for name, param in self.model.named_parameters():
            if name in self.masks:
                total_params += param.numel()
                zero_params += (self.masks[name] == 0).sum().item()
        
        return zero_params / total_params if total_params > 0 else 0.0

class KnowledgeDistillation:
    """知识蒸馏 - 将大模型知识转移到小模型"""
    def __init__(self, teacher: nn.Module, student: nn.Module, 
                 temperature: float = 4.0, alpha: float = 0.7):
        self.teacher = teacher
        self.student = student
        self.temperature = temperature
        self.alpha = alpha  # 蒸馏损失权重
        
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False
    
    def distillation_loss(self, student_logits: torch.Tensor, 
                         teacher_logits: torch.Tensor, 
                         labels: torch.Tensor) -> torch.Tensor:
        """计算蒸馏损失"""
        # 软目标损失
        soft_targets = F.softmax(teacher_logits / self.temperature, dim=-1)
        soft_predictions = F.log_softmax(student_logits / self.temperature, dim=-1)
        
        distillation_loss = F.kl_div(
            soft_predictions, soft_targets, reduction='batchmean'
        ) * (self.temperature ** 2)
        
        # 硬目标损失
        hard_loss = F.cross_entropy(student_logits, labels)
        
        # 组合损失
        total_loss = self.alpha * distillation_loss + (1 - self.alpha) * hard_loss
        
        return total_loss
    
    def train_step(self, inputs: torch.Tensor, labels: torch.Tensor,
                   optimizer: torch.optim.Optimizer) -> Dict[str, float]:
        """执行一步蒸馏训练"""
        self.student.train()
        optimizer.zero_grad()
        
        # 教师预测
        with torch.no_grad():
            teacher_outputs = self.teacher(inputs)
            if isinstance(teacher_outputs, dict):
                teacher_logits = teacher_outputs['logits']
            else:
                teacher_logits = teacher_outputs
        
        # 学生预测
        student_outputs = self.student(inputs)
        if isinstance(student_outputs, dict):
            student_logits = student_outputs['logits']
        else:
            student_logits = student_outputs
        
        # 计算损失
        loss = self.distillation_loss(student_logits, teacher_logits, labels)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        return {
            'loss': loss.item(),
            'student_acc': (student_logits.argmax(dim=-1) == labels).float().mean().item(),
            'teacher_acc': (teacher_logits.argmax(dim=-1) == labels).float().mean().item()
        }

class IntelligentOptimizer:
    """智能优化器 - 整合多种优化技术"""
    def __init__(
        self,
        model: nn.Module,
        enable_nas: bool = False,
        enable_pruning: bool = False,
        enable_distillation: bool = False,
        target_sparsity: float = 0.5
    ):
        self.model = model
        self.enable_nas = enable_nas
        self.enable_pruning = enable_pruning
        self.enable_distillation = enable_distillation
        
        # 神经架构搜索
        if enable_nas:
            self.nas = NeuralArchitectureSearch(
                input_dim=512, output_dim=1000
            )
        
        # 动态剪枝
        if enable_pruning:
            self.pruning = DynamicPruning(model, target_sparsity)
        
        # 知识蒸馏
        if enable_distillation:
            # 需要单独设置教师模型
            self.distillation = None
        
        # 超参数优化
        self.hpo = HyperparameterOptimizer({
            'lr': (1e-5, 1e-2),
            'batch_size': (16, 256),
            'dropout': (0.0, 0.5)
        })
        
        # 性能监控
        self.performance_history = deque(maxlen=1000)
        self.optimization_stats = {
            'nas_searches': 0,
            'pruning_steps': 0,
            'distillation_steps': 0,
            'hpo_suggestions': 0
        }
    
    def optimize(self, train_fn: Callable, val_fn: Callable, 
                num_iterations: int = 100) -> Dict:
        """执行智能优化"""
        results = {}
        
        # 1. 神经架构搜索
        if self.enable_nas and hasattr(self, 'nas'):
            print("Running Neural Architecture Search...")
            best_arch = self.nas.search(num_iterations=20, 
                                       train_fn=train_fn, val_fn=val_fn)
            results['best_architecture'] = best_arch
            self.optimization_stats['nas_searches'] += 1
        
        # 2. 超参数优化
        print("Optimizing Hyperparameters...")
        best_params = None
        best_performance = float('-inf')
        
        for _ in range(10):
            params = self.hpo.suggest()
            # 这里应该实际训练和评估
            performance = np.random.random()  # 模拟
            
            self.hpo.update(params, performance)
            
            if performance > best_performance:
                best_performance = performance
                best_params = params
        
        results['best_hyperparameters'] = best_params
        self.optimization_stats['hpo_suggestions'] += 10
        
        # 3. 动态剪枝
        if self.enable_pruning and hasattr(self, 'pruning'):
            print("Applying Dynamic Pruning...")
            self.pruning.update_masks()
            self.pruning.apply_masks()
            sparsity = self.pruning.get_sparsity()
            results['sparsity'] = sparsity
            self.optimization_stats['pruning_steps'] += 1
        
        results['optimization_stats'] = self.optimization_stats
        
        return results
    
    def train_step_with_optimization(self, *args, **kwargs) -> Dict:
        """执行带优化的训练步骤"""
        # 这里应该整合所有优化技术
        # 简化实现
        return {'status': 'optimized'}

class PerformanceMonitor:
    """性能监控器 - 实时监控模型性能"""
    def __init__(self):
        self.metrics_history = {
            'loss': deque(maxlen=1000),
            'accuracy': deque(maxlen=1000),
            'learning_rate': deque(maxlen=1000),
            'gradient_norm': deque(maxlen=1000),
            'inference_time': deque(maxlen=100)
        }
        
        self.alerts = []
        self.start_time = time.time()
    
    def log_metric(self, metric_name: str, value: float):
        """记录指标"""
        if metric_name in self.metrics_history:
            self.metrics_history[metric_name].append(value)
    
    def log_metrics(self, metrics: Dict[str, float]):
        """记录多个指标"""
        for name, value in metrics.items():
            self.log_metric(name, value)
    
    def check_anomalies(self) -> List[str]:
        """检查异常"""
        alerts = []
        
        # 检查损失爆炸
        if len(self.metrics_history['loss']) > 10:
            recent_losses = list(self.metrics_history['loss'])[-10:]
            if max(recent_losses) > 10 * min(recent_losses):
                alerts.append("Loss explosion detected!")
        
        # 检查梯度消失
        if len(self.metrics_history['gradient_norm']) > 10:
            recent_grads = list(self.metrics_history['gradient_norm'])[-10:]
            if max(recent_grads) < 1e-6:
                alerts.append("Gradient vanishing detected!")
        
        # 检查过拟合
        # 这里需要验证集准确率
        
        self.alerts.extend(alerts)
        return alerts
    
    def get_summary(self) -> Dict:
        """获取性能摘要"""
        summary = {
            'training_time': time.time() - self.start_time,
            'total_steps': len(self.metrics_history['loss']),
            'alerts': len(self.alerts)
        }
        
        for metric_name, history in self.metrics_history.items():
            if history:
                summary[f'{metric_name}_mean'] = np.mean(history)
                summary[f'{metric_name}_std'] = np.std(history)
                summary[f'{metric_name}_min'] = min(history)
                summary[f'{metric_name}_max'] = max(history)
        
        return summary
    
    def plot_metrics(self):
        """绘制指标图表（需要matplotlib）"""
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            
            # 损失曲线
            if self.metrics_history['loss']:
                axes[0, 0].plot(self.metrics_history['loss'])
                axes[0, 0].set_title('Loss')
                axes[0, 0].set_xlabel('Step')
                axes[0, 0].set_ylabel('Loss')
            
            # 准确率曲线
            if self.metrics_history['accuracy']:
                axes[0, 1].plot(self.metrics_history['accuracy'])
                axes[0, 1].set_title('Accuracy')
                axes[0, 1].set_xlabel('Step')
                axes[0, 1].set_ylabel('Accuracy')
            
            # 学习率曲线
            if self.metrics_history['learning_rate']:
                axes[1, 0].plot(self.metrics_history['learning_rate'])
                axes[1, 0].set_title('Learning Rate')
                axes[1, 0].set_xlabel('Step')
                axes[1, 0].set_ylabel('LR')
            
            # 梯度范数
            if self.metrics_history['gradient_norm']:
                axes[1, 1].plot(self.metrics_history['gradient_norm'])
                axes[1, 1].set_title('Gradient Norm')
                axes[1, 1].set_xlabel('Step')
                axes[1, 1].set_ylabel('Norm')
            
            plt.tight_layout()
            plt.savefig('training_metrics.png')
            plt.close()
            
        except ImportError:
            print("matplotlib not available for plotting")