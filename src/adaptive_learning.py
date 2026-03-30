import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from collections import deque
import math

class AdaptiveOptimizer(nn.Module):
    """自适应优化器 - 根据训练状态动态调整学习策略"""
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        warmup_steps: int = 4000
    ):
        super().__init__()
        self.params = list(params)
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        
        self.state = {}
        self.step_count = 0
        
        # 自适应学习率调节器
        self.lr_controller = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # 性能历史
        self.loss_history = deque(maxlen=100)
        self.grad_history = deque(maxlen=100)
        
        self._init_state()
    
    def _init_state(self):
        for p in self.params:
            if p.requires_grad:
                self.state[p] = {
                    'exp_avg': torch.zeros_like(p.data),
                    'exp_avg_sq': torch.zeros_like(p.data),
                    'step': 0
                }
    
    def compute_adaptive_lr(self, loss: float, grad_norm: float) -> float:
        """根据训练状态计算自适应学习率"""
        self.loss_history.append(loss)
        self.grad_history.append(grad_norm)
        
        if len(self.loss_history) < 10:
            return self.lr
        
        # 计算趋势特征
        recent_loss = np.mean(list(self.loss_history)[-10:])
        old_loss = np.mean(list(self.loss_history)[:10])
        loss_trend = (recent_loss - old_loss) / (abs(old_loss) + 1e-8)
        
        recent_grad = np.mean(list(self.grad_history)[-10:])
        grad_variance = np.var(list(self.grad_history))
        
        # 构建特征向量
        features = torch.tensor([
            loss_trend,
            recent_grad / (grad_variance + 1e-8),
            self.step_count / self.warmup_steps,
            math.log10(self.lr + 1e-10)
        ], dtype=torch.float32).unsqueeze(0)
        
        # 预测学习率调整因子
        with torch.no_grad():
            adjustment = self.lr_controller(features).item()
        
        # 应用warmup
        if self.step_count < self.warmup_steps:
            warmup_factor = self.step_count / self.warmup_steps
            adjustment *= warmup_factor
        
        return self.lr * adjustment
    
    def step(self, loss: Optional[float] = None):
        self.step_count += 1
        
        # 计算梯度范数
        grad_norm = 0.0
        for p in self.params:
            if p.grad is not None:
                grad_norm += p.grad.data.norm(2).item() ** 2
        grad_norm = grad_norm ** 0.5
        
        # 计算自适应学习率
        if loss is not None:
            current_lr = self.compute_adaptive_lr(loss, grad_norm)
        else:
            current_lr = self.lr
        
        for p in self.params:
            if p.grad is None:
                continue
            
            grad = p.grad.data
            state = self.state[p]
            
            # 权重衰减
            if self.weight_decay != 0:
                grad = grad.add(p.data, alpha=self.weight_decay)
            
            # 自适应动量
            exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
            beta1, beta2 = self.betas
            
            state['step'] += 1
            
            # 偏差修正
            bias_correction1 = 1 - beta1 ** state['step']
            bias_correction2 = 1 - beta2 ** state['step']
            
            # 更新动量
            exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            
            # 计算自适应学习率
            step_size = current_lr / bias_correction1
            
            # 计算分母
            denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(self.eps)
            
            # 更新参数
            p.data.addcdiv_(exp_avg, denom, value=-step_size)
    
    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

class MetaLearner(nn.Module):
    """元学习器 - 学习如何学习"""
    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        # 任务编码器
        self.task_encoder = nn.LSTM(
            input_dim, hidden_dim, 
            num_layers=2, 
            batch_first=True,
            dropout=0.1
        )
        
        # 快速适应网络
        self.fast_adaptation = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
        
        # 慢速学习网络
        self.slow_learning = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, input_dim)
        )
        
        # 门控机制
        self.gate = nn.Linear(hidden_dim * 2, 1)
    
    def forward(self, task_sequence: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            task_sequence: [batch, seq_len, input_dim]
        Returns:
            fast_weights: 快速适应权重
            slow_weights: 慢速学习权重
        """
        # 编码任务
        encoded, (hidden, cell) = self.task_encoder(task_sequence)
        task_repr = hidden[-1]  # [batch, hidden_dim]
        
        # 快速适应
        fast_weights = self.fast_adaptation(task_repr)
        
        # 慢速学习
        slow_weights = self.slow_learning(task_repr)
        
        # 动态门控
        combined = torch.cat([task_repr, task_repr], dim=-1)
        gate = torch.sigmoid(self.gate(combined))
        
        # 融合
        final_weights = gate * fast_weights + (1 - gate) * slow_weights
        
        return final_weights, fast_weights, slow_weights

class CurriculumScheduler:
    """课程学习调度器 - 自动调整训练难度"""
    def __init__(
        self,
        initial_difficulty: float = 0.1,
        max_difficulty: float = 1.0,
        patience: int = 10,
        improvement_threshold: float = 0.01
    ):
        self.current_difficulty = initial_difficulty
        self.max_difficulty = max_difficulty
        self.patience = patience
        self.improvement_threshold = improvement_threshold
        
        self.performance_history = deque(maxlen=patience)
        self.steps_without_improvement = 0
    
    def should_increase_difficulty(self, current_performance: float) -> bool:
        """判断是否应该增加难度"""
        self.performance_history.append(current_performance)
        
        if len(self.performance_history) < self.patience:
            return False
        
        # 计算近期性能趋势
        recent_mean = np.mean(list(self.performance_history)[-5:])
        old_mean = np.mean(list(self.performance_history)[:5])
        
        improvement = recent_mean - old_mean
        
        if improvement > self.improvement_threshold:
            self.steps_without_improvement = 0
            return True
        else:
            self.steps_without_improvement += 1
            return False
    
    def update_difficulty(self, performance: float) -> float:
        """更新难度级别"""
        if self.should_increase_difficulty(performance):
            self.current_difficulty = min(
                self.current_difficulty * 1.1,
                self.max_difficulty
            )
        elif self.steps_without_improvement > self.patience:
            # 如果长时间没有进步，稍微降低难度
            self.current_difficulty = max(
                self.current_difficulty * 0.9,
                0.1
            )
            self.steps_without_improvement = 0
        
        return self.current_difficulty
    
    def sample_batch(self, dataset, batch_size: int):
        """根据当前难度采样批次"""
        # 根据难度选择样本复杂度
        num_complex_samples = int(batch_size * self.current_difficulty)
        num_simple_samples = batch_size - num_complex_samples
        
        # 这里简化处理，实际应根据数据集特性实现
        indices = np.random.choice(len(dataset), batch_size, replace=False)
        return indices

class SelfEvolvingNetwork(nn.Module):
    """自进化网络 - 自动调整网络结构"""
    def __init__(self, input_dim: int, output_dim: int, max_neurons: int = 512):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.max_neurons = max_neurons
        
        # 动态层
        self.layers = nn.ModuleList([
            nn.Linear(input_dim, max_neurons),
            nn.Linear(max_neurons, max_neurons),
            nn.Linear(max_neurons, output_dim)
        ])
        
        # 神经元重要性评分
        self.importance_scores = nn.Parameter(torch.ones(max_neurons))
        
        # 结构控制器
        self.structure_controller = nn.Sequential(
            nn.Linear(max_neurons * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, max_neurons),
            nn.Sigmoid()
        )
        
        self.active_neurons = max_neurons
        self.evolution_history = []
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 第一层
        x = torch.relu(self.layers[0](x))
        x = x * torch.sigmoid(self.importance_scores)
        
        # 第二层（动态剪枝）
        x = torch.relu(self.layers[1](x))
        
        # 只保留重要的神经元
        if self.training:
            mask = (self.importance_scores > 0.1).float()
            x = x * mask
        
        # 输出层
        x = self.layers[2](x)
        
        return x
    
    def evolve(self, performance_metric: float):
        """根据性能指标进化网络结构"""
        self.evolution_history.append(performance_metric)
        
        if len(self.evolution_history) < 10:
            return
        
        # 计算神经元重要性
        with torch.no_grad():
            # 基于梯度计算重要性
            grad_norms = []
            for p in self.parameters():
                if p.grad is not None:
                    grad_norms.append(p.grad.norm().item())
            
            avg_grad = np.mean(grad_norms) if grad_norms else 0
            
            # 更新重要性分数
            if performance_metric > np.mean(self.evolution_history[-10:]):
                # 性能提升，增强活跃神经元
                self.importance_scores.data += 0.01 * torch.randn_like(self.importance_scores) * avg_grad
            else:
                # 性能下降，剪枝不重要的神经元
                self.importance_scores.data *= 0.99
            
            # 更新活跃神经元数量
            self.active_neurons = int((self.importance_scores > 0.1).sum().item())
            
            # 确保至少有最小数量的神经元
            self.active_neurons = max(self.active_neurons, self.max_neurons // 4)

class AdaptiveTrainer:
    """自适应训练器 - 整合所有自适应机制"""
    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 1e-3,
        use_meta_learning: bool = True,
        use_curriculum: bool = True,
        use_self_evolving: bool = True
    ):
        self.model = model
        self.use_meta_learning = use_meta_learning
        self.use_curriculum = use_curriculum
        self.use_self_evolving = use_self_evolving
        
        # 自适应优化器
        self.optimizer = AdaptiveOptimizer(
            model.parameters(),
            lr=learning_rate
        )
        
        # 元学习器
        if use_meta_learning:
            self.meta_learner = MetaLearner(input_dim=512)
            self.meta_optimizer = optim.Adam(self.meta_learner.parameters(), lr=1e-4)
        
        # 课程调度器
        if use_curriculum:
            self.curriculum = CurriculumScheduler()
        
        # 自进化（如果模型支持）
        if use_self_evolving and hasattr(model, 'evolve'):
            self.self_evolving = True
        else:
            self.self_evolving = False
        
        self.training_history = []
    
    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: callable
    ) -> Dict[str, float]:
        """执行一个训练步骤"""
        self.model.train()
        self.optimizer.zero_grad()
        
        # 前向传播
        outputs = self.model(**batch)
        loss = loss_fn(outputs, batch)
        
        # 反向传播
        loss.backward()
        
        # 计算梯度范数
        grad_norm = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                grad_norm += p.grad.norm().item() ** 2
        grad_norm = grad_norm ** 0.5
        
        # 自适应优化步骤
        self.optimizer.step(loss.item())
        
        # 元学习更新
        if self.use_meta_learning and hasattr(self, 'meta_learner'):
            self._meta_learning_step(batch)
        
        # 自进化
        if self.self_evolving:
            accuracy = 1.0 - loss.item()  # 简化的性能指标
            self.model.evolve(accuracy)
        
        # 记录历史
        metrics = {
            'loss': loss.item(),
            'grad_norm': grad_norm,
            'lr': self.optimizer.lr
        }
        
        if self.use_curriculum:
            metrics['difficulty'] = self.curriculum.current_difficulty
        
        if self.self_evolving and hasattr(self.model, 'active_neurons'):
            metrics['active_neurons'] = self.model.active_neurons
        
        self.training_history.append(metrics)
        
        return metrics
    
    def _meta_learning_step(self, batch: Dict[str, torch.Tensor]):
        """执行元学习步骤"""
        # 这里简化处理，实际应根据任务序列进行元学习
        pass
    
    def get_training_summary(self) -> Dict[str, Any]:
        """获取训练摘要"""
        if not self.training_history:
            return {}
        
        recent_history = self.training_history[-100:]
        
        return {
            'avg_loss': np.mean([h['loss'] for h in recent_history]),
            'avg_grad_norm': np.mean([h['grad_norm'] for h in recent_history]),
            'current_lr': self.optimizer.lr,
            'total_steps': len(self.training_history)
        }