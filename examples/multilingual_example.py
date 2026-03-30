"""
多语言协同编程示例

展示如何使用星河AI框架的多语言支持功能
"""

import sys
sys.path.append('..')

from src import (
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

def example_multilingual_interface():
    """示例1: 多语言接口"""
    print("=" * 80)
    print("🌐 示例1: 多语言接口")
    print("=" * 80)
    
    # 测试Python代码
    print("\n1. 调用Python代码:")
    python_code = """
result = params['a'] + params['b']
print(f"Python: {params['a']} + {params['b']} = {result}")
    """
    result = call_language('python', python_code, a=10, b=20)
    print(f"   结果: {result}")
    
    # 测试JavaScript代码
    print("\n2. 调用JavaScript代码:")
    js_code = """
const result = params.a + params.b;
console.log(`JavaScript: ${params.a} + ${params.b} = ${result}`);
const result = result;
    """
    result = call_language('javascript', js_code, a=15, b=25)
    print(f"   结果: {result}")
    
    # 测试其他语言（简化实现）
    print("\n3. 调用Rust代码:")
    rust_code = """
let result = params["a"].as_i64().unwrap() + params["b"].as_i64().unwrap();
let result = result;
    """
    result = call_language('rust', rust_code, a=5, b=7)
    print(f"   结果: {result}")

def example_cross_language_optimization():
    """示例2: 跨语言优化"""
    print("\n" + "=" * 80)
    print("⚡ 示例2: 跨语言优化")
    print("=" * 80)
    
    # 定义不同语言的实现
    implementations = {
        'python': """
result = 0
for i in range(params['n']):
    result += i
result = result
        """,
        'javascript': """
let result = 0;
for (let i = 0; i < params.n; i++) {
    result += i;
}
const result = result;
        """
    }
    
    # 基准测试
    print("\n1. 基准测试不同语言实现:")
    times = benchmark_task('sum_1000000', implementations)
    
    for language, time in times.items():
        print(f"   {language}: {time:.4f}秒")
    
    # 获取最佳实现
    best_language = cross_language_optimizer.get_best_implementation('sum_1000000')
    print(f"\n2. 最佳实现语言: {best_language}")

def example_ai_learning():
    """示例3: AI自主学习"""
    print("\n" + "=" * 80)
    print("🧠 示例3: AI自主学习")
    print("=" * 80)
    
    # 定义任务
    task = "创建一个函数，计算两个数的和"
    
    # 定义测试用例
    test_cases = [
        {'a': 1, 'b': 2, 'expected': 3},
        {'a': 10, 'b': 20, 'expected': 30},
        {'a': 5, 'b': 7, 'expected': 12}
    ]
    
    # AI学习
    print("\n1. AI学习过程:")
    learning_result = ai_learn(task, {'language': 'python'}, test_cases)
    
    print(f"   最佳得分: {learning_result['best_score']:.2f}")
    print(f"   尝试次数: {len(learning_result['attempts'])}")
    print(f"   奖励: {learning_result['reward']:.2f}")
    
    # 查看学习总结
    print("\n2. 学习总结:")
    summary = ai_learning_system.get_learning_summary()
    print(f"   总任务数: {summary['total_tasks']}")
    print(f"   最近平均得分: {summary['recent_avg_score']:.2f}")
    print(f"   探索率: {summary['exploration_rate']:.3f}")

def example_lightweight_integration():
    """示例4: 轻量化集成"""
    print("\n" + "=" * 80)
    print("🔧 示例4: 轻量化集成")
    print("=" * 80)
    
    # 注册组件
    print("\n1. 注册组件:")
    
    # 注册Python组件
    register_lightweight_component(
        'python_adder',
        'python',
        """
def add(a, b):
    return a + b
        """
    )
    print("   ✅ 注册Python组件")
    
    # 注册JavaScript组件
    register_lightweight_component(
        'js_multiplier',
        'javascript',
        """
function multiply(a, b) {
    return a * b;
}
        """
    )
    print("   ✅ 注册JavaScript组件")
    
    # 优化集成
    print("\n2. 优化组件集成:")
    integration = optimize_integration(['python_adder', 'js_multiplier'])
    
    print("   集成代码:")
    print(integration['integration_code'])
    
    print("   性能评估:")
    for key, value in integration['performance'].items():
        print(f"   {key}: {value}")

def example_complete_workflow():
    """示例5: 完整工作流"""
    print("\n" + "=" * 80)
    print("🚀 示例5: 完整工作流")
    print("=" * 80)
    
    print("\n1. 多语言实现同一功能:")
    
    # 不同语言的实现
    implementations = {
        'python': """
# Python实现 - 斐波那契数列
result = [0, 1]
for i in range(2, params['n']):
    result.append(result[i-1] + result[i-2])
result = result
        """,
        'javascript': """
// JavaScript实现 - 斐波那契数列
const result = [0, 1];
for (let i = 2; i < params.n; i++) {
    result.push(result[i-1] + result[i-2]);
}
const result = result;
        """
    }
    
    # 基准测试
    times = benchmark_task('fibonacci_20', implementations)
    print("   性能测试结果:")
    for language, time in times.items():
        print(f"   {language}: {time:.4f}秒")
    
    # 选择最佳实现
    best_language = cross_language_optimizer.get_best_implementation('fibonacci_20')
    print(f"   最佳实现: {best_language}")
    
    # AI学习优化
    print("\n2. AI学习优化:")
    task = "优化斐波那契数列计算"
    test_cases = [{'n': 10}, {'n': 15}, {'n': 20}]
    
    learning_result = ai_learn(task, {'language': best_language}, test_cases)
    print(f"   学习完成，最佳得分: {learning_result['best_score']:.2f}")
    
    # 集成到系统
    print("\n3. 集成到系统:")
    register_lightweight_component(
        f'fibonacci_{best_language}',
        best_language,
        learning_result['best_code']
    )
    
    integration = optimize_integration([f'fibonacci_{best_language}'])
    print("   集成成功!")

if __name__ == "__main__":
    print("🌌 星河AI框架 - 多语言协同编程示例")
    print("=" * 80)
    
    examples = [
        ("多语言接口", example_multilingual_interface),
        ("跨语言优化", example_cross_language_optimization),
        ("AI自主学习", example_ai_learning),
        ("轻量化集成", example_lightweight_integration),
        ("完整工作流", example_complete_workflow)
    ]
    
    for name, func in examples:
        try:
            print(f"\n{'='*80}")
            print(f"运行: {name}")
            print(f"{'='*80}")
            func()
        except Exception as e:
            print(f"❌ {name} 出错: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("✅ 所有多语言示例运行完成!")
    print("=" * 80)