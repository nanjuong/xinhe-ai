#!/usr/bin/env python3
"""
多语言协同编程测试脚本

测试不同编程语言的调用和执行
"""

from src.multilingual import call_language, benchmark_task, ai_learn, register_lightweight_component, optimize_integration

def test_python():
    """测试Python代码执行"""
    print("\n=== 测试Python代码 ===")
    code = """
result = sum(range(100))
print(f'Python: Sum of 1-99 = {result}')
"""
    result = call_language('python', code)
    print(f"结果: {result}")

def test_javascript():
    """测试JavaScript代码执行"""
    print("\n=== 测试JavaScript代码 ===")
    code = """
    let sum = 0;
    for (let i = 0; i < 100; i++) {
        sum += i;
    }
    console.log(`JavaScript: Sum of 1-99 = ${sum}`);
    let result = sum;
    """
    result = call_language('javascript', code)
    print(f"结果: {result}")

def test_c():
    """测试C代码执行"""
    print("\n=== 测试C代码 ===")
    code = """
    int sum = 0;
    for (int i = 0; i < 100; i++) {
        sum += i;
    }
    printf("C: Sum of 1-99 = %d\n", sum);
    """
    result = call_language('c', code)
    print(f"结果: {result}")

def test_cpp():
    """测试C++代码执行"""
    print("\n=== 测试C++代码 ===")
    code = """
    int sum = 0;
    for (int i = 0; i < 100; i++) {
        sum += i;
    }
    cout << "C++: Sum of 1-99 = " << sum << endl;
    """
    result = call_language('cpp', code)
    print(f"结果: {result}")

def test_csharp():
    """测试C#代码执行"""
    print("\n=== 测试C#代码 ===")
    code = """
    int sum = 0;
    for (int i = 0; i < 100; i++) {
        sum += i;
    }
    Console.WriteLine($"C#: Sum of 1-99 = {sum}");
    """
    result = call_language('csharp', code)
    print(f"结果: {result}")

def test_java():
    """测试Java代码执行"""
    print("\n=== 测试Java代码 ===")
    code = """
    int sum = 0;
    for (int i = 0; i < 100; i++) {
        sum += i;
    }
    System.out.println("Java: Sum of 1-99 = " + sum);
    """
    result = call_language('java', code)
    print(f"结果: {result}")

def test_benchmark():
    """测试跨语言基准测试"""
    print("\n=== 测试跨语言基准测试 ===")
    implementations = {
        'python': "result = sum(range(1000000))",
        'javascript': "let sum = 0; for (let i = 0; i < 1000000; i++) { sum += i; } let result = sum;",
        'c': "int sum = 0; for (int i = 0; i < 1000000; i++) { sum += i; } printf(\"%d\", sum);",
        'cpp': "int sum = 0; for (int i = 0; i < 1000000; i++) { sum += i; } cout << sum << endl;",
        'csharp': "int sum = 0; for (int i = 0; i < 1000000; i++) { sum += i; } Console.WriteLine(sum);",
        'java': "int sum = 0; for (int i = 0; i < 1000000; i++) { sum += i; } System.out.println(sum);"
    }
    
    results = benchmark_task('sum_1M', implementations)
    print(f"基准测试结果: {results}")

def test_ai_learning():
    """测试AI自主学习系统"""
    print("\n=== 测试AI自主学习系统 ===")
    task = "计算1到100的和"
    context = {"description": "编写代码计算1到100的和并返回结果"}
    test_cases = [{}]
    
    result = ai_learn(task, context, test_cases)
    print(f"AI学习结果: {result}")

def test_lightweight_integration():
    """测试轻量化集成"""
    print("\n=== 测试轻量化集成 ===")
    # 注册组件
    register_lightweight_component('sum_python', 'python', "def sum_python(n): return sum(range(n))")
    register_lightweight_component('sum_c', 'c', "int sum_c(int n) { int s = 0; for (int i = 0; i < n; i++) s += i; return s; }")
    
    # 优化集成
    integration_result = optimize_integration(['sum_python', 'sum_c'])
    print(f"集成优化结果: {integration_result}")

if __name__ == "__main__":
    print("开始多语言协同编程测试...")
    
    # 测试各种语言
    test_python()
    test_javascript()
    test_c()
    test_cpp()
    test_csharp()
    test_java()
    
    # 测试其他功能
    test_benchmark()
    test_ai_learning()
    test_lightweight_integration()
    
    print("\n测试完成！")
