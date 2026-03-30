# 贡献指南

感谢您对本项目的兴趣！我们欢迎各种形式的贡献，包括但不限于：

- 报告Bug
- 提出新功能建议
- 改进文档
- 提交代码修复
- 添加新功能

## 如何贡献

### 报告Bug

如果您发现了Bug，请通过GitHub Issues报告。在创建Issue之前，请先检查是否已有类似的Issue存在。

报告Bug时，请包含以下信息：
- 问题的清晰描述
- 复现步骤
- 预期行为
- 实际行为
- 环境信息（操作系统、Python版本、PyTorch版本等）
- 任何相关的代码片段或错误信息

### 提出新功能

如果您有新功能的想法，请通过GitHub Issues提出。请描述：
- 功能的用途
- 预期的行为
- 可能的实现方式
- 任何相关的参考材料

### 提交代码

1. **Fork仓库**
   - 点击GitHub页面右上角的"Fork"按钮

2. **克隆您的Fork**
   ```bash
   git clone https://github.com/your-username/xinghe-ai.git
   cd xinghe-ai
   ```

3. **创建分支**
   ```bash
   git checkout -b feature/your-feature-name
   # 或
   git checkout -b bugfix/your-bug-fix
   ```

4. **进行更改**
   - 编写清晰的代码
   - 遵循项目的代码风格
   - 添加必要的测试
   - 更新相关文档

5. **提交更改**
   ```bash
   git add .
   git commit -m "描述您的更改"
   ```

6. **推送到您的Fork**
   ```bash
   git push origin feature/your-feature-name
   ```

7. **创建Pull Request**
   - 前往原仓库的GitHub页面
   - 点击"New Pull Request"
   - 选择您的分支
   - 填写PR模板中的信息

## 开发环境设置

1. **安装依赖**
   ```bash
   pip install -r requirements.txt
   pip install -r requirements-dev.txt
   ```

2. **运行测试**
   ```bash
   pytest
   ```

3. **代码格式化**
   ```bash
   black src
   isort src
   ```

4. **代码检查**
   ```bash
   flake8 src
   ```

## 代码风格

- 遵循PEP 8规范
- 使用有意义的变量名和函数名
- 添加适当的注释和文档字符串
- 保持代码简洁明了

## 测试

- 为新功能添加测试
- 确保所有测试通过
- 保持测试覆盖率

## 文档

- 更新README.md（如需要）
- 添加代码注释
- 更新API文档

## 提交信息规范

提交信息应该清晰描述更改内容：

- `feat:` 新功能
- `fix:` Bug修复
- `docs:` 文档更新
- `style:` 代码格式调整（不影响代码含义的更改）
- `refactor:` 代码重构
- `test:` 测试相关
- `chore:` 构建过程或辅助工具的变动

示例：
```
feat: 添加低秩注意力机制

实现了LowRankAttention类，通过降低注意力矩阵的秩来减少计算复杂度。
```

## 代码审查

所有提交都需要经过代码审查。审查者会检查：
- 代码质量
- 测试覆盖
- 文档完整性
- 是否符合项目规范

## 许可证

通过贡献代码，您同意您的贡献将在MIT许可证下发布。

## 问题和支持

如果您有任何问题，可以通过以下方式获得帮助：
- 创建GitHub Issue
- 发送邮件到项目维护者
- 加入项目的讨论群组

再次感谢您的贡献！