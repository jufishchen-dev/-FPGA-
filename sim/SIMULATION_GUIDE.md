# FPGA仿真测试指南

本指南说明如何在Vivado中运行RTL仿真测试。

## 仿真测试台列表

1. **tb_uart_rx.v** - UART接收模块测试
2. **tb_normalize.v** - 归一化模块测试
3. **tb_relu.v** - ReLU激活函数测试
4. **tb_conv1.v** - 卷积层1测试
5. **tb_cnn_top.v** - 顶层模块完整系统测试

## 在Vivado中运行仿真

### 方法1：使用Vivado GUI

1. **打开项目**
   - 启动Vivado
   - 打开项目：`File → Open Project → 选择 phase2_fpga/scripts/vivado_project/cnn_recognizer.xpr`

2. **设置仿真源文件**
   - 在 `Sources` 窗口中，展开 `Simulation Sources`
   - 确认所有测试台文件都在 `sim_1` 文件集中

3. **选择测试台**
   - 在 `Sources` 窗口中，右键点击要运行的测试台（如 `tb_uart_rx`）
   - 选择 `Set as Top`

4. **运行仿真**
   - 在 `Flow Navigator` 中，展开 `SIMULATION`
   - 点击 `Run Simulation → Run Behavioral Simulation`
   - 或者使用工具栏的仿真按钮

5. **查看波形**
   - 仿真运行后，会自动打开波形窗口
   - 可以添加信号到波形窗口进行观察
   - 使用工具栏控制仿真（运行、暂停、步进等）

### 方法2：使用TCL命令

在Vivado TCL Console中执行：

```tcl
# 设置测试台为顶层
set_property top tb_uart_rx [get_filesets sim_1]

# 运行行为仿真
launch_simulation

# 或者运行仿真并自动打开波形
launch_simulation -mode behavioral
```

## 推荐的仿真顺序

### 1. 首先测试基础模块（单元测试）

按以下顺序运行：

1. **tb_normalize.v** - 验证归一化功能
   ```tcl
   set_property top tb_normalize [get_filesets sim_1]
   launch_simulation
   ```
   - 预期：输入0-255，输出-128到+127

2. **tb_relu.v** - 验证ReLU激活函数
   ```tcl
   set_property top tb_relu [get_filesets sim_1]
   launch_simulation
   ```
   - 预期：正数保持不变，负数变为0；分三组用例（正数 / 零 / 负数），Tcl 控制台会打印 `PASS`/`FAIL`，最后汇总 `All 14 tests PASSED`
   - **重要**：Vivado 默认以十六进制显示，`8001`、`7FFF` 等无法直观看出正负。要看到正数、负数，请：
     - **Objects 窗口**：右键 `data_in`、`data_out` → **Radix** → **Signed Decimal**
     - **波形窗口**：右键对应信号 → **Radix** → **Signed Decimal**
     - 设置后即可看到如 `-32767`、`+100`、`0` 等有符号十进制值

3. **tb_uart_rx.v** - 验证UART接收
   ```tcl
   set_property top tb_uart_rx [get_filesets sim_1]
   launch_simulation
   ```
   - 预期：能正确接收UART字节

### 2. 然后测试复杂模块（集成测试）

4. **tb_conv1.v** - 验证卷积层
   ```tcl
   set_property top tb_conv1 [get_filesets sim_1]
   launch_simulation
   ```
   - 注意：需要权重文件正确加载
   - 预期：能完成卷积计算

5. **tb_cnn_top.v** - 完整系统测试
   ```tcl
   set_property top tb_cnn_top [get_filesets sim_1]
   launch_simulation
   ```
   - 注意：这是一个长时间运行的测试（发送784字节图像数据）
   - 预期：整个CNN流水线能正常工作

## 仿真时间设置

- **基础模块测试**：通常几微秒到几毫秒
- **UART测试**：每个字节约8.68微秒，测试几个字节约100微秒
- **CNN顶层测试**：需要较长时间（几十毫秒到几秒），因为：
  - 发送784字节图像数据（约6.8毫秒）
  - CNN处理时间（取决于实现）

## 常见问题

### 问题1：权重文件未找到

**错误信息**：
```
could not open $readmem data file '../../../verilog_weights/conv1_weights.txt'
```

**解决方法**：
- 确认权重文件存在于 `verilog_weights/` 目录
- 确认路径相对于Vivado运行目录正确
- 可以在TCL中设置工作目录：
  ```tcl
  cd [get_property DIRECTORY [current_run]]
  ```

### 问题2：仿真时间过长

**解决方法**：
- 对于顶层测试，可以：
  - 减少发送的图像数据量（修改测试台）
  - 增加 `$finish` 的时间点
  - 使用 `$stop` 暂停仿真进行调试

### 问题3：波形窗口没有信号

**解决方法**：
- 在 `Scope` 窗口中选择模块
- 在 `Objects` 窗口中选择信号
- 右键点击信号，选择 `Add to Wave Window`

## 调试技巧

1. **使用 `$display` 语句**
   - 测试台中已包含 `$display` 用于打印调试信息
   - 查看TCL Console或仿真日志

2. **设置断点**
   - 在波形窗口中右键点击信号
   - 选择 `Go to Source` 查看源代码
   - 在源代码中设置断点

3. **观察关键信号**
   - `rst_n` - 复位信号
   - `clk` - 时钟信号
   - `done` - 完成信号
   - `data_valid` - 数据有效信号
   - `led` - LED输出（顶层测试）

## 验证检查清单

- [ ] 归一化模块输出正确（-128到+127范围）
- [ ] ReLU模块正确将负数变为0
- [ ] UART接收能正确解析字节
- [ ] 卷积层能完成计算（如果权重文件正确）
- [ ] 顶层模块能接收图像数据
- [ ] LED输出反映系统状态
- [ ] UART发送能输出结果

## Route B / HASYv2 K=369

- 权重行数：`fc2_weights.txt` 须为 `84 * 369 = 30996` 行，`fc2_bias.txt` 为 369 行；`requant_params.txt` 为 6 行十六进制。
- `conv1_wrapper`、`fc_layer` 使用 `requant_params` 的 `(M,R)`；若仿真数值漂移，重新运行 `quant_export_route_b.py` 生成参数与权重。
- **UART 输出**：推断结束后控制器发送 **两个字节**（类索引 9 位），仿真时需按序接收。
- 软件对照：仓库根目录 `route_b_hw_forward.py`（golden 与 RTL 整型链一致，需加载 hex 权重时可自行扩展）。

## 下一步

完成仿真测试后：
1. 修复发现的问题
2. 重新运行综合和实现
3. 生成比特流
4. 在硬件上测试

