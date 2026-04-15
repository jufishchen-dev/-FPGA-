# 模块接口规范

本文档详细定义所有模块的接口规范、数据格式和时序要求。

## 通用信号定义

### 时钟和复位
- `clk`: 系统时钟 (100 MHz)
- `rst_n`: 异步复位，低电平有效
- `rst`: 同步复位，高电平有效 (模块内部生成)

### 控制信号
- `start`: 开始信号，高电平有效，至少保持1个时钟周期
- `done`: 完成信号，高电平有效，表示当前操作完成
- `valid`: 数据有效信号，与数据同步
- `ready`: 就绪信号，表示模块准备好接收数据

## 数据格式规范

### 像素数据格式

#### 输入像素 (原始)
- **位宽**: 8-bit
- **类型**: 无符号整数
- **范围**: 0-255
- **表示**: `[7:0] pixel_uint8`

#### 归一化后像素
- **位宽**: 8-bit
- **类型**: 有符号整数 (Q1.7格式)
- **范围**: -128 to +127
- **表示**: `signed [7:0] pixel_q17`

### 特征图数据格式

#### 卷积层输出
- **位宽**: 16-bit
- **类型**: 有符号整数 (Q5.11格式)
- **范围**: -32768 to +32767
- **表示**: `signed [15:0] feature_q511`

### 权重数据格式

#### 8-bit权重
- **位宽**: 8-bit
- **类型**: 有符号整数 (Q1.7格式)
- **范围**: -128 to +127
- **表示**: `signed [7:0] weight_q17`

#### 16-bit偏置
- **位宽**: 16-bit
- **类型**: 有符号整数 (Q5.11格式)
- **范围**: -32768 to +32767
- **表示**: `signed [15:0] bias_q511`

### 地址格式

#### 输入图像地址
- **位宽**: 10-bit
- **范围**: 0-783 (28×28 = 784)
- **计算**: `addr = row * 28 + col`

#### 卷积输出地址
- **位宽**: 13-bit
- **范围**: 0-3455 (24×24×6 = 3456)
- **计算**: `addr = (channel * 24 + row) * 24 + col`

#### 池化输出地址
- **位宽**: 10-bit
- **范围**: 0-863 (12×12×6 = 864)
- **计算**: `addr = (channel * 12 + row) * 12 + col`

#### FC1权重地址
- **位宽**: 16-bit
- **范围**: 0-72575 (864×84 = 72576)
- **分区地址**: 每个分区 0-24191

#### FC2权重地址（HASYv2 K=369）
- **位宽**: 15-bit
- **范围**: 0-30995 (84×369 = 30996)

## 模块接口详细规范

### 1. UART接收模块 (uart_rx)

#### 端口定义
```verilog
module uart_rx(
    input  wire        clk,          // 100MHz时钟
    input  wire        rst_n,        // 异步复位(低有效)
    input  wire        uart_rx,      // UART串行输入
    output reg  [7:0]  data_out,     // 接收到的字节数据
    output reg         data_valid,   // 数据有效信号(1周期高电平)
    output wire        frame_error   // 帧错误指示
);
```

#### 时序要求
- **波特率**: 115200 bps (可配置)
- **数据格式**: 8N1 (8数据位, 无校验, 1停止位)
- **data_valid**: 在数据接收完成后拉高1个时钟周期

#### 行为描述
- 检测起始位下降沿
- 采样中间点数据位
- 验证停止位
- 输出并行数据和有效信号

### 2. 输入缓冲模块 (input_buffer)

#### 端口定义
```verilog
module input_buffer(
    input  wire        clk,
    input  wire        rst_n,
    input  wire [7:0]  data_in,      // 写入数据
    input  wire        wr_en,        // 写使能
    input  wire [9:0]  wr_addr,      // 写地址
    input  wire [9:0]  rd_addr,      // 读地址
    output reg  [7:0]  data_out      // 读取数据
);
```

#### 时序要求
- **写操作**: wr_en为高时，在下一时钟上升沿写入
- **读操作**: 地址变化后，下一时钟周期输出数据(组合或寄存)

#### 实现建议
- 使用BRAM或分布式RAM
- 支持同时读写不同地址

### 3. 归一化模块 (normalize)

#### 端口定义
```verilog
module normalize(
    input  wire [7:0]  pixel_in,     // 输入像素 (0-255)
    output wire [7:0]  pixel_out     // 输出像素 (Q1.7)
);
```

#### 转换公式
```verilog
// 归一化: (pixel - 128) / 128 → Q1.7
// 简化为: pixel - 128
assign pixel_out = pixel_in - 8'd128;
```

#### 时序要求
- **延迟**: 1个时钟周期 (如果使用寄存器) 或组合逻辑 (0延迟)

### 4. 卷积层1核心 (conv2d_core)

#### 端口定义
```verilog
module conv2d_core(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,        // 开始计算
    input  wire [7:0]  pixel_in,     // 输入像素 (Q1.7)
    input  wire [9:0]  pixel_addr,   // 输入地址
    input  wire [7:0]  weight,       // 权重 (Q1.7)
    input  wire [6:0]  weight_addr,  // 权重地址 (0-149)
    input  wire        weight_valid, // 权重有效
    output reg         done,         // 计算完成
    output reg  [15:0] feature_out,  // 输出特征 (Q5.11)
    output reg  [12:0] feature_addr  // 输出地址
);
```

#### 时序要求
- **滑动窗口**: 每次计算一个输出像素
- **权重读取**: 25个权重 (5×5) 需要按顺序读取
- **完成信号**: 所有3456个输出计算完成后拉高

### 5. 最大池化模块 (maxpool2d)

#### 端口定义
```verilog
module maxpool2d(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [15:0] feature_in,   // 输入特征 (Q5.11)
    input  wire [12:0] addr_in,      // 输入地址 (0-3455)
    input  wire        data_valid,   // 数据有效
    output reg         done,
    output reg  [15:0] pooled_out,   // 池化输出 (Q5.11)
    output reg  [9:0]  addr_out,     // 输出地址 (0-863)
    output reg         out_valid     // 输出有效
);
```

#### 时序要求
- **窗口大小**: 2×2
- **步长**: 2
- **延迟**: 需要缓存4个值进行比较

### 6. 全连接层模块 (fc_layer)

#### 端口定义
```verilog
module fc_layer(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [15:0] feature_in,   // 输入特征 (Q5.11)
    input  wire [DWIDTH-1:0] addr_in,// 输入地址
    input  wire [7:0]  weight,       // 权重 (Q1.7)
    input  wire        weight_valid,
    input  wire [15:0] bias,         // 偏置 (Q5.11)
    output reg         done,
    output reg  [15:0] result_out,   // 输出结果 (Q5.11)
    output reg  [OWIDTH-1:0] neuron_idx // 神经元索引
);
```

#### 参数
- `DWIDTH`: 输入数据地址位宽
- `OWIDTH`: 输出神经元索引位宽

### 7. ReLU激活模块 (relu)

#### 端口定义
```verilog
module relu(
    input  wire [15:0] data_in,      // 输入 (Q5.11)
    output wire [15:0] data_out      // 输出 (Q5.11)
);
```

#### 行为
```verilog
assign data_out = (data_in[15]) ? 16'd0 : data_in;
// 如果是负数(符号位为1)，输出0，否则输出原值
```

### 8. Argmax模块 (argmax)

#### 端口定义
```verilog
module argmax(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [15:0] value_in,     // 输入值 (Q5.11)
    input  wire [5:0]  index_in,     // 输入索引 (0-46)
    input  wire        data_valid,   // 数据有效
    output reg         done,
    output reg  [5:0]  max_index,    // 最大值的索引
    output reg  [15:0] max_value     // 最大值
);
```

#### 时序要求
- **比较方式**: 逐个比较 K 个值（默认 K=369，索引 0..368）

#### Route B 重标定参数

- **文件**: `verilog_weights/requant_params.txt`（由 `quant_export_route_b.py` 生成）
- **模块**: `requant_params` 提供 `m_conv/r_conv、m_fc1/r_fc1、m_fc2/r_fc2`，供 `conv1_wrapper` 与两层 `fc_layer` 使用
- **完成条件**: 所有值比较完成

### 9. UART发送模块 (uart_tx)

#### 端口定义
```verilog
module uart_tx(
    input  wire        clk,
    input  wire        rst_n,
    input  wire [7:0]  data_in,      // 待发送数据
    input  wire        send_en,      // 发送使能
    output reg         uart_tx,      // UART串行输出
    output wire        tx_busy       // 发送忙标志
);
```

#### 时序要求
- **波特率**: 115200 bps
- **数据格式**: 8N1
- **send_en**: 高电平触发发送，在tx_busy为低时有效

## 握手协议

### 请求-应答协议
1. 上游模块拉高`valid`信号
2. 下游模块在准备好时拉高`ready`信号
3. 当`valid && ready`时，数据传输发生
4. 上游模块可以拉低`valid`

### Start-Done协议
1. 控制模块拉高`start`信号至少1个时钟周期
2. 处理模块开始工作
3. 处理完成后拉高`done`信号
4. 控制模块检测到`done`后拉低`start`

## 时序约束示例

```tcl
# 输入延迟约束
set_input_delay -clock clk 2.0 [get_ports uart_rx]

# 输出延迟约束
set_output_delay -clock clk 2.0 [get_ports uart_tx]

# 时钟约束
create_clock -period 10.000 -name clk [get_ports clk]

# 异步复位约束
set_false_path -from [get_ports rst_n]
```

