# FPGA架构设计文档

## 系统架构概述

CNN字符识别系统采用模块化设计，主要包括数据输入、预处理、CNN计算引擎和结果输出等模块。

## 系统级模块划分

```
                    ┌─────────────┐
                    │   cnn_top   │  (顶层模块)
                    └──────┬──────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
   ┌────▼────┐       ┌─────▼─────┐      ┌────▼────┐
   │  Input  │       │   CNN     │      │ Output  │
   │Interface│       │  Engine   │      │Interface│
   └────┬────┘       └─────┬─────┘      └────┬────┘
        │                  │                  │
   ┌────▼────┐       ┌─────▼─────┐      ┌────▼────┐
   │  UART   │       │ Controller│      │  UART   │
   │   RX    │       │           │      │   TX    │
   └─────────┘       └───────────┘      └─────────┘
```

## 数据流图

```
[PC] → UART → Input Buffer → Normalize → Conv1 → ReLU → MaxPool
                                                        ↓
[PC] ← UART ← Argmax ← FC2 ← ReLU ← FC1 ← Flatten
```

### 详细数据流

1. **图像接收** (784 bytes)
   - UART接收 → Input Buffer (28×28)

2. **预处理**
   - 归一化: (pixel - 128) → Q1.7格式

3. **卷积层1**
   - 输入: 28×28×1 (Q1.7)
   - 输出: 24×24×6 (Q5.11)

4. **激活和池化**
   - ReLU → MaxPool(2×2)
   - 输出: 12×12×6 (Q5.11)

5. **展平**
   - 12×12×6 → 864 (Q5.11)

6. **全连接层1**
   - 输入: 864 (Q5.11)
   - 输出: 84 (Q5.11)

7. **激活**
   - ReLU
   - 输出: 84 (Q5.11)

8. **全连接层2**
   - 输入: 84 (Q5.11)
   - 输出: K=369 (Q5.11)，Route B：int32 MAC + (M_fc2,R_fc2)

9. **结果提取**
   - Argmax → 类别索引 (0-368)

10. **发送结果**
    - UART 两字节：`class[7:0]`，然后 `{7'b0, class[8]}`

## 模块接口定义

### 顶层模块 (cnn_top)

```verilog
module cnn_top(
    input  wire        clk,          // 100MHz时钟
    input  wire        rst_n,        // 复位(低电平有效)
    input  wire        uart_rx,      // UART接收
    output wire        uart_tx,      // UART发送
    output wire [7:0]  led,          // LED显示(调试用)
    output wire [6:0]  seg,          // 7段数码管
    output wire [3:0]  an            // 数码管选择
);
```

### UART接收模块 (uart_rx)

```verilog
module uart_rx(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        uart_rx,
    output reg  [7:0]  data_out,
    output reg         data_valid,
    output wire        frame_error
);
```

### 输入缓冲模块 (input_buffer)

```verilog
module input_buffer(
    input  wire        clk,
    input  wire        rst_n,
    input  wire [7:0]  data_in,
    input  wire        wr_en,
    input  wire [9:0]  addr,         // 0-783
    output reg  [7:0]  data_out
);
```

### 归一化模块 (normalize)

```verilog
module normalize(
    input  wire [7:0]  pixel_in,     // 0-255
    output wire [7:0]  pixel_out     // Q1.7格式
);
```

### 卷积层1封装 (conv1_wrapper)

```verilog
module conv1_wrapper(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [7:0]  pixel_in,     // Q1.7
    input  wire [9:0]  addr_in,      // 输入地址
    output reg         done,
    output reg  [15:0] feature_out,  // Q5.11
    output reg  [12:0] addr_out      // 输出地址 (24×24×6)
);
```

### 池化模块 (maxpool2d)

```verilog
module maxpool2d(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [15:0] feature_in,   // Q5.11
    input  wire [12:0] addr_in,      // 24×24×6地址
    output reg         done,
    output reg  [15:0] pooled_out,   // Q5.11
    output reg  [9:0]  addr_out      // 12×12×6地址
);
```

### 全连接层1模块 (fc1_module)

```verilog
module fc1_module(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [15:0] feature_in,   // Q5.11
    input  wire [9:0]  addr_in,      // 864地址
    output reg         done,
    output reg  [15:0] result_out,   // Q5.11
    output reg  [6:0]  neuron_idx    // 0-83
);
```

### 全连接层2模块 (fc2_module)

```verilog
module fc2_module(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [15:0] feature_in,   // Q5.11
    input  wire [6:0]  addr_in,      // 84地址
    output reg         done,
    output reg  [15:0] result_out,   // Q5.11
    output reg  [8:0]  class_idx     // 0-368
);
```

### Argmax模块 (argmax)

```verilog
module argmax(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [15:0] value_in,     // Q5.11
    input  wire [8:0]  index_in,     // 0-368
    output reg         done,
    output reg  [8:0]  max_index     // 最大值索引 (K=369)
);
```

### UART发送模块 (uart_tx)

```verilog
module uart_tx(
    input  wire        clk,
    input  wire        rst_n,
    input  wire [7:0]  data_in,
    input  wire        send_en,
    output reg         uart_tx,
    output wire        tx_busy
);
```

## 状态机设计

### 主控制器状态机 (cnn_controller)

```
IDLE → RECV_IMAGE → NORMALIZE → CONV1 → POOL → FC1 → FC2 → ARGMAX → SEND_RESULT → IDLE
  ↑                                                                                    │
  └────────────────────────────────────────────────────────────────────────────────────┘
```

**状态定义**:
- `IDLE`: 空闲状态
- `RECV_IMAGE`: 接收图像数据 (784字节)
- `NORMALIZE`: 归一化处理
- `CONV1`: 卷积层1计算
- `POOL`: 最大池化
- `FC1`: 全连接层1
- `FC2`: 全连接层2
- `ARGMAX`: 查找最大值索引
- `SEND_RESULT`: 发送结果

### 卷积层状态机

```
IDLE → LOAD_WINDOW → COMPUTE → ACCUMULATE → STORE → CHECK_DONE → IDLE
```

### 全连接层状态机

```
IDLE → INIT_ACC → LOAD_WEIGHT → MULT_ACC → CHECK_DONE → ADD_BIAS → RELU → IDLE
```

## 时钟域规划

### 主时钟域
- **时钟频率**: 100 MHz
- **来源**: Basys3板载时钟
- **用途**: 所有逻辑模块

### UART时钟域
- **时钟频率**: 100 MHz (与主时钟同步)
- **波特率时钟**: 从主时钟分频得到
- **分频比**: 115200 bps → 分频系数 = 100,000,000 / (115200 × 16) ≈ 54

### 时钟约束
```tcl
create_clock -period 10.000 -name clk [get_ports clk]
```

## 复位策略

### 复位类型
- **全局复位**: 异步复位，同步释放
- **模块复位**: 从全局复位派生

### 复位实现
```verilog
reg rst_sync1, rst_sync2;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        rst_sync1 <= 1'b0;
        rst_sync2 <= 1'b0;
    end else begin
        rst_sync1 <= 1'b1;
        rst_sync2 <= rst_sync1;
    end
end
wire rst = ~rst_sync2;  // 同步复位信号
```

## 性能估算

### 处理延迟

| 阶段 | 周期数估算 | 时间 (100MHz) |
|------|-----------|--------------|
| UART接收 (784字节) | ~678,400 | ~6.78 ms |
| 归一化 | ~784 | ~7.84 μs |
| 卷积层1 | ~20,736 | ~207 μs |
| 池化 | ~5,184 | ~52 μs |
| FC1 | ~72,660 | ~727 μs |
| FC2 | ~3,948 | ~39 μs |
| Argmax | ~369 | ~3.7 μs |
| UART发送 (1字节) | ~870 | ~8.7 μs |
| **总计** | **~782,000** | **~7.82 ms** |

**注意**: 以上为理论估算，实际延迟取决于具体实现和流水线设计。

## 优化策略

1. **流水线设计**: 卷积和全连接层采用流水线处理
2. **并行处理**: 卷积层6个通道可部分并行
3. **权重预加载**: 计算前预加载权重到寄存器
4. **数据复用**: 避免重复读取相同数据

## 调试接口

### LED显示
- LED[0]: 系统运行指示
- LED[1]: UART接收指示
- LED[2]: 计算进行中
- LED[3]: 结果就绪
- LED[4-7]: 类别索引低4位

### 7段数码管
- 显示当前识别的类别索引低 4 位 (完整 9 位经 UART 输出)

