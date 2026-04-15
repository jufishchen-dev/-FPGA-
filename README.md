# FPGA CNN Character Recognizer - Phase 2

## Overview
This directory contains the FPGA implementation of the CNN character recognition system for Basys3 development board.

## Project Structure

```
phase2_fpga/
├── src/              # Verilog source files
│   ├── top/         # Top-level modules
│   ├── input/       # Input interface modules
│   ├── preprocess/  # Preprocessing modules
│   ├── conv/        # Convolution layers
│   ├── pool/        # Pooling layers
│   ├── fc/          # Fully connected layers
│   ├── utils/       # Utility modules
│   └── memory/      # Weight ROM modules
├── constraints/      # FPGA pin constraints
├── sim/             # Simulation testbenches
├── scripts/         # Helper scripts
└── docs/            # Documentation
```

## Setup

### Prerequisites
- Xilinx Vivado (tested with 2019.2+)
- Basys3 FPGA development board
- Python 3 (for scripts)

### Preparing Weight Files

**Route B（对称量化 + `requant_params.txt`）**

从仓库根目录运行（需 PyTorch）：
```bash
python quant_export_route_b.py --model your_model.pth --calib-samples 32
cd phase2_fpga/scripts
python split_fc1_weights.py
python verify_weights.py
```

**Legacy（固定 FRAC，`quantize_and_export.py`）** 仍可用；与 Route B RTL 不混用。

1. Run the FC1 weight splitting script:
```bash
cd scripts
python split_fc1_weights.py
```

2. Verify all weight files:
```bash
python verify_weights.py
```

### Creating Vivado Project

1. Open Vivado TCL console
2. Navigate to scripts directory:
```tcl
cd scripts
```

3. Run project creation script:
```tcl
source create_project.tcl
```

Or use command line:
```bash
vivado -mode batch -source scripts/create_project.tcl
```

## Build and Implementation

1. Open the project in Vivado
2. Run Synthesis
3. Run Implementation
4. Generate Bitstream
5. Program FPGA

## Module Status

- [x] Weight ROM modules
- [x] UART receiver/transmitter
- [x] Input buffer
- [x] Normalization module
- [x] CNN layer frameworks
- [x] Top-level integration
- [x] Pin constraints

## Testing

See individual testbench files in `sim/` directory for module-level testing.

## Notes

- This is a framework implementation. Some modules (especially convolution and fully connected layers) need optimization and detailed implementation.
- The current implementation uses simplified state machines that may need refinement.
- FC1 weight partitioning requires proper addressing logic in the actual computation modules.

## Resources

See `docs/` directory for:
- Resource analysis
- Architecture design
- Module interfaces
- Quantization format

