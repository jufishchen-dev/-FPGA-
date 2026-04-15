`timescale 1ns / 1ps
// CNN Top Module
// Top-level module connecting all components
module cnn_top(
    input  wire        clk,          // 100MHz clock
    input  wire        rst_n,        // Reset (active low)
    input  wire        uart_rx,      // UART receive
    output wire        uart_tx,      // UART transmit
    output wire [7:0]  led           // LED outputs (debug)
);

    // Internal signals
    wire [7:0] uart_data;
    wire uart_valid;
    wire [9:0] image_addr;
    wire [7:0] pixel_in, pixel_norm;
    wire image_ready;
    
    // CNN pipeline signals
    wire conv1_done, pool_done, fc1_done, fc2_done, argmax_done;
    wire conv1_start, pool_start, fc1_start, fc2_start, argmax_start;
    wire normalize_start, tx_send;
    wire [7:0] tx_byte;
    wire tx_busy;
    wire conv1_out_valid;
    wire [15:0] conv1_out, pool_out, fc1_out, fc2_out;
    wire [12:0] conv1_addr;
    wire [9:0] pool_addr, conv1_pixel_addr;
    wire [6:0] fc1_neuron_idx;

    wire [31:0] rq_m_conv, rq_m_fc1, rq_m_fc2;
    wire [7:0]  rq_r_conv, rq_r_fc1, rq_r_fc2;

    requant_params requant_rom (
        .m_conv(rq_m_conv),
        .r_conv(rq_r_conv),
        .m_fc1 (rq_m_fc1),
        .r_fc1 (rq_r_fc1),
        .m_fc2 (rq_m_fc2),
        .r_fc2 (rq_r_fc2)
    );
    wire pool_out_valid;
    wire [9:0] fc1_mac_idx;
    wire [15:0] fc1_feat;
    reg [15:0] pool_feat_ram [0:863];
    wire fc1_result_valid, fc2_result_valid;
    
    wire [8:0] fc2_class_idx;
    wire [8:0] final_class_idx;
    wire [15:0] class_value;
    
    // UART Receiver
    uart_rx rx_inst (
        .clk(clk),
        .rst_n(rst_n),
        .uart_rx(uart_rx),
        .data_out(uart_data),
        .data_valid(uart_valid),
        .frame_error()
    );
    
    // Image Buffer
    reg [9:0] image_counter;
    reg image_full;
    
    input_buffer image_buf (
        .clk(clk),
        .rst_n(rst_n),
        .data_in(uart_data),
        .wr_en(uart_valid && (image_counter < 10'd784)),
        .wr_addr(image_counter),
        .rd_addr(image_addr),
        .data_out(pixel_in)
    );
    
    // Image counter
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            image_counter <= 10'd0;
            image_full <= 1'b0;
        end else begin
            if (uart_valid && (image_counter < 10'd784)) begin
                image_counter <= image_counter + 1'b1;
            end
            if (image_counter == 10'd783 && uart_valid) begin
                image_full <= 1'b1;
            end
            if (image_full && normalize_start) begin
                image_counter <= 10'd0;
                image_full <= 1'b0;
            end
        end
    end
    
    assign image_ready = image_full;
    
    // Normalization
    normalize norm_inst (
        .pixel_in(pixel_in),
        .pixel_out(pixel_norm)
    );
    
    // Image read address: conv1 drives when running
    assign image_addr = conv1_pixel_addr;

    always @(posedge clk) begin
        if (pool_out_valid)
            pool_feat_ram[pool_addr] <= pool_out;
    end

    assign fc1_feat = pool_feat_ram[fc1_mac_idx];

    // Conv1 Layer
    conv1_wrapper conv1_inst (
        .clk(clk),
        .rst_n(rst_n),
        .start(conv1_start),
        .pixel_in(pixel_norm),
        .m_conv(rq_m_conv),
        .r_conv(rq_r_conv),
        .pixel_addr(conv1_pixel_addr),
        .done(conv1_done),
        .out_valid(conv1_out_valid),
        .feature_out(conv1_out),
        .feature_addr(conv1_addr)
    );

    // MaxPool Layer
    maxpool2d pool_inst (
        .clk(clk),
        .rst_n(rst_n),
        // 【核心修复】：与卷积层同步启动，解决流水线数据丢失问题
        .start(conv1_start), 
        .feature_in(conv1_out),
        .addr_in(conv1_addr),
        .data_valid(conv1_out_valid),
        .done(pool_done),
        .pooled_out(pool_out),
        .addr_out(pool_addr),
        .out_valid(pool_out_valid)
    );
    
    // FC1 Layer
    fc1_module fc1_inst (
        .clk(clk),
        .rst_n(rst_n),
        .start(fc1_start),
        .m_fc1(rq_m_fc1),
        .r_fc1(rq_r_fc1),
        .feature_in(fc1_feat),
        .mac_input_idx(fc1_mac_idx),
        .done(fc1_done),
        .result_valid(fc1_result_valid),
        .result_out(fc1_out),
        .neuron_idx(fc1_neuron_idx)
    );

    // FC2 Layer
    fc2_module fc2_inst (
        .clk(clk),
        .rst_n(rst_n),
        .start(fc2_start),
        .m_fc2(rq_m_fc2),
        .r_fc2(rq_r_fc2),
        .load_data(fc1_out),
        .load_addr(fc1_neuron_idx),
        .load_valid(fc1_result_valid),
        .done(fc2_done),
        .result_valid(fc2_result_valid),
        .result_out(fc2_out),
        .class_idx(fc2_class_idx)
    );

    argmax #(
        .NUM_CLASSES(369),
        .INDEX_BITS(9)
    ) argmax_inst (
        .clk(clk),
        .rst_n(rst_n),
        .start(argmax_start),
        .value_in(fc2_out),
        .index_in(fc2_class_idx),    // 【修复】：接收 FC2 索引
        .data_valid(fc2_result_valid),
        .done(argmax_done),
        .max_index(final_class_idx), // 【修复】：输出最终判定索引
        .max_value(class_value)
    );
    
    // UART Transmitter
    uart_tx tx_inst (
        .clk(clk),
        .rst_n(rst_n),
        .data_in(tx_byte),
        .send_en(tx_send),
        .uart_tx(uart_tx),
        .tx_busy(tx_busy)
    );
    
    // Controller
    cnn_controller ctrl_inst (
        .clk(clk),
        .rst_n(rst_n),
        .image_ready(image_ready),
        .conv1_done(conv1_done),
        .pool_done(pool_done),
        .fc1_done(fc1_done),
        .fc2_done(fc2_done),
        .argmax_done(argmax_done),
        .tx_busy(tx_busy),
        .class_idx_in(final_class_idx),
        .normalize_start(normalize_start),
        .conv1_start(conv1_start),
        .pool_start(pool_start),
        .fc1_start(fc1_start),
        .fc2_start(fc2_start),
        .argmax_start(argmax_start),
        .tx_send(tx_send),
        .tx_data(tx_byte),
        .state()
    );
    
    // Debug outputs
    assign led[0] = image_ready;
    assign led[1] = conv1_done;
    assign led[2] = fc2_done;
    assign led[3] = argmax_done;
    assign led[7:4] = final_class_idx[3:0]; 

`ifdef SIM_FC1
    // Simulation-only: dump FC1 outputs (84 neurons) for comparison with PyTorch
    integer i_fc1;
    initial i_fc1 = 0;

    always @(posedge clk) begin
        if (fc1_result_valid) begin
            $display("FC1_OUT idx=%0d value=%0d time=%0t", fc1_neuron_idx, fc1_out, $time);
            i_fc1 = i_fc1 + 1;
        end
    end
`endif

`ifdef SIM_LOGITS
    // Simulation-only: dump FC2 logits for comparison with PyTorch
    integer i_fc2;
    initial i_fc2 = 0;

    always @(posedge clk) begin
        if (fc2_result_valid) begin
            $display("FC2_LOGIT idx=%0d value=%0d time=%0t", fc2_class_idx, fc2_out, $time);
            i_fc2 = i_fc2 + 1;
        end
    end
`endif

endmodule