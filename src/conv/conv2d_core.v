// 2D Convolution Core
// 5×5 kernel convolution, 28×28 input -> 24×24×6 output
// Sliding window: for each (row,col) load 5×5 window from image, then MAC with weights
module conv2d_core(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [7:0]  pixel_in,     // Input pixel (Q1.7) - from image buffer at pixel_addr
    output reg  [9:0]  pixel_addr,   // Output: address to read from image (0-783)
    input  wire [7:0]  weight,       // Weight (Q1.7) from ROM
    output reg  [7:0]  weight_addr,  // Weight address (0-149): out_ch*25 + kr*5 + kc
    input  wire        weight_valid,
    output reg         done,
    output reg         out_valid,    // 1 when feature_out/feature_addr are valid (streaming)
    output reg  [31:0] feature_out, // Route B: raw summed int32 (before M,R requant)
    output reg  [12:0] feature_addr  // Output address (0-3455)
);

    // Output position: row,col in 0..23, out_channel in 0..5
    reg [4:0] row, col;
    reg [2:0] out_channel;
    // Kernel position in 0..4
    reg [4:0] kernel_row, kernel_col;
    // Window load index 0..24
    reg [4:0] window_idx;

    parameter IDLE     = 3'd0;
    parameter LOAD_WIN = 3'd1;
    parameter COMPUTE  = 3'd2;
    parameter STORE    = 3'd3;

    reg [2:0] state;

    // 5×5 window buffer (signed Q1.7)
    reg signed [7:0] window [0:24];
    // Wide accumulator: sum of 25x int8*int8 products (Route B)
    reg signed [31:0] acc;

    // Weight index: out_channel*25 + kernel_row*5 + kernel_col (0-149)
    wire [7:0] next_weight_addr;
    assign next_weight_addr = out_channel * 8'd25 + kernel_row * 5'd5 + kernel_col;

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= IDLE;
            done        <= 1'b0;
            out_valid   <= 1'b0;
            row         <= 5'd0;
            col         <= 5'd0;
            out_channel <= 3'd0;
            kernel_row  <= 5'd0;
            kernel_col  <= 5'd0;
            window_idx  <= 5'd0;
            pixel_addr  <= 10'd0;
            weight_addr <= 8'd0;
            feature_out <= 32'd0;
            feature_addr<= 13'd0;
            acc         <= 32'sd0;
            for (i = 0; i < 25; i = i + 1) window[i] <= 8'd0;
        end else begin
            out_valid <= 1'b0;
            case (state)
                IDLE: begin
                    done <= 1'b0;
                    if (start) begin
                        state      <= LOAD_WIN;
                        row        <= 5'd0;
                        col        <= 5'd0;
                        out_channel<= 3'd0;
                        window_idx <= 5'd0;
                        kernel_row <= 5'd0;
                        kernel_col <= 5'd0;
                        pixel_addr <= 10'd0;  // first addr (0,0)
                    end
                end

                LOAD_WIN: begin
                    // Latch pixel for current pixel_addr (set in previous cycle); then request next
                    window[window_idx] <= $signed(pixel_in);
                    pixel_addr <= (row + ((window_idx + 1'b1) / 5)) * 10'd28 + (col + ((window_idx + 1'b1) % 5));

                    if (window_idx == 5'd24) begin
                        state      <= COMPUTE;
                        kernel_row <= 5'd0;
                        kernel_col <= 5'd0;
                        acc        <= 32'sd0;
                        weight_addr<= out_channel * 8'd25;
                    end else begin
                        window_idx <= window_idx + 1'b1;
                    end
                end

                COMPUTE: begin
                    if (weight_valid) begin
                        // Per-product int16; accumulate in int32 (requant M,R in wrapper)
                        acc <= acc + ($signed(window[kernel_row * 5 + kernel_col]) * $signed(weight));

                        if (kernel_col == 5'd4) begin
                            kernel_col <= 5'd0;
                            if (kernel_row == 5'd4) begin
                                state <= STORE;
                            end else begin
                                kernel_row <= kernel_row + 1'b1;
                                weight_addr<= out_channel * 8'd25 + (kernel_row + 1'b1) * 5'd5;
                            end
                        end else begin
                            kernel_col <= kernel_col + 1'b1;
                            weight_addr<= next_weight_addr;
                        end
                    end
                end

                STORE: begin
                    feature_out  <= acc;
                    feature_addr <= (out_channel * 13'd576) + (row * 13'd24) + col;
                    out_valid    <= 1'b1;

                    if (col == 5'd23) begin
                        col <= 5'd0;
                        if (row == 5'd23) begin
                            row <= 5'd0;  // next row 0 for same channel or before next channel
                            if (out_channel == 3'd5) begin
                                state <= IDLE;
                                done  <= 1'b1;
                            end else begin
                                out_channel <= out_channel + 1'b1;
                                state       <= LOAD_WIN;
                                window_idx  <= 5'd0;
                                kernel_row  <= 5'd0;
                                kernel_col  <= 5'd0;
                                pixel_addr  <= 10'd0;  // next window is (0,0) for new channel
                            end
                        end else begin
                            row   <= row + 1'b1;
                            state <= LOAD_WIN;
                            window_idx <= 5'd0;
                            kernel_row  <= 5'd0;
                            kernel_col  <= 5'd0;
                            pixel_addr  <= ((row + 1'b1) * 10'd28);  // next window (row+1, 0), first pixel
                        end
                    end else begin
                        col   <= col + 1'b1;
                        state <= LOAD_WIN;
                        window_idx <= 5'd0;
                        kernel_row  <= 5'd0;
                        kernel_col  <= 5'd0;
                        pixel_addr  <= (row * 10'd28) + col + 1'b1;
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end

endmodule
