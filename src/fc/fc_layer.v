`timescale 1ns / 1ps
// Fully Connected: wide int32 MAC, then (M,R) requant, +bias, ReLU
module fc_layer #(
    parameter IN_COUNT  = 1024,
    parameter OUT_COUNT = 128,
    parameter DWIDTH    = 10,
    parameter OWIDTH    = 7
)(
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 start,
    input  wire [15:0]          feature_in,
    input  wire [7:0]           weight,
    input  wire                 weight_valid,
    input  wire [15:0]          bias,
    input  wire [31:0]          requant_m,
    input  wire [7:0]           requant_r,
    output reg                  done,
    output wire                 result_valid,
    output wire [15:0]          result_out,
    output wire [OWIDTH-1:0]    neuron_idx,
    output wire [DWIDTH-1:0]    input_idx_out,
    output wire [OWIDTH-1:0]    output_idx_out
);

    reg [2:0] state;
    reg [DWIDTH-1:0] input_idx;
    reg [OWIDTH-1:0] output_idx;
    reg signed [31:0] acc_mac;

    reg signed [15:0] acc;
    reg [15:0] result_hold;
    reg [OWIDTH-1:0] neuron_hold;

    localparam IDLE     = 3'd0;
    localparam INIT_ACC = 3'd1;
    localparam MAC      = 3'd2;
    localparam ADD_BIAS = 3'd3;
    localparam RELU     = 3'd4;
    localparam STORE    = 3'd5;

    wire [15:0] relu_out;
    assign relu_out = (acc[15]) ? 16'd0 : acc;

    assign input_idx_out  = input_idx;
    assign output_idx_out = output_idx;
    assign result_valid   = (state == STORE);
    assign result_out     = (state == STORE) ? acc : result_hold;
    assign neuron_idx     = (state == STORE) ? output_idx : neuron_hold;

    function automatic [15:0] sat16_32;
        input signed [31:0] x;
        begin
            if (x > 32'sd32767)
                sat16_32 = 16'sd32767;
            else if (x < -32'sd32768)
                sat16_32 = -16'sd32768;
            else
                sat16_32 = x[15:0];
        end
    endfunction

    wire signed [63:0] rq_mult = acc_mac * $signed(requant_m);
    wire signed [31:0] rq_scaled = rq_mult >>> requant_r;
    wire signed [31:0] biased32 = $signed(sat16_32(rq_scaled)) + $signed(bias);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= IDLE;
            done        <= 1'b0;
            input_idx   <= {DWIDTH{1'b0}};
            output_idx  <= {OWIDTH{1'b0}};
            acc_mac     <= 32'sd0;
            acc         <= 16'sd0;
            result_hold <= 16'd0;
            neuron_hold <= {OWIDTH{1'b0}};
        end else begin
            if (state == STORE) begin
                result_hold <= acc;
                neuron_hold <= output_idx;
            end
            case (state)
                IDLE: begin
                    done <= 1'b0;
                    if (start) begin
                        state      <= INIT_ACC;
                        output_idx <= {OWIDTH{1'b0}};
                    end
                end

                INIT_ACC: begin
                    acc_mac   <= 32'sd0;
                    input_idx <= {DWIDTH{1'b0}};
                    state     <= MAC;
                end

                MAC: begin
                    if (weight_valid) begin
                        acc_mac <= acc_mac + ($signed(feature_in) * $signed(weight));
                        if (input_idx == (IN_COUNT - 1)) begin
                            state <= ADD_BIAS;
                        end else begin
                            input_idx <= input_idx + 1'b1;
                        end
                    end
                end

                ADD_BIAS: begin
                    acc <= sat16_32(biased32);
                    state <= RELU;
                end

                RELU: begin
                    acc   <= relu_out;
                    state <= STORE;
                end

                STORE: begin
                    if (output_idx == (OUT_COUNT - 1)) begin
                        state <= IDLE;
                        done  <= 1'b1;
                    end else begin
                        output_idx <= output_idx + 1'b1;
                        state      <= INIT_ACC;
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end

endmodule
