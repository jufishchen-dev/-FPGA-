// CNN Controller — UART: two bytes for 9-bit class (wait tx_busy per byte)
`timescale 1ns / 1ps

module cnn_controller(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        image_ready,
    input  wire        conv1_done,
    input  wire        pool_done,
    input  wire        fc1_done,
    input  wire        fc2_done,
    input  wire        argmax_done,
    input  wire        tx_busy,
    input  wire [8:0]  class_idx_in,
    output reg         normalize_start,
    output reg         conv1_start,
    output reg         pool_start,
    output reg         fc1_start,
    output reg         fc2_start,
    output reg         argmax_start,
    output reg         tx_send,
    output reg  [7:0]  tx_data,
    output reg  [3:0]  state
);

    localparam IDLE      = 4'd0;
    localparam NORMALIZE = 4'd1;
    localparam CONV1     = 4'd2;
    localparam POOL      = 4'd3;
    localparam FC1       = 4'd4;
    localparam FC2       = 4'd5;
    localparam ARGMAX    = 4'd6;
    localparam SEND      = 4'd7;

    reg normalize_done_reg;
    reg [8:0] latched_class;
    reg [2:0] uart_phase;
    reg       saw_busy;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state             <= IDLE;
            normalize_start   <= 1'b0;
            conv1_start       <= 1'b0;
            pool_start        <= 1'b0;
            fc1_start         <= 1'b0;
            fc2_start         <= 1'b0;
            argmax_start      <= 1'b0;
            tx_send           <= 1'b0;
            tx_data           <= 8'd0;
            normalize_done_reg <= 1'b0;
            latched_class     <= 9'd0;
            uart_phase        <= 3'd0;
            saw_busy          <= 1'b0;
        end else begin
            normalize_start  <= 1'b0;
            conv1_start      <= 1'b0;
            pool_start       <= 1'b0;
            fc1_start        <= 1'b0;
            fc2_start        <= 1'b0;
            argmax_start     <= 1'b0;
            tx_send          <= 1'b0;

            case (state)
                IDLE: begin
                    if (image_ready) begin
                        state           <= NORMALIZE;
                        normalize_start <= 1'b1;
                    end
                end

                NORMALIZE: begin
                    normalize_done_reg <= 1'b1;
                    if (normalize_done_reg) begin
                        state              <= CONV1;
                        conv1_start        <= 1'b1;
                        normalize_done_reg <= 1'b0;
                    end
                end

                CONV1: begin
                    if (conv1_done) begin
                        state      <= POOL;
                        pool_start <= 1'b1;
                    end
                end

                POOL: begin
                    if (pool_done) begin
                        state     <= FC1;
                        fc1_start <= 1'b1;
                    end
                end

                FC1: begin
                    if (fc1_done) begin
                        state        <= FC2;
                        fc2_start    <= 1'b1;
                        argmax_start <= 1'b1;
                    end
                end

                FC2: begin
                    if (fc2_done) begin
                        state <= ARGMAX;
                    end
                end

                ARGMAX: begin
                    if (argmax_done) begin
                        latched_class <= class_idx_in;
                        uart_phase    <= 3'd0;
                        saw_busy      <= 1'b0;
                        state         <= SEND;
                    end
                end

                SEND: begin
                    case (uart_phase)
                        3'd0: begin
                            if (!tx_busy) begin
                                tx_data   <= latched_class[7:0];
                                tx_send   <= 1'b1;
                                saw_busy  <= 1'b0;
                                uart_phase <= 3'd1;
                            end
                        end
                        3'd1: begin
                            if (tx_busy)
                                saw_busy <= 1'b1;
                            if (saw_busy && !tx_busy)
                                uart_phase <= 3'd2;
                        end
                        3'd2: begin
                            if (!tx_busy) begin
                                tx_data    <= {7'b0, latched_class[8]};
                                tx_send    <= 1'b1;
                                saw_busy   <= 1'b0;
                                uart_phase <= 3'd3;
                            end
                        end
                        3'd3: begin
                            if (tx_busy)
                                saw_busy <= 1'b1;
                            if (saw_busy && !tx_busy) begin
                                state      <= IDLE;
                                uart_phase <= 3'd0;
                            end
                        end
                        default: uart_phase <= 3'd0;
                    endcase
                end

                default: state <= IDLE;
            endcase
        end
    end

endmodule
