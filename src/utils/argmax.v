// Argmax over NUM_CLASSES logits (default 369, K=369 HASYv2)
`timescale 1ns / 1ps

module argmax #(
    parameter NUM_CLASSES = 369,
    parameter INDEX_BITS  = 9
)(
    input  wire                      clk,
    input  wire                      rst_n,
    input  wire                      start,
    input  wire [15:0]               value_in,
    input  wire [INDEX_BITS-1:0]     index_in,
    input  wire                      data_valid,
    output reg                       done,
    output reg  [INDEX_BITS-1:0]     max_index,
    output reg  [15:0]               max_value
);

    localparam [INDEX_BITS-1:0] LAST_IDX = NUM_CLASSES - 1;

    reg [INDEX_BITS-1:0] counter;
    reg [1:0] state;

    localparam IDLE       = 2'b00;
    localparam COMPARE    = 2'b01;
    localparam DONE_STATE = 2'b10;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= IDLE;
            max_index <= {INDEX_BITS{1'b0}};
            max_value <= 16'h8000;
            counter   <= {INDEX_BITS{1'b0}};
            done      <= 1'b0;
        end else begin
            case (state)
                IDLE: begin
                    done <= 1'b0;
                    if (start) begin
                        state     <= COMPARE;
                        max_index <= {INDEX_BITS{1'b0}};
                        max_value <= 16'h8000;
                        counter   <= {INDEX_BITS{1'b0}};
                    end
                end

                COMPARE: begin
                    if (data_valid) begin
                        if ($signed(value_in) > $signed(max_value)) begin
                            max_value <= value_in;
                            max_index <= index_in;
                        end
                        if (counter == LAST_IDX) begin
                            state <= DONE_STATE;
                            done  <= 1'b1;
                        end else begin
                            counter <= counter + 1'b1;
                        end
                    end
                end

                DONE_STATE: begin
                    done <= 1'b1;
                    if (!start) begin
                        state <= IDLE;
                        done  <= 1'b0;
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end

endmodule
