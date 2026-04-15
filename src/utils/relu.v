// ReLU Activation Function
// Input: 16-bit signed Q5.11
// Output: 16-bit signed Q5.11 (negative values become 0)
module relu(
    input  wire [15:0] data_in,
    output wire [15:0] data_out
);

    // ReLU: max(0, x)
    // If MSB is 1 (negative), output 0, else output input
    assign data_out = (data_in[15]) ? 16'd0 : data_in;

endmodule

