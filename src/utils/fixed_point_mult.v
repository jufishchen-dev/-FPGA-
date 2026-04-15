// Fixed Point Multiplier
// Multiplies two Q1.7 numbers, outputs Q2.14 format
// Then can be shifted to get Q1.7 or Q5.11
module fixed_point_mult(
    input  wire signed [7:0]  a_q17,      // Q1.7
    input  wire signed [7:0]  b_q17,      // Q1.7
    output wire signed [15:0] product_q214 // Q2.14
);

    // Multiplication: Q1.7 × Q1.7 = Q2.14
    assign product_q214 = a_q17 * b_q17;

endmodule

