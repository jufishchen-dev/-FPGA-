// Normalization Module
// Converts 8-bit unsigned pixel (0-255) to Q1.7 format
// Formula: (pixel - 128) → Q1.7
module normalize(
    input  wire [7:0]  pixel_in,     // Input pixel (0-255)
    output wire [7:0]  pixel_out     // Output pixel (Q1.7 signed)
);

    // Normalization: (pixel - 128)
    // This converts 0-255 range to -128 to +127 range (Q1.7)
    assign pixel_out = pixel_in - 8'd128;

endmodule

