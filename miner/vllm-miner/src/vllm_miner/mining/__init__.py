"""Mining a matmul: the A-side pipeline, the lottery tiles and thresholds,
the mined custom op, and CUDA graphs: mining runs only in captured graphs, each
replay is credited to the live job, and capture never overlaps a mining kernel."""
