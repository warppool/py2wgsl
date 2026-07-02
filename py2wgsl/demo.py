"""Demo kernels for py2wgsl. Run `python -m py2wgsl.demo` to print the WGSL.

Two examples:
  - scale_add: the classic elementwise a*x + b, using uniform scalar params
  - monte_carlo_pi: the same Monte Carlo pi estimation this project runs in
    browsers, written in Python and compiled to WGSL (one hit-count per
    thread instead of the hand-written shader's atomic accumulator)
"""

from py2wgsl import Array, array_length, compile_kernel, f32, global_id, u32


def scale_add(scale: f32, offset: f32, values: Array[f32], result: Array[f32]):
    """result[i] = values[i] * scale + offset"""
    i = global_id()
    if i < array_length(result):
        result[i] = values[i] * scale + offset


def monte_carlo_pi(samples_per_thread: u32, hits: Array[u32]):
    """Count random points inside the unit quarter circle, one count per thread.

    Uses a PCG-style hash PRNG (same family as shaders/monte_carlo_pi.wgsl).
    Integer arithmetic wraps at 32 bits, which is exactly what the hash wants.
    """
    i = global_id()
    if i < array_length(hits):
        count = u32(0)
        for s in range(samples_per_thread):
            seed = i * 747796405 + s * 2891336453 + 1
            # PCG output permutation, once for x and once for y
            state = seed * 747796405 + 2891336453
            word = ((state >> ((state >> 28) + 4)) ^ state) * 277803737
            rx = (word >> 22) ^ word
            state = state * 747796405 + 2891336453
            word2 = ((state >> ((state >> 28) + 4)) ^ state) * 277803737
            ry = (word2 >> 22) ^ word2
            x = f32(rx) / 4294967295.0
            y = f32(ry) / 4294967295.0
            if x * x + y * y <= 1.0:
                count += 1
        hits[i] = count


def main():
    for fn in (scale_add, monte_carlo_pi):
        kernel = compile_kernel(fn)
        print(f"// ===== {kernel.name} =====")
        print(kernel.wgsl)


if __name__ == "__main__":
    main()
