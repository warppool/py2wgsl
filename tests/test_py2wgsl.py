"""Tests for the py2wgsl Python -> WGSL compiler.

These tests check the structure and content of the generated WGSL text and
the compiler's error reporting. They do not need a GPU.
"""

import math

import pytest

from py2wgsl import (
    Array,
    WGSLCompileError,
    array_length,
    barrier,
    compile_kernel,
    compile_kernel_source,
    f32,
    global_id,
    i32,
    local_id,
    u32,
)


# ---------------------------------------------------------------------------
# Reference kernel used across several tests.
# ---------------------------------------------------------------------------

def scale_add(scale: f32, offset: f32, values: Array[f32], result: Array[f32]):
    """result[i] = values[i] * scale + offset"""
    i = global_id()
    if i < array_length(result):
        result[i] = values[i] * scale + offset


class TestKernelStructure:
    def test_scale_add_compiles_to_full_module(self):
        kernel = compile_kernel(scale_add)
        wgsl = kernel.wgsl
        assert "struct Params {" in wgsl
        assert "scale: f32," in wgsl
        assert "offset: f32," in wgsl
        assert "@group(0) @binding(0) var<uniform> params: Params;" in wgsl
        assert "@group(0) @binding(1) var<storage, read> values: array<f32>;" in wgsl
        assert "@group(0) @binding(2) var<storage, read_write> result: array<f32>;" in wgsl
        assert "@compute @workgroup_size(64)" in wgsl
        assert "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {" in wgsl

    def test_scalar_params_become_uniform_references(self):
        wgsl = compile_kernel(scale_add).wgsl
        assert "params.scale" in wgsl
        assert "params.offset" in wgsl

    def test_docstring_becomes_comment(self):
        wgsl = compile_kernel(scale_add).wgsl
        assert "// result[i] = values[i] * scale + offset" in wgsl

    def test_metadata(self):
        kernel = compile_kernel(scale_add, workgroup_size=128)
        assert kernel.name == "scale_add"
        assert kernel.entry_point == "main"
        assert kernel.workgroup_size == 128
        assert "@workgroup_size(128)" in kernel.wgsl
        assert [(u.name, u.type) for u in kernel.uniforms] == [
            ("scale", "f32"), ("offset", "f32")]
        assert [(b.name, b.element_type, b.access, b.binding)
                for b in kernel.buffers] == [
            ("values", "f32", "read", 1),
            ("result", "f32", "read_write", 2),
        ]

    def test_no_uniforms_buffers_start_at_binding_zero(self):
        def copy(src: Array[f32], dst: Array[f32]):
            i = global_id()
            dst[i] = src[i]

        kernel = compile_kernel(copy)
        assert "struct Params" not in kernel.wgsl
        assert "@binding(0) var<storage, read> src" in kernel.wgsl
        assert "@binding(1) var<storage, read_write> dst" in kernel.wgsl

    def test_str_returns_wgsl(self):
        kernel = compile_kernel(scale_add)
        assert str(kernel) == kernel.wgsl

    def test_compile_from_source_string(self):
        src = """
def double(x: Array[f32], y: Array[f32]):
    i = global_id()
    y[i] = x[i] * 2.0
"""
        kernel = compile_kernel_source(src)
        assert kernel.name == "double"
        assert "y[i] = x[i] * 2.0;" in kernel.wgsl

    def test_integer_buffer_types(self):
        def ints(a: Array[i32], b: Array[u32], out_buf: Array[i32]):
            i = global_id()
            out_buf[i] = a[i]

        wgsl = compile_kernel(ints).wgsl
        assert "a: array<i32>" in wgsl
        assert "b: array<u32>" in wgsl
        assert "out_buf: array<i32>" in wgsl


class TestStatements:
    def test_for_range(self):
        def k(n: i32, out_buf: Array[i32]):
            total = 0
            for j in range(n):
                total += j
            out_buf[global_id()] = total

        wgsl = compile_kernel(k).wgsl
        assert "for (var j: i32 = 0; j < params.n; j++) {" in wgsl
        assert "total += j;" in wgsl

    def test_for_range_start_stop_step(self):
        def k(out_buf: Array[i32]):
            total = 0
            for j in range(10, 0, -2):
                total += j
            out_buf[global_id()] = total

        wgsl = compile_kernel(k).wgsl
        assert "for (var j: i32 = 10; j > 0; j += -2) {" in wgsl

    def test_sequential_loops_can_reuse_variable(self):
        def k(out_buf: Array[i32]):
            total = 0
            for j in range(3):
                total += j
            for j in range(5):
                total += j
            out_buf[global_id()] = total

        assert compile_kernel(k).wgsl.count("for (var j: i32") == 2

    def test_while_break_continue(self):
        def k(out_buf: Array[i32]):
            n = 0
            while True:
                n += 1
                if n > 100:
                    break
                if n == 3:
                    continue
            out_buf[global_id()] = n

        wgsl = compile_kernel(k).wgsl
        assert "while (true) {" in wgsl
        assert "break;" in wgsl
        assert "continue;" in wgsl

    def test_if_elif_else(self):
        def k(x: Array[f32]):
            i = global_id()
            if x[i] > 1.0:
                x[i] = 1.0
            elif x[i] < 0.0:
                x[i] = 0.0
            else:
                x[i] = 0.5

        wgsl = compile_kernel(k).wgsl
        assert "if (x[i] > 1.0) {" in wgsl
        assert "} else if (x[i] < 0.0) {" in wgsl
        assert "} else {" in wgsl

    def test_annotated_declaration(self):
        def k(out_buf: Array[u32]):
            count: u32 = 0
            count += 1
            out_buf[global_id()] = count

        assert "var count: u32 = 0;" in compile_kernel(k).wgsl

    def test_early_return(self):
        def k(x: Array[f32]):
            i = global_id()
            if i >= array_length(x):
                return
            x[i] = 0.0

        assert "return;" in compile_kernel(k).wgsl

    def test_barrier_statement(self):
        def k(x: Array[f32]):
            i = global_id()
            barrier()
            x[i] = 1.0

        assert "workgroupBarrier();" in compile_kernel(k).wgsl


class TestExpressions:
    def test_conditional_expression_compiles_to_select(self):
        def k(x: Array[f32], y: Array[f32]):
            i = global_id()
            y[i] = x[i] if x[i] > 0.0 else 0.0

        assert "select(0.0, x[i], x[i] > 0.0)" in compile_kernel(k).wgsl

    def test_bool_ops(self):
        def k(x: Array[f32]):
            i = global_id()
            if x[i] > 0.0 and (x[i] < 1.0 or not (x[i] == 2.0)):
                x[i] = 0.0

        wgsl = compile_kernel(k).wgsl
        assert "&&" in wgsl
        assert "||" in wgsl
        assert "!" in wgsl

    def test_bitwise_and_shifts(self):
        def k(x: Array[u32]):
            i = global_id()
            v = x[i]
            v = ((v >> 3) ^ v) & 255
            v = (v << 2) | 1
            x[i] = ~v

        wgsl = compile_kernel(k).wgsl
        for op in (">>", "<<", "^", "&", "|", "~"):
            assert op in wgsl

    def test_math_builtins(self):
        def k(x: Array[f32]):
            i = global_id()
            x[i] = math.sqrt(x[i]) + math.sin(x[i]) + min(x[i], 1.0) \
                + clamp(x[i], 0.0, 1.0) + math.pi

        wgsl = compile_kernel(k).wgsl
        assert "sqrt(x[i])" in wgsl
        assert "sin(x[i])" in wgsl
        assert "min(x[i], 1.0)" in wgsl
        assert "clamp(x[i], 0.0, 1.0)" in wgsl
        assert "3.141592653589793" in wgsl

    def test_casts(self):
        def k(x: Array[f32], out_buf: Array[u32]):
            i = global_id()
            out_buf[i] = u32(x[i] * 255.0)
            x[i] = f32(i) + float(out_buf[i])

        wgsl = compile_kernel(k).wgsl
        assert "u32(x[i] * 255.0)" in wgsl
        assert "var i: u32 = gid.x;" in wgsl
        assert "f32(i) + f32(out_buf[i])" in wgsl

    def test_floordiv_int_and_float(self):
        # int // int -> plain WGSL '/', float // float -> floor(a / b)
        def ki(n: i32, out_buf: Array[i32]):
            out_buf[global_id()] = n // 2

        def kf(x: Array[f32]):
            i = global_id()
            x[i] = x[i] // 2.0

        assert "params.n / 2" in compile_kernel(ki).wgsl
        assert "floor(x[i] / 2.0)" in compile_kernel(kf).wgsl

    def test_pow_operator(self):
        def k(x: Array[f32]):
            i = global_id()
            x[i] = x[i] ** 2.0

        assert "pow(x[i], 2.0)" in compile_kernel(k).wgsl

    def test_array_length(self):
        wgsl = compile_kernel(scale_add).wgsl
        assert "arrayLength(&result)" in wgsl

    def test_local_id_adds_builtin_param(self):
        def k(x: Array[f32]):
            x[local_id()] = 0.0

        wgsl = compile_kernel(k).wgsl
        assert "@builtin(local_invocation_id) lid: vec3<u32>" in wgsl
        assert "x[lid.x] = 0.0;" in wgsl


class TestErrors:
    def expect(self, fn, match):
        with pytest.raises(WGSLCompileError, match=match):
            compile_kernel(fn)

    def test_missing_annotation(self):
        src = "def k(x):\n    x[0] = 1.0\n"
        with pytest.raises(WGSLCompileError, match="needs a type annotation"):
            compile_kernel_source(src)

    def test_int_true_division_rejected(self):
        def k(n: i32, out_buf: Array[i32]):
            out_buf[global_id()] = n / 2

        self.expect(k, "use '//' for integer division")

    def test_type_mismatch_without_cast(self):
        def k(n: i32, x: Array[f32]):
            i = global_id()
            x[i] = x[i] + n

        self.expect(k, "no implicit conversions")

    def test_chained_comparison_rejected(self):
        def k(x: Array[f32]):
            i = global_id()
            if 0.0 < x[i] < 1.0:
                x[i] = 0.0

        self.expect(k, "chained comparisons")

    def test_return_value_rejected(self):
        def k(x: Array[f32]):
            return 1.0

        self.expect(k, "cannot return values")

    def test_bool_uniform_rejected(self):
        src = "def k(flag: bool, x: Array[f32]):\n    x[0] = 1.0\n"
        with pytest.raises(WGSLCompileError, match="not host-shareable"):
            compile_kernel_source(src)

    def test_unknown_function_rejected(self):
        def helper(v):
            return v

        def k(x: Array[f32]):
            i = global_id()
            x[i] = helper(x[i])

        self.expect(k, "unknown function 'helper'")

    def test_buffer_without_index_rejected(self):
        def k(x: Array[f32], y: Array[f32]):
            y = x

        self.expect(k, "must be indexed")

    def test_string_literal_rejected(self):
        def k(x: Array[f32]):
            i = global_id()
            v = "hello"
            x[i] = 0.0

        self.expect(k, "unsupported literal")

    def test_reserved_name_rejected(self):
        src = "def k(out: Array[f32]):\n    out[0] = 1.0\n"
        with pytest.raises(WGSLCompileError, match="reserved in WGSL"):
            compile_kernel_source(src)

    def test_truthiness_rejected(self):
        def k(n: i32, x: Array[f32]):
            if n:
                x[0] = 1.0

        self.expect(k, "no truthiness")

    def test_unsupported_statement_rejected(self):
        def k(x: Array[f32]):
            for pair in [1, 2]:
                x[0] = 1.0

        self.expect(k, "range")

    def test_block_scoped_variable_not_visible_after_block(self):
        def k(x: Array[f32]):
            i = global_id()
            if i == 0:
                v = 1.0
            x[i] = v

        self.expect(k, "undefined variable 'v'")

    def test_non_constant_range_step_rejected(self):
        def k(n: i32, x: Array[f32]):
            for j in range(0, 10, n):
                x[j] = 0.0

        self.expect(k, "integer constant")

    def test_error_includes_line_number(self):
        def k(x: Array[f32]):
            i = global_id()
            x[i] = x[i] / 0  # int/float mix is fine; this is div by int literal

        try:
            compile_kernel(k)
        except WGSLCompileError as exc:
            assert "line" in str(exc)
        else:
            # x[i] / 0 unifies to f32 so it actually compiles; force a real error
            def k2(x: Array[f32]):
                y = undefined_name
                x[0] = 0.0

            with pytest.raises(WGSLCompileError, match=r"line \d+"):
                compile_kernel(k2)