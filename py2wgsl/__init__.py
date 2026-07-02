"""py2wgsl: compile a restricted subset of Python into WGSL compute shaders.

See py2wgsl/compiler.py for the full documentation of the supported subset,
and py2wgsl/README.md for usage examples.
"""

__version__ = "0.1.0"

from .compiler import (
    Array,
    BufferBinding,
    CompiledKernel,
    UniformField,
    WGSLCompileError,
    array_length,
    barrier,
    compile_kernel,
    compile_kernel_source,
    f32,
    global_id,
    i32,
    local_id,
    storage_barrier,
    u32,
    workgroup_id,
)

__all__ = [
    "Array",
    "BufferBinding",
    "CompiledKernel",
    "UniformField",
    "WGSLCompileError",
    "array_length",
    "barrier",
    "compile_kernel",
    "compile_kernel_source",
    "f32",
    "global_id",
    "i32",
    "local_id",
    "storage_barrier",
    "u32",
    "workgroup_id",
]