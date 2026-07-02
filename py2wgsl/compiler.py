"""py2wgsl: compile a restricted subset of Python into WGSL compute shaders.

The compiler parses a Python "kernel" function with Python's `ast` module and
emits a complete WGSL compute shader module that runs on WebGPU. A kernel is
an ordinary Python function whose parameters are annotated with the marker
types exported by this package:

    from py2wgsl import Array, f32, compile_kernel, global_id, array_length

    def scale_add(scale: f32, offset: f32, values: Array[f32], result: Array[f32]):
        i = global_id()
        if i < array_length(result):
            result[i] = values[i] * scale + offset

    kernel = compile_kernel(scale_add, workgroup_size=64)
    print(kernel.wgsl)  # ready to pass to device.createShaderModule()

Parameter mapping:
  - Scalar params (f32 / i32 / u32, or the Python aliases float / int) are
    packed into a uniform struct bound at @group(0) @binding(0).
  - Array[T] params become storage buffers bound in declaration order after
    the uniform block. Buffers the kernel writes to get read_write access;
    the rest are read-only.

Supported Python subset:
  - assignments (first assignment declares a `var` with an inferred type),
    annotated assignments, augmented assignments (+=, -=, ...)
  - if / elif / else, while, `for i in range(start, stop, step)` with a
    constant step, break / continue, bare `return`
  - arithmetic, comparison, boolean, and bitwise operators; conditional
    expressions (`a if c else b` compiles to WGSL `select`)
  - math builtins (sqrt, sin, floor, min, max, clamp, ...), either bare or
    as `math.sqrt(...)`; `math.pi` / `math.e` / `math.tau` constants
  - casts: f32(x), i32(x), u32(x) (and float/int aliases)
  - GPU builtins: global_id(), local_id(), workgroup_id(),
    array_length(buffer), barrier(), storage_barrier()

Deliberate semantic differences from Python (WGSL semantics win):
  - integers wrap at 32 bits (i32 / u32), they are not bignums
  - `/` on integers is an error: use `//` or cast with f32() first
  - `//` on integers truncates toward zero (Python floors) for negatives
  - variables declared inside an if/while/for body are scoped to that block
  - `range()` bounds are re-evaluated every iteration, not captured once
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from dataclasses import dataclass


class WGSLCompileError(Exception):
    """Raised when the Python source cannot be translated to WGSL."""

    def __init__(self, message: str, node: ast.AST | None = None):
        if node is not None and hasattr(node, "lineno"):
            message = f"line {node.lineno}: {message}"
        super().__init__(message)


# ---------------------------------------------------------------------------
# Marker types and stub builtins.
#
# These exist so kernel source is valid, importable Python. They are only
# markers: the compiler works on the AST and never executes the kernel, and
# the stubs raise if called outside a compiled kernel.
# ---------------------------------------------------------------------------

class f32:
    """Marker type: 32-bit float."""


class i32:
    """Marker type: 32-bit signed integer."""


class u32:
    """Marker type: 32-bit unsigned integer."""


class Array:
    """Marker type for a storage buffer parameter, e.g. Array[f32]."""

    def __class_getitem__(cls, item):
        return cls


def _stub(name):
    def fn(*_args, **_kwargs):
        raise RuntimeError(f"{name}() is only meaningful inside a compiled kernel")
    fn.__name__ = name
    return fn


global_id = _stub("global_id")          # -> gid.x (u32), global invocation index
local_id = _stub("local_id")            # -> lid.x (u32), index within workgroup
workgroup_id = _stub("workgroup_id")    # -> wid.x (u32), workgroup index
array_length = _stub("array_length")    # -> arrayLength(&buffer) (u32)
barrier = _stub("barrier")              # -> workgroupBarrier()
storage_barrier = _stub("storage_barrier")  # -> storageBarrier()


# ---------------------------------------------------------------------------
# Type system.
#
# Types are plain strings: the concrete WGSL scalar types plus two "abstract"
# literal types that mirror WGSL's abstract-int / abstract-float, which convert
# implicitly to any compatible concrete type (so `x * 2` works when x: f32).
# ---------------------------------------------------------------------------

_CONCRETE_SCALARS = {"f32", "i32", "u32", "bool"}
_INT_TYPES = {"i32", "u32", "abstract_int"}
_FLOAT_TYPES = {"f32", "abstract_float"}
_NUMERIC_TYPES = _INT_TYPES | _FLOAT_TYPES

# Python annotation names accepted for scalars/elements -> WGSL type.
_TYPE_ALIASES = {"f32": "f32", "i32": "i32", "u32": "u32",
                 "float": "f32", "int": "i32", "bool": "bool"}


def _concrete(t: str) -> str:
    """Materialize abstract literal types to WGSL's defaults (int->i32, float->f32)."""
    return {"abstract_int": "i32", "abstract_float": "f32"}.get(t, t)


def _pretty(t: str) -> str:
    return {"abstract_int": "int literal", "abstract_float": "float literal"}.get(t, t)


def _unify(a: str, b: str, node: ast.AST) -> str:
    """Result type of combining two operand types, mirroring WGSL conversion rules.

    WGSL has no implicit conversions between concrete types (i32 + f32 is an
    error), but abstract literals convert to any compatible concrete type.
    """
    if a == b:
        return a
    if a == "abstract_int" and b in _NUMERIC_TYPES:
        return b
    if b == "abstract_int" and a in _NUMERIC_TYPES:
        return a
    if {a, b} == {"abstract_float", "f32"}:
        return "f32"
    raise WGSLCompileError(
        f"type mismatch: {_pretty(a)} vs {_pretty(b)} "
        f"(WGSL has no implicit conversions; add an explicit cast like f32(...))",
        node,
    )


def _check_assignable(target_t: str, value_t: str, node: ast.AST) -> None:
    """Check that a value type can be stored into a variable of target type."""
    if value_t == target_t:
        return
    if value_t == "abstract_int" and target_t in ("i32", "u32", "f32"):
        return
    if value_t == "abstract_float" and target_t == "f32":
        return
    raise WGSLCompileError(
        f"cannot assign {_pretty(value_t)} to {_pretty(target_t)} "
        f"(add an explicit cast like {target_t}(...))",
        node,
    )


# ---------------------------------------------------------------------------
# Builtin function tables (Python name -> WGSL name is identity for all).
# ---------------------------------------------------------------------------

# One-argument float-only functions.
_FLOAT_FUNCS_1 = {
    "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh",
    "tanh", "exp", "exp2", "log", "log2", "floor", "ceil", "fract", "round",
    "trunc",
}
# One-argument functions that accept ints or floats.
_ANY_FUNCS_1 = {"abs", "sign"}
# Two-argument float-only functions.
_FLOAT_FUNCS_2 = {"pow", "atan2", "step"}
# Two-argument functions that accept ints or floats.
_ANY_FUNCS_2 = {"min", "max"}
# Three-argument float-only functions.
_FLOAT_FUNCS_3 = {"mix", "fma", "smoothstep"}
# Three-argument functions that accept ints or floats.
_ANY_FUNCS_3 = {"clamp"}

_CASTS = {"f32": "f32", "float": "f32", "i32": "i32", "int": "i32", "u32": "u32"}

# GPU builtins that read a compute-shader builtin value:
# python name -> (emitted variable, WGSL @builtin name)
_ID_BUILTINS = {
    "global_id": ("gid", "global_invocation_id"),
    "local_id": ("lid", "local_invocation_id"),
    "workgroup_id": ("wid", "workgroup_id"),
}

_MATH_CONSTANTS = {
    "pi": "3.141592653589793",
    "e": "2.718281828459045",
    "tau": "6.283185307179586",
}

# Names that would collide with WGSL keywords or with identifiers this
# compiler emits itself. Kept deliberately conservative.
_RESERVED_NAMES = {
    # emitted by the compiler
    "main", "params", "gid", "lid", "wid", "Params",
    # WGSL keywords / reserved words users are likely to hit
    "let", "var", "const", "fn", "struct", "array", "atomic", "ptr",
    "if", "else", "switch", "case", "default", "loop", "for", "while",
    "break", "continue", "return", "discard", "true", "false",
    "f32", "i32", "u32", "bool", "f16",
    "vec2", "vec3", "vec4", "mat2x2", "mat3x3", "mat4x4",
    "uniform", "storage", "workgroup", "private", "function",
    "read", "write", "read_write", "in", "out", "override", "enable",
}

_BIN_OPS = {
    ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "%",
    ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^",
    ast.LShift: "<<", ast.RShift: ">>",
}

_CMP_OPS = {
    ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=",
    ast.Gt: ">", ast.GtE: ">=",
}


# ---------------------------------------------------------------------------
# Public result types.
# ---------------------------------------------------------------------------

@dataclass
class BufferBinding:
    """A storage buffer binding in the generated shader."""
    name: str
    element_type: str   # "f32", "i32", or "u32"
    access: str         # "read" or "read_write"
    binding: int


@dataclass
class UniformField:
    """One scalar kernel parameter, packed into the uniform Params struct."""
    name: str
    type: str


@dataclass
class CompiledKernel:
    """The result of compiling a Python kernel to WGSL."""
    name: str
    wgsl: str
    entry_point: str
    workgroup_size: int
    buffers: list[BufferBinding]
    uniforms: list[UniformField]

    def __str__(self) -> str:
        return self.wgsl


# ---------------------------------------------------------------------------
# Public API.
# ---------------------------------------------------------------------------

def compile_kernel(func, workgroup_size: int = 64) -> CompiledKernel:
    """Compile a Python function object into a WGSL compute shader."""
    try:
        source = textwrap.dedent(inspect.getsource(func))
    except (OSError, TypeError) as exc:
        raise WGSLCompileError(f"cannot read source of {func!r}: {exc}") from exc
    return compile_kernel_source(source, func_name=func.__name__,
                                 workgroup_size=workgroup_size)


def compile_kernel_source(source: str, func_name: str | None = None,
                          workgroup_size: int = 64) -> CompiledKernel:
    """Compile a Python source string containing a kernel function.

    If `func_name` is None, the first function definition found is compiled.
    """
    tree = ast.parse(textwrap.dedent(source))
    fn = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if func_name is None or node.name == func_name:
                fn = node
                break
        if isinstance(node, ast.AsyncFunctionDef):
            raise WGSLCompileError("async functions cannot be kernels", node)
    if fn is None:
        raise WGSLCompileError(f"no function named {func_name!r} found in source")
    if not 1 <= workgroup_size <= 256:
        raise WGSLCompileError("workgroup_size must be between 1 and 256")
    return _KernelCompiler(fn, workgroup_size).compile()


# ---------------------------------------------------------------------------
# The compiler itself.
# ---------------------------------------------------------------------------

class _KernelCompiler:
    """Compiles one FunctionDef AST into a WGSL module."""

    def __init__(self, fn: ast.FunctionDef, workgroup_size: int):
        self.fn = fn
        self.workgroup_size = workgroup_size
        self.buffers: dict[str, BufferBinding] = {}
        self.uniforms: list[UniformField] = []
        self.scalars: dict[str, str] = {}      # scalar param name -> type
        self.locals: dict[str, str] = {}       # local var name -> type
        self.scopes: list[set[str]] = [set()]  # names declared per block scope
        self.used_id_builtins: set[str] = {"gid"}  # gid always in signature
        self.body_lines: list[str] = []
        self.indent = 1

    # -- top level ----------------------------------------------------------

    def compile(self) -> CompiledKernel:
        self._parse_signature()
        self._detect_buffer_writes()

        body = list(self.fn.body)
        # A leading docstring becomes a WGSL comment.
        if body and isinstance(body[0], ast.Expr) \
                and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            for line in body.pop(0).value.value.strip().splitlines():
                self._line(f"// {line.strip()}")
        if not body:
            raise WGSLCompileError("kernel body is empty", self.fn)
        for stmt in body:
            self._stmt(stmt)

        return CompiledKernel(
            name=self.fn.name,
            wgsl=self._assemble(),
            entry_point="main",
            workgroup_size=self.workgroup_size,
            buffers=list(self.buffers.values()),
            uniforms=list(self.uniforms),
        )

    def _parse_signature(self) -> None:
        args = self.fn.args
        if args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs \
                or args.defaults or args.kw_defaults:
            raise WGSLCompileError(
                "kernel parameters must be plain positional arguments "
                "without defaults", self.fn)

        scalar_names: list[tuple[str, str]] = []
        buffer_names: list[tuple[str, str]] = []
        for arg in args.args:
            name = arg.arg
            self._check_name(name, arg)
            if arg.annotation is None:
                raise WGSLCompileError(
                    f"parameter '{name}' needs a type annotation "
                    f"(f32, i32, u32, or Array[...])", arg)
            kind, wgsl_type = self._parse_annotation(arg.annotation, name)
            if kind == "scalar":
                if wgsl_type == "bool":
                    raise WGSLCompileError(
                        f"parameter '{name}': bool is not host-shareable in "
                        f"WGSL uniform buffers; use u32 with 0/1 instead", arg)
                scalar_names.append((name, wgsl_type))
            else:
                buffer_names.append((name, wgsl_type))

        for name, t in scalar_names:
            self.scalars[name] = t
            self.uniforms.append(UniformField(name=name, type=t))
        # Uniform block (if any) takes binding 0; buffers follow in order.
        next_binding = 1 if self.uniforms else 0
        for name, t in buffer_names:
            self.buffers[name] = BufferBinding(
                name=name, element_type=t, access="read", binding=next_binding)
            next_binding += 1

    def _parse_annotation(self, node: ast.expr, param: str) -> tuple[str, str]:
        if isinstance(node, ast.Name) and node.id in _TYPE_ALIASES:
            return "scalar", _TYPE_ALIASES[node.id]
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) \
                and node.value.id == "Array":
            elem = node.slice
            if isinstance(elem, ast.Name) and _TYPE_ALIASES.get(elem.id) in \
                    ("f32", "i32", "u32"):
                return "buffer", _TYPE_ALIASES[elem.id]
            raise WGSLCompileError(
                f"parameter '{param}': Array element type must be f32, i32, "
                f"or u32", node)
        raise WGSLCompileError(
            f"parameter '{param}': unsupported annotation; use f32, i32, u32, "
            f"or Array[f32] / Array[i32] / Array[u32]", node)

    def _detect_buffer_writes(self) -> None:
        """Buffers assigned through a subscript get read_write access."""
        for node in ast.walk(self.fn):
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            for target in targets:
                if isinstance(target, ast.Subscript) \
                        and isinstance(target.value, ast.Name) \
                        and target.value.id in self.buffers:
                    self.buffers[target.value.id].access = "read_write"

    def _assemble(self) -> str:
        lines = [f"// Generated by py2wgsl from Python kernel '{self.fn.name}'."
                 " Do not edit by hand.", ""]
        if self.uniforms:
            lines.append("struct Params {")
            for u in self.uniforms:
                lines.append(f"    {u.name}: {u.type},")
            lines.append("}")
            lines.append("")
            lines.append("@group(0) @binding(0) var<uniform> params: Params;")
        for buf in self.buffers.values():
            lines.append(
                f"@group(0) @binding({buf.binding}) "
                f"var<storage, {buf.access}> {buf.name}: array<{buf.element_type}>;")
        lines.append("")

        entry_params = ["@builtin(global_invocation_id) gid: vec3<u32>"]
        if "lid" in self.used_id_builtins:
            entry_params.append("@builtin(local_invocation_id) lid: vec3<u32>")
        if "wid" in self.used_id_builtins:
            entry_params.append("@builtin(workgroup_id) wid: vec3<u32>")

        lines.append(f"@compute @workgroup_size({self.workgroup_size})")
        lines.append(f"fn main({', '.join(entry_params)}) {{")
        lines.extend(self.body_lines)
        lines.append("}")
        lines.append("")
        return "\n".join(lines)

    # -- scope / emit helpers -------------------------------------------------

    def _line(self, text: str) -> None:
        self.body_lines.append("    " * self.indent + text)

    def _emit_block(self, stmts: list[ast.stmt]) -> None:
        """Emit statements in a nested WGSL block scope."""
        self.scopes.append(set())
        self.indent += 1
        for stmt in stmts:
            self._stmt(stmt)
        self.indent -= 1
        for name in self.scopes.pop():
            del self.locals[name]

    def _check_name(self, name: str, node: ast.AST) -> None:
        if name in _RESERVED_NAMES:
            raise WGSLCompileError(
                f"'{name}' is reserved in WGSL or used by the generated "
                f"shader; please rename it", node)

    def _declare(self, name: str, wgsl_type: str, node: ast.AST) -> None:
        self._check_name(name, node)
        if name in self.locals or name in self.scalars or name in self.buffers:
            raise WGSLCompileError(
                f"'{name}' is already defined (block-scoped shadowing is not "
                f"supported)", node)
        self.locals[name] = wgsl_type
        self.scopes[-1].add(name)

    @staticmethod
    def _strip_parens(code: str) -> str:
        """Drop one redundant outer paren pair for readability."""
        if not (code.startswith("(") and code.endswith(")")):
            return code
        depth = 0
        for i, ch in enumerate(code):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(code) - 1:
                    return code  # outer parens close early; not redundant
        return code[1:-1]

    def _bool_expr(self, node: ast.expr, context: str) -> str:
        code, t = self._expr(node)
        if t != "bool":
            raise WGSLCompileError(
                f"{context} must be a bool expression, got {_pretty(t)} "
                f"(WGSL has no truthiness; write an explicit comparison)", node)
        return self._strip_parens(code)

    # -- statements -----------------------------------------------------------

    def _stmt(self, node: ast.stmt) -> None:
        if isinstance(node, ast.Assign):
            self._stmt_assign(node)
        elif isinstance(node, ast.AnnAssign):
            self._stmt_ann_assign(node)
        elif isinstance(node, ast.AugAssign):
            self._stmt_aug_assign(node)
        elif isinstance(node, ast.If):
            self._stmt_if(node)
        elif isinstance(node, ast.While):
            self._stmt_while(node)
        elif isinstance(node, ast.For):
            self._stmt_for(node)
        elif isinstance(node, ast.Return):
            if node.value is not None:
                raise WGSLCompileError(
                    "kernels cannot return values; write results to an output "
                    "buffer instead", node)
            self._line("return;")
        elif isinstance(node, ast.Break):
            self._line("break;")
        elif isinstance(node, ast.Continue):
            self._line("continue;")
        elif isinstance(node, ast.Pass):
            pass
        elif isinstance(node, ast.Expr):
            self._stmt_expr(node)
        else:
            raise WGSLCompileError(
                f"unsupported statement: {type(node).__name__}", node)

    def _stmt_assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            raise WGSLCompileError("chained assignment (a = b = ...) is not "
                                   "supported", node)
        target = node.targets[0]
        value_code, value_t = self._expr(node.value)
        value_code = self._strip_parens(value_code)

        if isinstance(target, ast.Name):
            name = target.id
            if name in self.locals:
                _check_assignable(self.locals[name], value_t, node)
                self._line(f"{name} = {value_code};")
            elif name in self.scalars or name in self.buffers:
                raise WGSLCompileError(
                    f"cannot assign to kernel parameter '{name}'", node)
            else:
                var_t = _concrete(value_t)
                if var_t not in _CONCRETE_SCALARS:
                    raise WGSLCompileError(
                        f"cannot declare a variable of type {_pretty(value_t)}",
                        node)
                self._declare(name, var_t, node)
                self._line(f"var {name}: {var_t} = {value_code};")
        elif isinstance(target, ast.Subscript):
            store_code, elem_t = self._subscript(target)
            _check_assignable(elem_t, value_t, node)
            self._line(f"{store_code} = {value_code};")
        else:
            raise WGSLCompileError(
                f"unsupported assignment target: {type(target).__name__}", node)

    def _stmt_ann_assign(self, node: ast.AnnAssign) -> None:
        if not isinstance(node.target, ast.Name):
            raise WGSLCompileError("annotated assignment target must be a "
                                   "simple name", node)
        if node.value is None:
            raise WGSLCompileError("annotated declarations need an initial "
                                   "value", node)
        if not (isinstance(node.annotation, ast.Name)
                and node.annotation.id in _TYPE_ALIASES):
            raise WGSLCompileError("variable annotation must be f32, i32, "
                                   "u32, or bool", node)
        var_t = _TYPE_ALIASES[node.annotation.id]
        value_code, value_t = self._expr(node.value)
        _check_assignable(var_t, value_t, node)
        self._declare(node.target.id, var_t, node)
        self._line(f"var {node.target.id}: {var_t} = "
                   f"{self._strip_parens(value_code)};")

    def _stmt_aug_assign(self, node: ast.AugAssign) -> None:
        op_type = type(node.op)
        if op_type not in _BIN_OPS:
            raise WGSLCompileError(
                f"unsupported augmented assignment operator: "
                f"{op_type.__name__}", node)
        op = _BIN_OPS[op_type]

        if isinstance(node.target, ast.Name):
            name = node.target.id
            if name not in self.locals:
                raise WGSLCompileError(
                    f"'{name}' must be assigned before using {op}=", node)
            target_code, target_t = name, self.locals[name]
        elif isinstance(node.target, ast.Subscript):
            target_code, target_t = self._subscript(node.target)
        else:
            raise WGSLCompileError("unsupported augmented assignment target",
                                   node)

        value_code, value_t = self._expr(node.value)
        result_t = self._binop_type(op_type, target_t, value_t, node)
        _check_assignable(target_t, result_t, node)
        self._line(f"{target_code} {op}= {self._strip_parens(value_code)};")

    def _stmt_if(self, node: ast.If) -> None:
        cond = self._bool_expr(node.test, "if condition")
        self._line(f"if ({cond}) {{")
        self._emit_block(node.body)
        orelse = node.orelse
        while orelse:
            if len(orelse) == 1 and isinstance(orelse[0], ast.If):
                elif_node = orelse[0]
                cond = self._bool_expr(elif_node.test, "elif condition")
                self._line(f"}} else if ({cond}) {{")
                self._emit_block(elif_node.body)
                orelse = elif_node.orelse
            else:
                self._line("} else {")
                self._emit_block(orelse)
                orelse = []
        self._line("}")

    def _stmt_while(self, node: ast.While) -> None:
        if node.orelse:
            raise WGSLCompileError("while/else is not supported", node)
        cond = self._bool_expr(node.test, "while condition")
        self._line(f"while ({cond}) {{")
        self._emit_block(node.body)
        self._line("}")

    def _stmt_for(self, node: ast.For) -> None:
        if node.orelse:
            raise WGSLCompileError("for/else is not supported", node)
        if not isinstance(node.target, ast.Name):
            raise WGSLCompileError("loop variable must be a simple name", node)
        it = node.iter
        if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name)
                and it.func.id == "range" and not it.keywords
                and 1 <= len(it.args) <= 3):
            raise WGSLCompileError(
                "for loops must iterate over range(stop), "
                "range(start, stop), or range(start, stop, step)", node)

        if len(it.args) == 1:
            start_code, start_t = "0", "abstract_int"
            stop_code, stop_t = self._expr(it.args[0])
        else:
            start_code, start_t = self._expr(it.args[0])
            stop_code, stop_t = self._expr(it.args[1])
            start_code = self._strip_parens(start_code)

        step = 1
        if len(it.args) == 3:
            step_node = it.args[2]
            if isinstance(step_node, ast.UnaryOp) \
                    and isinstance(step_node.op, ast.USub):
                step_node = step_node.operand
                sign = -1
            else:
                sign = 1
            if not (isinstance(step_node, ast.Constant)
                    and isinstance(step_node.value, int)
                    and not isinstance(step_node.value, bool)):
                raise WGSLCompileError("range step must be an integer "
                                       "constant", node)
            step = sign * step_node.value
        if step == 0:
            raise WGSLCompileError("range step cannot be zero", node)

        loop_t = _concrete(_unify(start_t, stop_t, node))
        if loop_t not in ("i32", "u32"):
            raise WGSLCompileError("range bounds must be integers", node)
        if step < 0 and loop_t == "u32":
            raise WGSLCompileError("negative range step requires signed (i32) "
                                   "bounds", node)

        name = node.target.id
        cmp_op = "<" if step > 0 else ">"
        if step == 1:
            update = f"{name}++"
        elif step == -1:
            update = f"{name}--"
        else:
            update = f"{name} += {step}"

        # The loop variable lives in its own scope so sequential loops can
        # reuse the same name, matching WGSL's for-header scoping.
        self.scopes.append(set())
        self._declare(name, loop_t, node)
        self._line(f"for (var {name}: {loop_t} = {start_code}; "
                   f"{name} {cmp_op} {self._strip_parens(stop_code)}; "
                   f"{update}) {{")
        self._emit_block(node.body)
        self._line("}")
        for declared in self.scopes.pop():
            del self.locals[declared]

    def _stmt_expr(self, node: ast.Expr) -> None:
        value = node.value
        # Bare string statements become comments (like the docstring).
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            for line in value.value.strip().splitlines():
                self._line(f"// {line.strip()}")
            return
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            if value.func.id == "barrier":
                self._line("workgroupBarrier();")
                return
            if value.func.id == "storage_barrier":
                self._line("storageBarrier();")
                return
        raise WGSLCompileError(
            "expression statements have no effect in WGSL (only barrier() / "
            "storage_barrier() are allowed)", node)

    # -- expressions ----------------------------------------------------------

    def _expr(self, node: ast.expr) -> tuple[str, str]:
        """Compile an expression; returns (wgsl_code, type)."""
        if isinstance(node, ast.Constant):
            return self._constant(node)
        if isinstance(node, ast.Name):
            return self._name(node)
        if isinstance(node, ast.Attribute):
            return self._attribute(node)
        if isinstance(node, ast.BinOp):
            return self._binop(node)
        if isinstance(node, ast.UnaryOp):
            return self._unaryop(node)
        if isinstance(node, ast.Compare):
            return self._compare(node)
        if isinstance(node, ast.BoolOp):
            return self._boolop(node)
        if isinstance(node, ast.IfExp):
            return self._ifexp(node)
        if isinstance(node, ast.Subscript):
            return self._subscript(node)
        if isinstance(node, ast.Call):
            return self._call(node)
        raise WGSLCompileError(
            f"unsupported expression: {type(node).__name__}", node)

    def _constant(self, node: ast.Constant) -> tuple[str, str]:
        v = node.value
        if isinstance(v, bool):
            return ("true" if v else "false"), "bool"
        if isinstance(v, int):
            if not -2**31 <= v < 2**32:
                raise WGSLCompileError(
                    f"integer literal {v} does not fit in 32 bits", node)
            return str(v), "abstract_int"
        if isinstance(v, float):
            if v != v or v in (float("inf"), float("-inf")):
                raise WGSLCompileError("nan/inf literals are not supported",
                                       node)
            return repr(v), "abstract_float"
        raise WGSLCompileError(
            f"unsupported literal: {v!r} (only numbers and booleans exist in "
            f"WGSL)", node)

    def _name(self, node: ast.Name) -> tuple[str, str]:
        name = node.id
        if name in self.locals:
            return name, self.locals[name]
        if name in self.scalars:
            return f"params.{name}", self.scalars[name]
        if name in self.buffers:
            raise WGSLCompileError(
                f"buffer '{name}' must be indexed, e.g. {name}[i]", node)
        raise WGSLCompileError(f"undefined variable '{name}'", node)

    def _attribute(self, node: ast.Attribute) -> tuple[str, str]:
        if isinstance(node.value, ast.Name) and node.value.id == "math" \
                and node.attr in _MATH_CONSTANTS:
            return _MATH_CONSTANTS[node.attr], "abstract_float"
        raise WGSLCompileError(
            f"unsupported attribute access: only math.pi / math.e / math.tau "
            f"and math.<function>() are available", node)

    def _binop_type(self, op_type: type, lt: str, rt: str,
                    node: ast.AST) -> str:
        """Type-check a binary operation and return its result type."""
        for t in (lt, rt):
            if t not in _NUMERIC_TYPES:
                raise WGSLCompileError(
                    f"arithmetic on {_pretty(t)} is not supported", node)
        if op_type in (ast.BitAnd, ast.BitOr, ast.BitXor):
            result = _unify(lt, rt, node)
            if result not in _INT_TYPES:
                raise WGSLCompileError("bitwise operators require integer "
                                       "operands", node)
            return result
        if op_type in (ast.LShift, ast.RShift):
            if lt not in _INT_TYPES:
                raise WGSLCompileError("shift requires an integer left "
                                       "operand", node)
            if rt not in ("u32", "abstract_int"):
                raise WGSLCompileError(
                    "WGSL shift amounts must be u32; cast with u32(...)", node)
            return lt
        result = _unify(lt, rt, node)
        if op_type is ast.Div and result in _INT_TYPES:
            raise WGSLCompileError(
                "'/' on integers: use '//' for integer division or cast an "
                "operand with f32() for float division", node)
        return result

    def _binop(self, node: ast.BinOp) -> tuple[str, str]:
        left_code, lt = self._expr(node.left)
        right_code, rt = self._expr(node.right)
        op_type = type(node.op)

        if op_type is ast.Pow:
            result = _unify(lt, rt, node)
            if result in _INT_TYPES:
                raise WGSLCompileError(
                    "'**' compiles to WGSL pow(), which is float-only; cast "
                    "operands with f32()", node)
            return f"pow({self._strip_parens(left_code)}, " \
                   f"{self._strip_parens(right_code)})", "f32"

        if op_type is ast.FloorDiv:
            result = _unify(lt, rt, node)
            if result not in _NUMERIC_TYPES:
                raise WGSLCompileError("'//' requires numeric operands", node)
            if result in _INT_TYPES:
                # WGSL integer '/' truncates toward zero (Python floors for
                # negatives; documented divergence).
                return f"({left_code} / {right_code})", result
            return f"floor({self._strip_parens(left_code)} / " \
                   f"{right_code})", _concrete(result)

        if op_type not in _BIN_OPS:
            raise WGSLCompileError(
                f"unsupported operator: {op_type.__name__}", node)
        result = self._binop_type(op_type, lt, rt, node)
        return f"({left_code} {_BIN_OPS[op_type]} {right_code})", result

    def _unaryop(self, node: ast.UnaryOp) -> tuple[str, str]:
        code, t = self._expr(node.operand)
        if isinstance(node.op, ast.USub):
            if t == "u32":
                raise WGSLCompileError("cannot negate a u32 value", node)
            if t not in _NUMERIC_TYPES:
                raise WGSLCompileError(f"cannot negate {_pretty(t)}", node)
            return f"(-{code})", t
        if isinstance(node.op, ast.UAdd):
            return code, t
        if isinstance(node.op, ast.Not):
            if t != "bool":
                raise WGSLCompileError("'not' requires a bool operand", node)
            return f"(!{code})", "bool"
        if isinstance(node.op, ast.Invert):
            if t not in _INT_TYPES:
                raise WGSLCompileError("'~' requires an integer operand", node)
            return f"(~{code})", t
        raise WGSLCompileError("unsupported unary operator", node)

    def _compare(self, node: ast.Compare) -> tuple[str, str]:
        if len(node.ops) != 1:
            raise WGSLCompileError(
                "chained comparisons (a < b < c) are not supported; split "
                "them with 'and'", node)
        op_type = type(node.ops[0])
        if op_type not in _CMP_OPS:
            raise WGSLCompileError(
                f"unsupported comparison: {op_type.__name__}", node)
        left_code, lt = self._expr(node.left)
        right_code, rt = self._expr(node.comparators[0])
        operand_t = _unify(lt, rt, node)
        if op_type not in (ast.Eq, ast.NotEq) and operand_t not in \
                _NUMERIC_TYPES:
            raise WGSLCompileError("ordering comparisons require numeric "
                                   "operands", node)
        return f"({left_code} {_CMP_OPS[op_type]} {right_code})", "bool"

    def _boolop(self, node: ast.BoolOp) -> tuple[str, str]:
        op = "&&" if isinstance(node.op, ast.And) else "||"
        parts = []
        for value in node.values:
            code, t = self._expr(value)
            if t != "bool":
                raise WGSLCompileError(
                    f"'{'and' if op == '&&' else 'or'}' requires bool "
                    f"operands, got {_pretty(t)}", node)
            parts.append(code)
        return f"({f' {op} '.join(parts)})", "bool"

    def _ifexp(self, node: ast.IfExp) -> tuple[str, str]:
        cond = self._bool_expr(node.test, "conditional expression test")
        then_code, then_t = self._expr(node.body)
        else_code, else_t = self._expr(node.orelse)
        result = _unify(then_t, else_t, node)
        # WGSL select(false_value, true_value, condition)
        return (f"select({self._strip_parens(else_code)}, "
                f"{self._strip_parens(then_code)}, {cond})", result)

    def _subscript(self, node: ast.Subscript) -> tuple[str, str]:
        if not (isinstance(node.value, ast.Name)
                and node.value.id in self.buffers):
            raise WGSLCompileError(
                "only Array kernel parameters can be indexed", node)
        buf = self.buffers[node.value.id]
        index_code, index_t = self._expr(node.slice)
        if index_t not in _INT_TYPES:
            raise WGSLCompileError(
                f"array index must be an integer, got {_pretty(index_t)}",
                node)
        return f"{buf.name}[{self._strip_parens(index_code)}]", \
            buf.element_type

    def _call(self, node: ast.Call) -> tuple[str, str]:
        if node.keywords:
            raise WGSLCompileError("keyword arguments are not supported", node)

        # math.sqrt(x) is the same as sqrt(x)
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) \
                and func.value.id == "math":
            fname = func.attr
        elif isinstance(func, ast.Name):
            fname = func.id
        else:
            raise WGSLCompileError("unsupported function call", node)

        if fname in _ID_BUILTINS:
            self._require_args(node, fname, 0)
            var, _ = _ID_BUILTINS[fname]
            self.used_id_builtins.add(var)
            return f"{var}.x", "u32"

        if fname == "array_length":
            self._require_args(node, fname, 1)
            arg = node.args[0]
            if not (isinstance(arg, ast.Name) and arg.id in self.buffers):
                raise WGSLCompileError(
                    "array_length() takes an Array kernel parameter", node)
            return f"arrayLength(&{arg.id})", "u32"

        if fname in _CASTS:
            self._require_args(node, fname, 1)
            code, t = self._expr(node.args[0])
            if t not in _NUMERIC_TYPES and t != "bool":
                raise WGSLCompileError(f"cannot cast {_pretty(t)}", node)
            target = _CASTS[fname]
            return f"{target}({self._strip_parens(code)})", target

        for table, argc, float_only in (
            (_FLOAT_FUNCS_1, 1, True), (_ANY_FUNCS_1, 1, False),
            (_FLOAT_FUNCS_2, 2, True), (_ANY_FUNCS_2, 2, False),
            (_FLOAT_FUNCS_3, 3, True), (_ANY_FUNCS_3, 3, False),
        ):
            if fname in table:
                self._require_args(node, fname, argc)
                codes, result_t = [], "abstract_int"
                for arg in node.args:
                    code, t = self._expr(arg)
                    codes.append(self._strip_parens(code))
                    result_t = _unify(result_t, t, node)
                if float_only:
                    if result_t in ("i32", "u32"):
                        raise WGSLCompileError(
                            f"{fname}() is float-only in WGSL; cast arguments "
                            f"with f32()", node)
                    result_t = "f32"
                return f"{fname}({', '.join(codes)})", _concrete(result_t)

        if fname in ("barrier", "storage_barrier"):
            raise WGSLCompileError(
                f"{fname}() is a statement, not an expression", node)
        raise WGSLCompileError(
            f"unknown function '{fname}' (user-defined function calls are "
            f"not supported; inline the code)", node)

    @staticmethod
    def _require_args(node: ast.Call, fname: str, count: int) -> None:
        if len(node.args) != count:
            raise WGSLCompileError(
                f"{fname}() takes exactly {count} argument"
                f"{'s' if count != 1 else ''}, got {len(node.args)}", node)