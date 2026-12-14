"""Trace dataset preprocessing into train/test and cross-validation splits."""

import ast
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

from .evidence import Evidence, Finding
from .operations import (
    AUGMENTATION, AUGMENTATION_TRANSFORMS, AUGMENTERS, CROSS_VALIDATORS, ESTIMATORS, IMPUTATION,
    NORMALIZATION, REDUCTIONS, SCALING_FUNCTIONS, SPLIT_NAMES, VALIDATION_FUNCTIONS, pools_samples,
)
from .source import read_source_units


@dataclass(frozen=True)
class _Source:
    path: Path
    cell: int | None
    text: str

    def evidence(self, node: ast.expr | ast.stmt) -> Evidence:
        return Evidence(node.lineno, self.cell, ast.get_source_segment(self.text, node) or "", self.path)


@dataclass(frozen=True)
class _Operation:
    rule: str
    evidence: Evidence
    call_path: tuple[Evidence, ...]


@dataclass(frozen=True)
class _Import:
    name: str


@dataclass(frozen=True)
class _Function:
    node: ast.FunctionDef | ast.AsyncFunctionDef
    source: _Source
    scope: dict[str, "_Value"] = field(compare=False, repr=False)


@dataclass(frozen=True)
class _Value:
    origins: frozenset[object] = frozenset()
    operations: tuple[_Operation, ...] = ()
    statistics: frozenset[object] = frozenset()
    symbol: str | _Import | _Function | None = None


def _merge_values(values: Iterable[_Value]) -> _Value:
    values = tuple(values)
    if not values:
        return _Value()
    symbol = values[0].symbol
    return _Value(
        frozenset().union(*(value.origins for value in values)),
        tuple(dict.fromkeys(operation for value in values for operation in value.operations)),
        frozenset().union(*(value.statistics for value in values)),
        symbol if all(value.symbol == symbol for value in values) else None,
    )


@dataclass
class _Frame:
    source: _Source
    names: dict[str, _Value] = field(default_factory=dict)
    fitted: dict[_Operation, frozenset[object]] = field(default_factory=dict)
    call_path: tuple[Evidence, ...] = ()
    active: tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...] = ()

    def branch(self) -> "_Frame":
        return replace(self, names=self.names.copy(), fitted=self.fitted.copy())

    def merge(self, branches: list["_Frame"]) -> None:
        names = dict.fromkeys(name for branch in branches for name in branch.names)
        fits: dict[_Operation, frozenset[object]] = {}
        for branch in branches:
            for operation, origins in branch.fitted.items():
                fits[operation] = fits.get(operation, frozenset()) | origins
        self.names.clear()
        self.names.update({
            name: _merge_values(branch.names.get(name, _Value()) for branch in branches)
            for name in names
        })
        self.fitted.clear()
        self.fitted.update(fits)


class _Analyzer:
    def __init__(self, repository_root: Path):
        self.root = repository_root
        self.modules: dict[Path, _Frame] = {}
        self.invoked: set[ast.FunctionDef | ast.AsyncFunctionDef] = set()
        self.findings: dict[Finding, None] = {}

    def module(self, path: Path) -> _Frame:
        key = path.resolve()
        if key in self.modules:
            return self.modules[key]
        frame = _Frame(_Source(path, None, ""))
        self.modules[key] = frame
        try:
            for cell, text in read_source_units(path):
                frame.source = _Source(path, cell, text)
                try:
                    tree = ast.parse(text, filename=str(path))
                except (SyntaxError, RecursionError):
                    frame.names.clear()
                    frame.fitted.clear()
                    continue
                self.block(tree.body, frame, [])
        except (OSError, ValueError, SyntaxError, RecursionError):
            pass
        return frame

    def imported_function(self, symbol: _Import, source: _Source) -> _Function | None:
        module, separator, name = symbol.name.rpartition(".")
        if not separator:
            return None
        bases = dict.fromkeys((self.root, self.root / "src", source.path.resolve().parent))
        for base in bases:
            directory = base.joinpath(*module.split("."))
            for entry in (directory.with_suffix(".py"), directory / "__init__.py"):
                try:
                    path = entry.resolve()
                except (OSError, RuntimeError):
                    continue
                if path.is_relative_to(self.root) and path.is_file():
                    value = self.module(path).names.get(name, _Value())
                    return value.symbol if isinstance(value.symbol, _Function) else None
        return None

    def imports(self, statement: ast.Import | ast.ImportFrom, frame: _Frame) -> None:
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                local_name = alias.asname or alias.name.split(".")[0]
                frame.names[local_name] = _Value(symbol=_Import(alias.name if alias.asname else local_name))
            return

        parts = []
        if statement.level:
            parent = frame.source.path.resolve().parent
            if not parent.is_relative_to(self.root):
                return
            package = parent.relative_to(self.root).parts
            ascend = statement.level - 1
            if ascend > len(package):
                return
            parts.extend(package[:len(package) - ascend])
        if statement.module:
            parts.append(statement.module)
        for alias in statement.names:
            if alias.name != "*":
                name = ".".join((*parts, alias.name))
                frame.names[alias.asname or alias.name] = _Value(symbol=_Import(name))

    def block(self, statements: list[ast.stmt], frame: _Frame, returns: list[_Value]) -> bool:
        """Trace statements and report whether execution can reach the end of the block."""
        for statement in statements:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                function = _Function(statement, frame.source, frame.names)
                frame.names[statement.name] = _Value(symbol=function)
            elif isinstance(statement, (ast.Import, ast.ImportFrom)):
                self.imports(statement, frame)
            elif isinstance(statement, ast.If):
                self.expression(statement.test, frame)
                paths = []
                for body in (statement.body, statement.orelse):
                    branch = frame.branch()
                    if self.block(body, branch, returns):
                        paths.append(branch)
                if not paths:
                    return False
                frame.merge(paths)
            elif isinstance(statement, (ast.For, ast.AsyncFor)):
                self.expression(statement.iter, frame)
                loop = frame.branch()
                self.bind(statement.target, _Value(), loop)
                paths = [frame.branch()]
                if self.block(statement.body, loop, returns):
                    paths.append(loop)
                frame.merge(paths)
                if not self.block(statement.orelse, frame, returns):
                    return False
            elif isinstance(statement, (ast.With, ast.AsyncWith)):
                for item in statement.items:
                    value = self.expression(item.context_expr, frame)
                    if item.optional_vars is not None:
                        self.bind(item.optional_vars, value, frame)
                if not self.block(statement.body, frame, returns):
                    return False
            elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
                if statement.value is not None:
                    value = self.expression(statement.value, frame, statement)
                    targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                    for target in targets:
                        self.bind(target, value, frame)
            elif isinstance(statement, ast.Expr):
                self.expression(statement.value, frame)
            elif isinstance(statement, ast.Return):
                returns.append(self.expression(statement.value, frame))
                return False
            elif isinstance(statement, (ast.Delete, ast.AugAssign)):
                changed = statement.targets if isinstance(statement, ast.Delete) else [statement.target]
                for target in changed:
                    self.bind(target, _Value(), frame)
            elif isinstance(statement, (ast.Raise, ast.Break, ast.Continue)):
                return False
        return True

    def bind(self, target: ast.expr, value: _Value, frame: _Frame) -> None:
        if isinstance(target, ast.Name):
            if not (value.origins or value.statistics or isinstance(value.symbol, (_Import, _Function))):
                value = replace(value, origins=frozenset({target}))
            frame.names[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            for entry in target.elts:
                self.bind(entry, value, frame)
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            if isinstance(target.slice, ast.Constant) and isinstance(target.slice.value, str):
                original = self.expression(target.value, frame)
                frame.names[target.value.id] = _merge_values((original, value))

    def expression(
        self, node: ast.expr | None, frame: _Frame, statement: ast.stmt | None = None,
    ) -> _Value:
        if isinstance(node, ast.Name):
            return frame.names.get(node.id, _Value(origins=frozenset({(frame.source.path, node.id)})))
        if isinstance(node, ast.Attribute):
            value = self.expression(node.value, frame)
            symbol = value.symbol
            if isinstance(symbol, _Import):
                symbol = _Import(f"{symbol.name}.{node.attr}")
            else:
                symbol = node.attr
            return replace(value, symbol=symbol)
        if isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                return self.expression(node.value, frame)
        if isinstance(node, ast.BinOp):
            left = self.expression(node.left, frame)
            right = self.expression(node.right, frame)
            value = _merge_values((left, right))
            if isinstance(node.op, (ast.Sub, ast.Div)) and left.origins & right.statistics:
                return self.transformed(value, NORMALIZATION, statement or node, frame)
            return value
        if isinstance(node, ast.IfExp):
            self.expression(node.test, frame)
            left, right = frame.branch(), frame.branch()
            value = _merge_values((
                self.expression(node.body, left, statement),
                self.expression(node.orelse, right, statement),
            ))
            frame.merge([left, right])
            return value
        if isinstance(node, ast.Call):
            return self.call(node, frame, statement)
        if isinstance(node, (ast.Await, ast.Starred)):
            return self.expression(node.value, frame, statement)
        return _Value()

    def transformed(
        self, value: _Value, rule: str, node: ast.expr | ast.stmt, frame: _Frame,
    ) -> _Value:
        if any(operation.rule == rule for operation in value.operations):
            return value
        operation = _Operation(rule, frame.source.evidence(node), frame.call_path)
        return replace(value, operations=(*value.operations, operation), symbol=None)

    def call(self, node: ast.Call, frame: _Frame, statement: ast.stmt | None) -> _Value:
        receiver = self.expression(node.func.value, frame) if isinstance(node.func, ast.Attribute) else _Value()
        if isinstance(node.func, ast.Attribute):
            symbol = receiver.symbol
            if isinstance(symbol, _Import):
                symbol = _Import(f"{symbol.name}.{node.func.attr}")
            else:
                symbol = node.func.attr
        else:
            symbol = self.expression(node.func, frame).symbol
            if symbol is None and isinstance(node.func, ast.Name):
                symbol = node.func.id

        args = [self.expression(argument, frame) for argument in node.args]
        kwargs = {kw.arg: self.expression(kw.value, frame) for kw in node.keywords if kw.arg is not None}
        data = args[0] if args else next(
            (kwargs[key] for key in ("X", "x", "data", "dataset") if key in kwargs), _Value(),
        )
        function = self.imported_function(symbol, frame.source) if isinstance(symbol, _Import) else symbol
        if isinstance(function, _Function):
            edge = frame.source.evidence(node)
            value = self.invoke(function, args, kwargs, frame, (*frame.call_path, edge))
            if function.node.name in AUGMENTERS and data.origins:
                return self.transformed(value, AUGMENTATION, statement or node, frame)
            return value

        name = symbol.name.rsplit(".", 1)[-1] if isinstance(symbol, _Import) else symbol
        receiver_name = receiver.symbol
        if name in SPLIT_NAMES or (name == "split" and receiver_name in CROSS_VALIDATORS):
            self.record_split(node, args or [data], frame)
            return _Value()
        if name in VALIDATION_FUNCTIONS:
            inputs = args[1:3] + [kwargs[key] for key in ("X", "y") if key in kwargs]
            self.record_split(node, inputs, frame)
            return _Value()

        site = statement or node
        estimator = ESTIMATORS.get(receiver_name) if isinstance(receiver_name, str) else None
        if name == "fit_transform":
            return self.transformed(data, estimator or "fit_transform_before_split", site, frame)
        if (
            name in SCALING_FUNCTIONS and isinstance(symbol, _Import)
            and symbol.name.startswith("sklearn.preprocessing.") and pools_samples(node, method=False)
        ):
            return self.transformed(data, NORMALIZATION, site, frame)
        if name == "fit" and estimator:
            operation = _Operation(estimator, frame.source.evidence(site), frame.call_path)
            frame.fitted[operation] = data.origins
            return receiver
        if name == "transform" and estimator:
            return data
        if name in AUGMENTERS or name == "fit_resample" or (
            name in AUGMENTATION_TRANSFORMS and isinstance(symbol, str) and data.origins
        ):
            return self.transformed(data, AUGMENTATION, site, frame)
        if name in REDUCTIONS and pools_samples(node, method=bool(receiver.origins)):
            sample = receiver if receiver.origins else data
            return _Value(statistics=sample.origins)
        if name == "fillna":
            replacement = args[0] if args else kwargs.get("value", _Value())
            if receiver.origins & replacement.statistics:
                value = self.transformed(receiver, IMPUTATION, site, frame)
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and any(
                    kw.arg == "inplace" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                    for kw in node.keywords
                ):
                    frame.names[node.func.value.id] = value
                return value
        if name in {"copy", "to_numpy"}:
            return receiver
        if name in {"cat", "concat", "concatenate", "hstack", "stack", "vstack"} and node.args:
            sequence = node.args[0]
            if isinstance(sequence, (ast.List, ast.Tuple)):
                return _merge_values(self.expression(item, frame) for item in sequence.elts)
        return _Value(origins=frozenset({node}), symbol=name)

    def invoke(
        self, function: _Function, args: list[_Value], kwargs: dict[str, _Value],
        caller: _Frame, call_path: tuple[Evidence, ...],
    ) -> _Value:
        node = function.node
        if node in caller.active or len(caller.active) >= 12:
            return _Value()
        self.invoked.add(node)
        names = function.scope.copy()
        positional = (*node.args.posonlyargs, *node.args.args)
        for index, argument in enumerate((*positional, *node.args.kwonlyargs)):
            default = kwargs.get(argument.arg, _Value(origins=frozenset({argument})))
            names[argument.arg] = args[index] if index < min(len(args), len(positional)) else default
        frame = _Frame(function.source, names, caller.fitted, call_path, (*caller.active, node))
        returns: list[_Value] = []
        self.block(node.body, frame, returns)
        return _merge_values(returns)

    def record_split(self, node: ast.Call, inputs: list[_Value], frame: _Frame) -> None:
        value = _merge_values(inputs)
        fitted = (operation for operation, origins in frame.fitted.items() if origins & value.origins)
        for operation in dict.fromkeys((*value.operations, *fitted)):
            call_path = tuple(dict.fromkeys((*operation.call_path, *frame.call_path)))
            finding = Finding(
                frame.source.path, operation.rule, operation.evidence, frame.source.evidence(node), call_path,
            )
            self.findings[finding] = None


def analyze_files(
    paths: Iterable[str | Path], *, repository_root: str | Path | None = None,
) -> list[Finding]:
    """Flag preprocessing that may have used held-out data."""
    analyzers: dict[Path, _Analyzer] = {}
    entry_modules = []
    for candidate in paths:
        path = Path(candidate)
        if path.suffix.lower() == ".sh":
            continue  # launch arguments are evidence for verification only
        root = Path(repository_root).resolve() if repository_root is not None else path.resolve().parent
        if root not in analyzers:
            analyzers[root] = _Analyzer(root)
        analyzer = analyzers[root]
        entry_modules.append((analyzer, analyzer.module(path)))

    for analyzer, frame in entry_modules:
        for value in frame.names.values():
            function = value.symbol
            if isinstance(function, _Function) and function.node not in analyzer.invoked:
                analyzer.invoke(function, [], {}, frame.branch(), ())

    return [finding for analyzer in analyzers.values() for finding in analyzer.findings]
