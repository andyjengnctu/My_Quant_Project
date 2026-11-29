"""Static exception-flow checks for observable error handling.

This follows local error aliases and helper delegation; a discarded exception
or a formatter whose return value is ignored is not an error receipt.
"""
from __future__ import annotations

import ast
from pathlib import Path

from .meta_contracts import _load_project_module_index
from .source_index import read_source_ast, read_source_exception_handlers


def _nodes(statements):
    for statement in statements:
        yield statement
        if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            yield from _nodes(ast.iter_child_nodes(statement))


def _uses_error(node, aliases):
    return node is not None and any(
        isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load) and child.id in aliases
        for child in _nodes([node])
    )


def _callee_name(call):
    return call.func.id if isinstance(call.func, ast.Name) else (
        call.func.attr if isinstance(call.func, ast.Attribute) else "")


def _source_context(tree, path, contexts):
    cached = contexts.get(path)
    if cached is not None and cached["tree"] is tree:
        return cached
    definitions, bases, parents = {}, set(), {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            definitions.setdefault(node.name, node)
        if isinstance(node, ast.ClassDef):
            bases.update(base.id for base in node.bases if isinstance(base, ast.Name))
        parents.update((child, node) for child in ast.iter_child_nodes(node))
    cached = {"tree": tree, "definitions": definitions, "bases": bases,
              "parents": parents, "helper_sinks": {}}
    contexts[path] = cached
    return cached


def _helper_definition(call, tree, path, project_root, contexts):
    name = _callee_name(call)
    # Resolve actual source rather than blessing a helper merely for having
    # 'trace', 'warn' or 'error' in its name.
    context = _source_context(tree, path, contexts)
    definition = context["definitions"].get(name)
    if definition is not None:
        return definition, tree, path
    inherited_bases = context["bases"]
    if isinstance(call.func, (ast.Name, ast.Attribute)):
        for statement in tree.body:
            if not isinstance(statement, ast.ImportFrom) or statement.level or not statement.module:
                continue
            for alias in statement.names:
                binding = alias.asname or alias.name
                inherited = isinstance(call.func, ast.Attribute) and binding in inherited_bases
                if binding != name and not inherited:
                    continue
                target = project_root.joinpath(*statement.module.split(".")).with_suffix(".py")
                if target.is_file():
                    imported_context = contexts.get(target)
                    imported = imported_context["tree"] if imported_context is not None else read_source_ast(target, retain=False)
                    _source_context(imported, target, contexts)
                    for definition in imported.body:
                        if isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)) and definition.name == alias.name:
                            return definition, imported, target
                        if inherited and isinstance(definition, ast.ClassDef) and definition.name == alias.name:
                            for method in definition.body:
                                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and method.name == name:
                                    return method, imported, target
    return None


def _local_containers(scope):
    """Locally allocated containers are not receipts until their error escapes."""
    if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return {}
    names = {}
    for node in _nodes(scope.body):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        value = node.value
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if isinstance(value, ast.Name) and value.id in names:
            names.update((target.id, names[value.id]) for target in targets if isinstance(target, ast.Name))
            continue
        if not (isinstance(value, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp))
                or isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                and value.func.id in {"list", "dict", "set"}):
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                names[target.id] = target.id
    for node in _nodes(scope.body):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                names.pop(name, None)
    return names


def _container_aliases(node, containers):
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    if isinstance(node, ast.Name) and node.id in containers:
        root = containers[node.id]
        return {name for name, owner in containers.items() if owner == root}
    return set()


def _has_sink(statements, aliases, *, tree, path, project_root, contexts, returned=True, module_scope=False, local_containers=frozenset(), seen=frozenset()):
    aliases = set(aliases)
    global_names = {name for node in _nodes(statements) if isinstance(node, ast.Global) for name in node.names}
    # These are output/structured-result operations, not exception exemptions.
    # Local helpers with the same spelling are resolved before this protocol.
    output_methods = {"debug", "info", "warning", "warn", "error", "exception", "critical", "log",
                      "write", "writelines", "showerror", "showwarning", "configure", "set",
                      "put", "send", "append", "extend", "insert", "after"}
    result_writers = {"add_check", "add_fail_result", "check", "check_true"}

    for node in _nodes(statements):
        if isinstance(node, ast.Raise):
            return True
        if isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom)):
            if returned and _uses_error(node.value, aliases):
                return True
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if _uses_error(node.value, aliases):
                for target in targets:
                    if isinstance(target, (ast.Attribute, ast.Subscript)):
                        container_names = _container_aliases(target, local_containers)
                        if container_names:
                            aliases.update(container_names)
                            continue
                        return True
                    for name in _nodes([target]):
                        if isinstance(name, ast.Name) and name.id != "_":
                            if name.id in global_names or module_scope:
                                return True
                            aliases.add(name.id)
            else:
                for target in targets:
                    if isinstance(target, ast.Name):
                        aliases.discard(target.id)
        if not isinstance(node, ast.Call):
            continue
        carries_error = any(_uses_error(arg, aliases) for arg in node.args) or any(
            _uses_error(keyword.value, aliases) for keyword in node.keywords)
        name = _callee_name(node)
        container_names = (_container_aliases(node.func.value, local_containers)
                           if isinstance(node.func, ast.Attribute) else set())
        if name == "clear" and container_names:
            aliases.difference_update(container_names)
            continue
        implicit_trace = isinstance(node.func, ast.Attribute) and (
            name == "exception" or (name in output_methods and any(
                keyword.arg == "exc_info" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
                for keyword in node.keywords)))
        if not carries_error and not implicit_trace:
            continue
        if (carries_error and container_names
                and name in {"append", "extend", "insert", "add", "update", "setdefault"}):
            aliases.update(container_names)
            continue
        helper = _helper_definition(node, tree, path, project_root, contexts)
        if helper is not None:
            definition, helper_tree, helper_path = helper
            key = (helper_path, definition.lineno)
            if key in seen:
                continue
            arguments = [*definition.args.posonlyargs, *definition.args.args]
            if isinstance(node.func, ast.Attribute) and arguments and arguments[0].arg in {"self", "cls"}:
                arguments = arguments[1:]
            parameters = {parameter.arg for parameter, value in zip(arguments, node.args) if _uses_error(value, aliases)}
            parameters.update(keyword.arg for keyword in node.keywords if keyword.arg and _uses_error(keyword.value, aliases))
            sinks = _source_context(helper_tree, helper_path, contexts)["helper_sinks"]
            sink_key = (definition.lineno, frozenset(parameters))
            if sink_key not in sinks:
                sinks[sink_key] = _has_sink(definition.body, parameters, tree=helper_tree, path=helper_path,
                    project_root=project_root, contexts=contexts, returned=False,
                    local_containers=_local_containers(definition), seen=seen | {key})
            if sinks[sink_key]:
                return True
        elif implicit_trace or (carries_error and (
            isinstance(node.func, ast.Attribute) and name in output_methods
            or isinstance(node.func, ast.Name) and name in {"print", "setattr", *result_writers}
        )):
            return True
    return False


def has_exception_trace(handler: ast.ExceptHandler, *, tree: ast.AST, path: Path, project_root: Path, contexts=None) -> bool:
    # Context reuse is confined to one source scan; later invocations always
    # re-read bytes through source_index, including mutable test fixtures.
    contexts = {} if contexts is None else contexts
    parents = _source_context(tree, path, contexts)["parents"]
    statements = list(handler.body)
    node = handler
    module_scope = False
    local_containers = set()
    # An error can be handed off after the except block (for example a GUI
    # worker puts its result/error tuple on a queue). Follow that continuation.
    while node in parents:
        parent = parents[node]
        if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
            module_scope = isinstance(parent, ast.Module)
            local_containers = _local_containers(parent)
            statements.extend(item for item in parent.body if item.lineno > node.end_lineno)
            statements.extend(item for item in parent.body if isinstance(item, ast.Global))
            break
        if isinstance(parent, ast.Try) and node in parent.handlers:
            statements.extend(parent.finalbody)
        elif isinstance(parent, (ast.For, ast.AsyncFor, ast.While, ast.If, ast.With, ast.AsyncWith, ast.Try)):
            for field in ("body", "orelse", "finalbody"):
                siblings = getattr(parent, field, ())
                if node in siblings:
                    statements.extend(siblings[siblings.index(node) + 1:])
        node = parent
    aliases = {handler.name} if handler.name else set()
    return _has_sink(statements, aliases, tree=tree, path=path, project_root=project_root,
                     contexts=contexts, module_scope=module_scope, local_containers=local_containers)


def _exception_type_names(node):
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        return [node.attr]
    if isinstance(node, ast.Tuple):
        return [name for element in node.elts for name in _exception_type_names(element)]
    return []


def scan_exception_handlers(*, project_root: Path, paths=None, accepted_names=None, pass_only=False, exempt_synthetic=False):
    """Scan the canonical project inventory, or an explicit guard-specific subset.

    Formal validators and isolated source probes share this owner without
    importing one another. Error-flow semantics remain in has_exception_trace.
    """
    if paths is None:
        paths = _load_project_module_index(project_root).values()
    syntax_errors, failures, scanned = [], [], []
    trace_contexts = {}
    for path in paths:
        rel = path.relative_to(project_root).as_posix()
        if exempt_synthetic and rel.startswith("tools/validate/synthetic_"):
            continue
        scanned.append(rel)
        try:
            exception_handlers = read_source_exception_handlers(path)
        except SyntaxError as exc:
            syntax_errors.append(f"{rel}:{exc.lineno}: {exc.msg}")
            continue
        tree, full_handlers = None, {}
        for node in exception_handlers:
            if node.type is None:
                continue
            names = set(_exception_type_names(node.type))
            if not names or (accepted_names is not None and not names.intersection(accepted_names)):
                continue
            if pass_only:
                if len(node.body) != 1 or not isinstance(node.body[0], ast.Pass):
                    continue
                if names <= {"FileNotFoundError", "ImportError", "ModuleNotFoundError", "TclError"}:
                    continue
                failures.append(f"{rel}:{node.lineno}: pass-only specific exception handler must trace, re-raise, or use an allowed control-flow exception")
                continue
            if any(isinstance(statement, ast.Raise) for statement in node.body):
                continue
            # Compact handlers and full AST nodes are separate objects. Resolve
            # the full node to follow statements after the handler as well.
            if tree is None:
                tree = read_source_ast(path, retain=False)
                full_handlers = {child.lineno: child for child in ast.walk(tree) if isinstance(child, ast.ExceptHandler)}
            handler = full_handlers[node.lineno]
            if not has_exception_trace(handler, tree=tree, path=path, project_root=project_root, contexts=trace_contexts):
                failures.append(f"{rel}:{node.lineno}: exception fallback must re-raise, log, or carry the error to an observable result")
    return syntax_errors, failures, scanned
