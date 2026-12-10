"""Select and compile replacement statements using the corpus's Python grammar."""
import ast
import hashlib
import json
import sys
import warnings
from collections import defaultdict

warnings.simplefilter("ignore", SyntaxWarning)
kinds = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return, ast.Raise,
         ast.Assert, ast.Import, ast.ImportFrom, ast.Expr)


def compiles(text):
    try:
        compile(text, "<held-out-source>", "exec", dont_inherit=True)
        return True
    except (SyntaxError, ValueError, OverflowError):
        return False


def select(name, text):
    if not compiles(text):
        return None
    lines = text.splitlines(keepends=True)
    statements = defaultdict(list)
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.stmt):
            statements[node.lineno].append(node)
    candidates = []
    for number, nodes in statements.items():
        first = nodes[0]
        if len(nodes) != 1 or not isinstance(first, kinds) or number != first.end_lineno:
            continue
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            continue
        line = lines[number - 1]
        indent = line[:len(line) - len(line.lstrip(" \t"))]
        if first.col_offset != len(indent.encode()) or ";" in line or not any(s.strip() for s in lines[:number-1]):
            continue
        key = hashlib.sha256(f"radial-line-v1/{name}/{number}".encode()).hexdigest()
        candidates.append((key, number, indent))
    if candidates:
        return min(candidates)
    return None


if __name__ == "__main__":
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use a CPython 3.12 interpreter")
    data = json.load(sys.stdin)
    if sys.argv[1] == "select":
        out = [select(name, text) for name, text in data]
    else:
        out = [compiles(text) for text in data]
    json.dump(out, sys.stdout)
