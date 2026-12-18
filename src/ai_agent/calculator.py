import ast
import re

WORD_OPS = (
    (re.compile(r"\bmultiplied\s+by\b", re.IGNORECASE), "*"),
    (re.compile(r"\bdivided\s+by\b", re.IGNORECASE), "/"),
    (re.compile(r"\btimes\b", re.IGNORECASE), "*"),
    (re.compile(r"\bplus\b", re.IGNORECASE), "+"),
    (re.compile(r"\bminus\b", re.IGNORECASE), "-"),
)

EXPR_RE = re.compile(r"\d+(?:\.\d+)?(?:\s*[x×*+\-/]\s*\d+(?:\.\d+)?)+")

_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Mod: lambda a, b: a % b,
    ast.FloorDiv: lambda a, b: a // b,
}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return _BINOPS[type(node.op)](_eval_node(node.left),
                                      _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_node(node.operand)
    raise ValueError("unsupported expression")


def _format(value):
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return f"{value:g}"


def normalize(text):
    for pattern, symbol in WORD_OPS:
        text = pattern.sub(f" {symbol} ", text)
    return text.replace("×", "*")


def evaluate(text):
    """Return [(expression, result_string)] for arithmetic found in text."""
    normalized = normalize(text)
    results = []
    for raw in EXPR_RE.findall(normalized):
        compact = re.sub(r"\s+", "", raw).replace("x", "*")
        try:
            value = _eval_node(ast.parse(compact, mode="eval"))
        except (ValueError, SyntaxError, ZeroDivisionError):
            continue
        if isinstance(value, float) and value != value:
            continue
        results.append((re.sub(r"\s+", " ", raw.strip()), _format(value)))
    return results
