from .executor import Executor

def cached_models(node):
    ex = Executor(node)
    cmd = "base=\"$HOME/.cache/huggingface/hub\"; [ -d \"$base\" ] || exit 0; find \"$base\" -maxdepth 1 -type d -name 'models--*' -printf '%f\\n' | sort"
    p = ex.command(cmd, timeout=20)
    out = []
    for line in p.stdout.splitlines():
        if line.startswith("models--"):
            ident = line[len("models--"):].replace("--", "/", 1)
            out.append({"id": ident, "node": node.name})
    return out
