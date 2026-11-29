"""Scan @kernel functions for the H1 pattern: a name assigned at kernel-root
scope that is STORED (Assign/AugAssign, non-subscript) inside a top-level
unserialized for-loop. Such stores hit the offload cross-task promotion's
launch-shared slot -> parallel tasks race (silent wrong values).
"""
import ast, sys, pathlib

roots = sys.argv[1:]
hits = []
scanned = 0
for root in roots:
    for p in pathlib.Path(root).rglob("*.py"):
        s = str(p)
        if "__pycache__" in s or "/test" in s or s.endswith("_test.py"):
            continue
        try:
            tree = ast.parse(p.read_text(errors="ignore"))
        except Exception:
            continue

        def top_loops(stmts):
            for st in stmts:
                if isinstance(st, ast.For):
                    yield st
                elif isinstance(st, ast.If):
                    yield from top_loops(st.body)

        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef):
                continue
            if not any("kernel" in ast.dump(d) for d in fn.decorator_list):
                continue
            scanned += 1
            body = fn.body
            loops = list(top_loops(body))
            if not loops:
                continue
            loop_objs = {id(l) for l in loops}
            root_names = {}
            for st in body:
                if id(st) in loop_objs:
                    break
                tgts = []
                if isinstance(st, ast.Assign):
                    tgts = st.targets
                elif isinstance(st, ast.AugAssign):
                    tgts = [st.target]
                for t in tgts:
                    if isinstance(t, ast.Name):
                        root_names[t.id] = getattr(st, "lineno", 0)
            if not root_names:
                continue
            for l in loops:
                for node in ast.walk(l):
                    tgts = []
                    if isinstance(node, ast.Assign):
                        tgts = node.targets
                    elif isinstance(node, ast.AugAssign):
                        tgts = [node.target]
                    for t in tgts:
                        if isinstance(t, ast.Name) and t.id in root_names:
                            hits.append((str(p).replace("/Users/mini0/Code/", ""), fn.name, t.id, root_names[t.id], getattr(l, "lineno", 0)))
print(f"kernels scanned: {scanned}")
if hits:
    print(f"H1-PATTERN HITS: {len(hits)}")
    for h in hits[:50]:
        print("  %s :: %s :: var '%s' root@%d store-in-for@%d" % h)
else:
    print("NO H1-pattern hits")
