# V0 IR census: parse quadrants .ll stage dumps and classify statement kinds.
# Attribution mapping to make_adjoint.cpp generation sites is documented in
# V0_FINDINGS.md. Usage: python ir_census.py <dump.ll> [more.ll ...]
import re, sys, collections

TENSOR = re.compile(r"<\[Tensor \((\d+)\) (\w+)\]>")
SCALAR_PTR = re.compile(r"<\*(?!$)[^*]*\*?(f32|i32|u1|f16|u32)>")

def kind_of(line):
    line = line.strip()
    if not line or line.startswith("kernel") or line.startswith("}"):
        return None
    m = re.match(r"<\[Tensor \((\d+)\) (\w+)\]>", line)
    is_tensor = bool(m)
    tw = int(m.group(1)) if m else 0
    body = line.split("=", 1)[1] if "=" in line else line
    body = body.strip()
    if re.match(r"\$?\d+ : for in range", line) or "for in range" in line:
        return ("ctrl_for", 0)
    if "reversed for in range" in line:
        return ("ctrl_rev_for", 0)
    if "stack alloc" in body:
        return ("adstack_alloc", tw)
    if "stack push" in body:
        return ("adstack_push", tw)
    if "stack pop" in body:
        return ("adstack_pop", tw)
    if "stack load top adj" in body:
        return ("adstack_load_top_adj", tw)
    if "stack load top" in body:
        return ("adstack_load_top", tw)
    if "stack acc adj" in body:
        return ("adstack_acc_adj", tw)
    if "local store" in body:
        return ("local_store", tw)
    if "local load" in body:
        return ("local_load", tw)
    if "shift ptr" in body:
        return ("matrix_ptr_dyn", tw)
    if re.search(r"= \[", body):
        return ("matrix_init", tw)
    if "global load" in body:
        return ("global_load", tw)
    if "global store" in body:
        return ("global_store", tw)
    if "atomic add" in body:
        return ("atomic_add", tw)
    if "external_ptr" in body or "external ptr" in body:
        return ("ext_ptr", tw)
    if "argaddr" in body or "arg load" in body:
        return ("arg_load", tw)
    if "const " in body:
        return ("const", tw)
    m2 = re.match(r"(\w+) \$", body)
    if m2:
        return (f"op_{m2.group(1)}", tw)
    if body.startswith("loop "):
        return ("loop_index", tw)
    return ("other", tw)

def main(paths):
    total = collections.Counter()
    widths = collections.Counter()
    for p in paths:
        for line in open(p):
            k = kind_of(line)
            if k:
                total[k[0]] += 1
                widths[k] += 1
    print("== by kind ==")
    for k, c in total.most_common():
        print(f"{c:8d}  {k}")
    print("== by (kind,width) top 25 ==")
    for k, c in widths.most_common(25):
        print(f"{c:8d}  {k}")
    print(f"TOTAL {sum(total.values())}")

if __name__ == "__main__":
    main(sys.argv[1:])
