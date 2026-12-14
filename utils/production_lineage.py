import ast
from functools import lru_cache
import json
import os
from pathlib import Path


CHANGED_FUNCTIONS = {
    "utils/production_plan.py": {"locked", "wait_locked", "prepare_chunks", "validate_chunk", "validate_scored_row"},
    "scripts/production.py": {"load_manifest", "call", "run_chunk", "run_stages", "allocation_deadline"},
}
ADDED_MODULES = {"utils/production_locks.py", "utils/production_lineage.py"}


def protected_ast(path, allowed):
    tree = ast.parse(Path(path).read_text())
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in allowed:
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        nodes.append(ast.dump(node, include_attributes=False))
    return nodes


def verify_operational_sources(base_root, current_root, base, current):
    from utils.production_plan import file_hash
    base_root, current_root = Path(base_root), Path(current_root)
    if not set(base) <= set(current) or set(current) - set(base) != ADDED_MODULES:
        raise RuntimeError("Operational repair added or removed an unapproved source module")
    for name, sha in base.items():
        if Path(name).is_absolute() or ".." in Path(name).parts or file_hash(base_root / name) != sha:
            raise RuntimeError("Original source record differs from the frozen repository")
    for name, sha in current.items():
        if Path(name).is_absolute() or ".." in Path(name).parts or file_hash(current_root / name) != sha:
            raise RuntimeError("Executed source differs from the repair record")
    changed = {name for name in base if base[name] != current[name]}
    if not changed or not changed <= set(CHANGED_FUNCTIONS):
        raise RuntimeError("Resume changes scientific source outside the operational repair")
    for name in changed:
        before = ast.parse((base_root / name).read_text())
        after = ast.parse((current_root / name).read_text())
        old_imports = {ast.dump(n, include_attributes=False) for n in before.body if isinstance(n, (ast.Import, ast.ImportFrom))}
        new_imports = {ast.dump(n, include_attributes=False) for n in after.body if isinstance(n, (ast.Import, ast.ImportFrom))}
        if not old_imports <= new_imports:
            raise RuntimeError("Operational repair removed or changed a source import")
        additions = [n for n in after.body if isinstance(n, (ast.Import, ast.ImportFrom))
                     and ast.dump(n, include_attributes=False) not in old_imports]
        if any(not isinstance(n, ast.ImportFrom) or n.module not in
               {"utils.production_locks", "utils.production_lineage"} for n in additions):
            raise RuntimeError("Operational repair added an unapproved source import")
        if protected_ast(base_root / name, CHANGED_FUNCTIONS[name]) != protected_ast(current_root / name, CHANGED_FUNCTIONS[name]):
            raise RuntimeError("Operational repair changed a protected scientific function or constant")


@lru_cache(maxsize=4)
def _read_lineage(path, sha):
    from utils.production_plan import code_hashes, digest, file_hash
    path = Path(path)
    if file_hash(path) != sha:
        raise RuntimeError("Resume lineage changed")
    record = json.loads(path.read_text())
    if record.get("protocol") != "operational_lock_repair_v1" or record.get("new_generation") is not False:
        raise RuntimeError("Unknown resume authorization")
    current = code_hashes()
    if current != record["current_sources"] or digest(current) != record["current_sha256"] or digest(record["base_sources"]) != record["base_sha256"]:
        raise RuntimeError("Resume source lineage hashes differ")
    current_root = Path(__file__).resolve().parents[1]
    if path.parent != current_root.parent:
        raise RuntimeError("Resume lineage must belong to this isolated continuation")
    base_root = current_root.parent.parent / "repo"
    verify_operational_sources(base_root, current_root, record["base_sources"], current)
    return record


def source_lineage():
    from utils.production_plan import file_hash
    path = os.environ.get("PRODUCTION_RESUME_LINEAGE")
    if path is None:
        return None
    expected = os.environ.get("PRODUCTION_RESUME_LINEAGE_SHA256")
    if not expected or file_hash(path) != expected:
        raise RuntimeError("An exact reviewed resume lineage hash is required")
    return _read_lineage(path, expected)


def code_matches(expected, actual):
    if expected == actual:
        return True
    record = source_lineage()
    return bool(record and expected in (record["base_sha256"], record["current_sha256"])
                and actual in (record["base_sha256"], record["current_sha256"]))
