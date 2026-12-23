"""Skill registry: self-contained, sandboxed plug-ins described by a `skill.json` manifest.

skills/<name>/
    skill.json   {"name", "description", "entry": "main.py", "parameters": {JSON schema},
                  "permissions": {"network": false}, "timeout": 10}
    main.py      def run(params: dict) -> JSON-serialisable
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .sandbox import Sandbox, SandboxPolicy, SandboxResult

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
TYPE_MAP = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
            "array": list, "object": dict}


@dataclass
class Skill:
    name: str
    description: str
    path: Path
    entry: str = "main.py"
    parameters: dict = field(default_factory=lambda: {"type": "object", "properties": {}})
    permissions: dict = field(default_factory=dict)
    timeout: int | None = None
    version: str = "0.1.0"

    def summary(self) -> dict:
        props = self.parameters.get("properties", {})
        return {"name": self.name, "description": self.description,
                "parameters": {k: v.get("type", "any") + (f" - {v['description']}" if v.get("description") else "")
                               for k, v in props.items()},
                "required": self.parameters.get("required", []),
                "network": bool(self.permissions.get("network"))}


def validate_params(schema: dict, params: dict) -> list[str]:
    """Small JSON-schema subset validator (required + top-level types + enum)."""
    errors = []
    props = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in params:
            errors.append(f"missing required parameter '{key}'")
    for key, value in params.items():
        spec = props.get(key)
        if spec is None:
            if schema.get("additionalProperties") is False:
                errors.append(f"unknown parameter '{key}'")
            continue
        expected = TYPE_MAP.get(spec.get("type"))
        wrong_type = expected is not None and not isinstance(value, expected)
        bool_as_number = spec.get("type") in ("integer", "number") and isinstance(value, bool)
        if wrong_type or bool_as_number:
            errors.append(f"parameter '{key}' should be {spec.get('type')}")
        if "enum" in spec and value not in spec["enum"]:
            errors.append(f"parameter '{key}' must be one of {spec['enum']}")
    return errors


class SkillRegistry:
    def __init__(self, skills_dir: Path, sandbox: Sandbox, default_policy: SandboxPolicy):
        self.skills_dir = Path(skills_dir)
        self.sandbox = sandbox
        self.default_policy = default_policy
        self.skills: dict[str, Skill] = {}
        self.errors: dict[str, str] = {}
        self.reload()

    def reload(self) -> None:
        self.skills.clear()
        self.errors.clear()
        for manifest in sorted(self.skills_dir.glob("*/skill.json")):
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                skill = Skill(path=manifest.parent, **{k: v for k, v in data.items()
                                                       if k in Skill.__dataclass_fields__ and k != "path"})
                if not NAME_RE.match(skill.name):
                    raise ValueError(f"invalid skill name {skill.name!r}")
                if not (skill.path / skill.entry).is_file():
                    raise FileNotFoundError(f"entry {skill.entry} not found")
                self.skills[skill.name] = skill
            except Exception as exc:
                self.errors[manifest.parent.name] = str(exc)

    def list(self) -> list[dict]:
        return [s.summary() for s in self.skills.values()]

    def run(self, name: str, params: dict | None = None) -> SandboxResult:
        params = params or {}
        skill = self.skills.get(name)
        if skill is None:
            return SandboxResult(ok=False, error=f"unknown skill '{name}'. Available: {sorted(self.skills)}")
        problems = validate_params(skill.parameters, params)
        if problems:
            return SandboxResult(ok=False, error="invalid parameters: " + "; ".join(problems))
        policy = SandboxPolicy(
            timeout=min(skill.timeout or self.default_policy.timeout, 120),
            memory_mb=self.default_policy.memory_mb,
            max_output=self.default_policy.max_output,
            network=bool(skill.permissions.get("network", False)),
        )
        return self.sandbox.run_skill_dir(skill.path, skill.entry, params, policy)

    def create(self, name: str, description: str, code: str, parameters: dict | None = None,
               overwrite: bool = False) -> Skill:
        """Author a new skill (used by the agent to extend itself). New skills never get network."""
        if not NAME_RE.match(name):
            raise ValueError("skill name must be snake_case, 2-41 chars, starting with a letter")
        folder = self.skills_dir / name
        if folder.exists() and not overwrite:
            raise FileExistsError(f"skill '{name}' already exists")
        compile(code, f"{name}/main.py", "exec")  # syntax check before writing anything
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "main.py").write_text(code, encoding="utf-8")
        manifest = {"name": name, "description": description, "entry": "main.py",
                    "parameters": parameters or {"type": "object", "properties": {}},
                    "permissions": {"network": False}, "timeout": 10, "version": "0.1.0"}
        (folder / "skill.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self.reload()
        return self.skills[name]
