"""
Which client may use which skill on which patient (design sections 5.1 and 9). Grants live on the server; a token's
scopes can only narrow them.

The server reads a grant file that already holds pseudonyms, so it never needs the pseudonym key (which would let it
compute the id of any source patient, research subjects included). An administrator builds the file from the
synthetic registry, which accepts `synth-` ids only:

    python -m agents.a2a.grants --registry <dir>/registry.json --client hospital-agent \\
        --patients synth-001,synth-002 --skills forecast --out grants.json --issuer-out issuer-patients.json

The command needs GLUCOPULSE_PSEUDONYM_KEY. It writes one client; edit the JSON to combine several.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from serving.healthcare.deid import pseudonymize
from serving.healthcare.synthetic import POPULATIONS, load_registry

PATIENT_ID = re.compile(r"gp-[0-9a-f]{24}")
SKILL_SCOPES = {"forecast": "forecast:run", "glucose-report": "report:request"}


@dataclass(frozen=True)
class Grant:
    patients: frozenset[str]
    skills: frozenset[str]


@dataclass(frozen=True)
class Grants:
    populations: dict[str, str]         # pseudonym -> population, synthetic patients only
    clients: dict[str, Grant]

    @classmethod
    def parse(cls, doc: object) -> "Grants":
        """Raises ValueError for anything unexpected: a half-understood grant file grants nothing."""
        if not isinstance(doc, dict) or set(doc) != {"patients", "clients"}:
            raise ValueError("grant file needs exactly 'patients' and 'clients'")
        patients, clients = doc["patients"], doc["clients"]
        if not isinstance(patients, dict) or not isinstance(clients, dict):
            raise ValueError("'patients' and 'clients' must be objects")
        for pid, population in patients.items():
            if not PATIENT_ID.fullmatch(pid) or population not in POPULATIONS:
                raise ValueError(f"bad patient entry {pid!r}")
        parsed = {}
        for client_id, grant in clients.items():
            if not client_id or not isinstance(grant, dict) or set(grant) != {"patients", "skills"}:
                raise ValueError(f"bad client entry {client_id!r}")
            if not set(grant["patients"]) <= set(patients):
                raise ValueError(f"{client_id!r} is granted a patient that is not listed")
            if not set(grant["skills"]) <= set(SKILL_SCOPES):
                raise ValueError(f"{client_id!r} is granted an unknown skill")
            parsed[client_id] = Grant(frozenset(grant["patients"]), frozenset(grant["skills"]))
        return cls(dict(patients), parsed)

    @classmethod
    def load(cls, path) -> "Grants":
        return cls.parse(json.loads(Path(path).read_text()))

    def allows_skill(self, client_id: str, scopes: frozenset[str], skill: str) -> bool:
        grant = self.clients.get(client_id)
        return bool(grant) and skill in grant.skills and SKILL_SCOPES[skill] in scopes

    def allows_patient(self, client_id: str, patient: str) -> bool:
        grant = self.clients.get(client_id)
        return bool(grant) and patient in grant.patients


def build_grants(registry_path, clients: dict[str, dict]) -> dict:
    """`clients`: {client id: {"patients": [synthetic source ids], "skills": [...]}}."""
    registry = load_registry(registry_path)
    patients, out = {}, {}
    for client_id, grant in clients.items():
        ids = []
        for source_id in grant["patients"]:
            pid = pseudonymize(source_id)
            if pid not in registry:
                raise ValueError(f"{source_id!r} is not in the synthetic registry")
            patients[pid] = registry[pid]
            ids.append(pid)
        out[client_id] = {"patients": ids, "skills": list(grant["skills"])}
    doc = {"patients": patients, "clients": out}
    Grants.parse(doc)
    return doc


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Build a grant file from the synthetic registry.")
    ap.add_argument("--registry", required=True)
    ap.add_argument("--client", required=True)
    ap.add_argument("--patients", required=True, help="comma-separated synthetic ids")
    ap.add_argument("--skills", required=True, help="comma-separated skills")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--issuer-out", type=Path, help="also write the token issuer's patient list")
    a = ap.parse_args(argv)
    doc = build_grants(a.registry, {a.client: {"patients": a.patients.split(","), "skills": a.skills.split(",")}})
    a.out.write_text(json.dumps(doc, indent=2) + "\n")
    if a.issuer_out:
        a.issuer_out.write_text(json.dumps({"patients": sorted(doc["patients"])}, indent=2) + "\n")
    print(f"granted {a.client} {len(doc['patients'])} patients: {a.out}")


if __name__ == "__main__":  # pragma: no cover
    main()
