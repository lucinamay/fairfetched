# The skill is part of the public surface

`~/.claude/skills/fairfetched/SKILL.md` is how coding agents in every other project learn this
package's API. It lives outside this repo, so a rename here breaks it silently, in a session
that has no reason to suspect the skill rather than its own code.

Any change that moves, renames or deletes a module, a public function or a parameter updates
the skill in the same change. `tests/test_skill_doc.py` enforces the mechanical part: every
`fairfetched/.../*.py` path and every `from fairfetched ... import ...` line the skill names
must resolve. It skips where the skill is not installed, so CI stays green. Refer to a module
that no longer exists in dotted form (`fairfetched.get._capricho`), never as a file path, so
historical notes do not trip the test.

The test cannot see prose. When behaviour changes under an unchanged name, reread the
paragraphs around it — at 0.1.0a20261019 the skill still showed `flag(db.view.bioactivity,
db.lfs, ...)` and imported `aggregate` from `fairfetched.get._capricho`, which never defined
one (`git log -S"def aggregate"` on that path is empty).

# Pending change note (temporary)

Remove this section once the change below has been reviewed, released and reflected in the fairfetched skill
(`~/.claude/skills/fairfetched/SKILL.md`); delete this file if nothing else is left in it.

## 2026-11-25: `from_local_cache` for PubChem caches that predate pinning (uncommitted, written from an ascembl session)

Problem: `_pubchem.ensure_snapshot` adopts an unpinned cache (no `raw/_manifest.json`) only while PubChem still serves
that date, because adoption checks upstream md5s. The cached PubChem BioAssay snapshot `20260929` predates pinning and
PubChem has moved on, so `PubchemBioassay.from_version("20260929")` raised "PubChem no longer serves snapshot" although
all four raw files are on disk.

Change:
- `fairfetched/get/_pubchem.py`: new `from_local_cache(version, raw_dir, *, urls, root_dir)`. It writes the
  pin from the local files' SHA256s with `upstream_verified: false`; idempotent (an already-pinned snapshot is left
  as-is and its paths returned); raises if a file is missing; never downloads. `ensure_snapshot` now writes
  `upstream_verified: true` on normal acquisition, and its "no longer serves" error names `from_local_cache` when the
  files are on disk but unpinned.
- `pubchem_bioassay.py`, `pubchem_compound.py`: module-level `from_local_cache` partials.
- `dataset.py`: `PubchemBioassay.from_local_cache(version)` and `PubchemCompound.from_local_cache(version)`
  classmethods: pin if unpinned, then `from_version`. New `_Base.upstream_verified` property reads
  `dir/raw/_manifest.json` → `bool | None` (`None` = committed-manifest sources or a pin predating the flag).
- `drugbank.py`: `register()` now writes `upstream_verified=False` (licensed bring-your-own bytes, never
  upstream-checked), so `Drugbank(...).upstream_verified` is `False` rather than `None` for new pins.
- `tests/test_pubchem.py::TestSnapshot`: `test_from_local_cache` (legacy cache refused with the hint, pinned,
  reopened offline, idempotent re-pin, missing files); `test_verified_lifecycle` asserts normal acquisition writes
  `upstream_verified: true`.

Decided (this session): name is `from_local_cache`; it is idempotent; DrugBank writes the flag too. README and the
skill (`~/.claude/skills/fairfetched/SKILL.md`) now document `from_local_cache` and `.upstream_verified`. Remove this
note once the change is reviewed and released. Pins written before this change lack the `upstream_verified` key.
