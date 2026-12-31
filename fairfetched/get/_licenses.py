"""Homepage and licence of each source, as read on its own pages. After rereading one,
update its ``last_checked``. Citations are in ``citations/<source>.bib``."""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class License:
    """What a source said about its licence on ``last_checked``; not legal advice.

    ``name``: SPDX id, or ``"unknown"`` if no standard licence was found: see
    ``statement``, read at ``statement_url``.
    """

    name: str
    statement: str
    statement_url: str
    last_checked: date

    @property
    def url(self) -> str | None:
        """The licence itself, as a persistent link for FAIR metadata."""
        return (
            None if self.name == "unknown" else f"https://spdx.org/licenses/{self.name}"
        )


SITES: dict[str, str] = {
    "adrecs": "https://www.bio-add.org/ADReCS/index.jsp",
    "adrecs_target": "https://www.bio-add.org/ADReCS-Target/",
    "chembl": "https://www.ebi.ac.uk/chembl/",
    "drugbank": "https://go.drugbank.com/",
    "gsrs": "https://gsrs.ncats.nih.gov/",
    "ncit": "https://evs.nci.nih.gov/ftp1/NCI_Thesaurus/",
    "papyrus": "https://zenodo.org/records/13987985",
    "pubchem_bioassay": "https://pubchem.ncbi.nlm.nih.gov/",
    "pubchem_compound": "https://pubchem.ncbi.nlm.nih.gov/",
    "sider": "https://sideeffects.embl.de/",
    "toxcast": "https://www.epa.gov/comptox-tools/exploring-toxcast-data",
}

_PUBCHEM = License(
    "unknown",
    "NCBI itself places no restrictions on the use or distribution of the data contained "
    "therein. However, some submitters of the original data may claim patent, copyright, "
    "or other intellectual property rights in all or a portion of the data they have "
    "submitted.",
    "https://ftp.ncbi.nlm.nih.gov/pubchem/README",
    date(2026, 12, 31),
)

LICENSES: dict[str, License] = {
    "adrecs": License(
        "unknown",
        "No licence stated on the homepage or download page.",
        "https://www.bio-add.org/ADReCS/download.jsp",
        date(2026, 12, 31),
    ),
    "adrecs_target": License(
        "CC-BY-NC-SA-4.0",
        "The data is free for academic use under the Creative Commons "
        "Attribution-Noncommercial-Share Alike 4.0 License.",
        "https://www.bio-add.org/ADReCS-Target/download.jsp",
        date(2026, 12, 31),
    ),
    # the same licence in every release folder but 22 and 24, which hold no LICENSE
    "chembl": License(
        "CC-BY-SA-3.0",
        "Creative Commons Attribution-ShareAlike 3.0 Unported",
        "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/LICENSE",
        date(2026, 12, 31),
    ),
    "drugbank": License(
        "CC-BY-NC-4.0",
        "These DrugBank datasets are released under a Creative Common's "
        "Attribution-NonCommercial 4.0 International License",
        "https://go.drugbank.com/releases/5-1-13",
        date(2026, 12, 31),
    ),
    "gsrs": License(
        "CC0-1.0",
        "Unless otherwise noted, the data provided by GSRS is public domain and made "
        "available with a Creative Commons CC0 1.0 Universal dedication.",
        "https://gsrs.ncats.nih.gov/licensing",
        date(2026, 12, 31),
    ),
    "ncit": License(
        "CC-BY-4.0",
        "The NCI Thesaurus™ is released under the Creative Commons Attribution 4.0 "
        "International license (CC BY 4.0).",
        "https://evs.nci.nih.gov/ftp1/NCI_Thesaurus/ThesaurusTermsofUse.htm",
        date(2026, 12, 31),
    ),
    # both versions; read from the DOI's DataCite record, Zenodo blocks scripts
    "papyrus": License(
        "CC-BY-SA-4.0",
        "Creative Commons Attribution Share Alike 4.0 International",
        "https://doi.org/10.5281/zenodo.13987985",
        date(2026, 12, 31),
    ),
    "pubchem_bioassay": _PUBCHEM,
    "pubchem_compound": _PUBCHEM,
    "sider": License(
        "CC-BY-SA-4.0",
        "Except as otherwise noted, this work is licensed under a Creative Commons "
        "Attribution-Share Alike 4.0 License.",
        "https://sideeffects.embl.de/",
        date(2026, 12, 31),
    ),
    # read from the DOI's DataCite record
    "toxcast": License(
        "CC0-1.0",
        "Creative Commons Zero v1.0 Universal",
        "https://doi.org/10.23645/epacomptox.6062623.v14",
        date(2026, 12, 31),
    ),
}
