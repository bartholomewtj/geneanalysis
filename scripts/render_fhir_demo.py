"""Write docs/demo/pgx.fhir.json — the FHIR export of a synthetic result.

The 5,020-row demo export is too thin for PharmCAT to call any diplotype, so
its FHIR bundle would hold a report and no results. This exports the same
constructed AnalysisResult that `render_display_preview.py` renders (a called
CYP2C19 and ABCG2, a negative HLA-B*57:01 tag, eight refused genes), so the
bundle shows every rule the export applies. Not anyone's DNA.

    python scripts/render_fhir_demo.py

Validate it with the official HL7 FHIR Validator (Java; keep the jar outside
the repository):

    java -jar validator_cli.jar docs/demo/pgx.fhir.json -version 4.0.1 \
        -ig hl7.fhir.uv.genomics-reporting#3.0.0
"""

from __future__ import annotations

from pathlib import Path

from render_display_preview import result

from gene_analyser import fhir

OUT = Path(__file__).resolve().parent.parent / "docs" / "demo" / fhir.FILENAME


def render() -> str:
    return fhir.render(result())


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(), encoding="utf-8", newline="\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
