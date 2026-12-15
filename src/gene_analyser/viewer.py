"""Gate B local viewer — serves only HTML rendered from report.build_context.

Import rule: this module may import ONLY `results` and `report` (and their
transitives: `models`, `config`, `medications`, `categories`, `guidelines`,
`actionability`, `atomicio`). It never imports `cli` or any pipeline stage
(`clinvar`, `impute`, `prs`, `pgx`, `panel`, `haplogroups`, `lookup`, `gnomad`,
`vcfio`, `conform`, `ingest`).

Honesty rule: recommendations and partitioned context are produced solely by
`report.build_context`. The viewer never computes its own PRS filtering or
recommendation ranking.
"""

from __future__ import annotations

import os
import secrets
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import report, results
from .config import settings
from .models import AnalysisResult

LIMITED_ENV = "GENE_ANALYSER_LIMITED_EVIDENCE"
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _env_limited() -> bool:
    """Return the process-level layer-C opt-in from the environment only."""
    return os.environ.get(LIMITED_ENV, "").strip().casefold() in _TRUTHY


MEDICAL_DISCLAIMER_HTML = """<div class="disclaimer">
  <strong>This is not a medical test.</strong>
  This report is generated from consumer genotyping data for personal interest.
  It is not a clinical diagnostic, has not been validated against a clinical
  reference standard, and must not be used to make medical decisions. Genotyping
  arrays measure a small fraction of the genome, and imputed genotypes are
  statistical inferences rather than observations. Any finding that would change
  a health decision needs confirmation by an accredited clinical laboratory, and
  interpretation by a clinician or genetic counsellor.
</div>"""


def _render_error_page(message: str, status_code: int) -> str:
    """Render a minimal self-contained HTML error page containing the disclaimer."""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{status_code} — {message}</title>
<style>
  :root {{
    --bg: #ffffff; --fg: #1a1d21; --muted: #5c6570; --line: #e3e7ec;
    --panel: #f7f9fb; --accent: #2b6cb0;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #14171a; --fg: #e6e9ed; --muted: #9aa4b0; --line: #2a2f36;
      --panel: #1c2025; --accent: #7aa7d9;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 2rem 1.25rem; background: var(--bg); color: var(--fg);
    font: 16px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  main {{ max-width: 40rem; margin: 2rem auto; }}
  h1 {{ font-size: 1.5rem; margin: 0 0 1rem; }}
  p {{ margin: 0 0 1.5rem; }}
  .disclaimer {{
    background: var(--panel); border-left: 4px solid var(--accent);
    padding: .9rem 1.1rem; border-radius: 0 6px 6px 0; margin: 1.5rem 0;
    font-size: .9rem;
  }}
  .disclaimer strong {{ display: block; margin-bottom: .3rem; }}
</style>
</head>
<body>
<main>
  <h1>{status_code}</h1>
  <p>{message}</p>
  {MEDICAL_DISCLAIMER_HTML}
</main>
</body>
</html>"""


def _load(sample: str) -> AnalysisResult:
    """Default loader: loads results from the configured sample directory."""
    return results.load_result(settings.sample_dir(sample))


def create_app(
    sample: str,
    *,
    lan_token: str | None = None,
    loader: Callable[[str], AnalysisResult] | None = None,
    limited: bool | None = None,
) -> FastAPI:
    """Create the HTML-only viewer.

    ``limited`` is a process option; an explicit argument wins over the
    environment. URL parameters cannot enable it, and a LAN-token session
    forces it off because a shared-link recipient did not opt in.
    """
    load_fn = loader if loader is not None else _load
    limited = _env_limited() if limited is None else limited

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.token_consumed = False

    @app.middleware("http")
    async def token_gate_middleware(request: Request, call_next: Any) -> Any:
        if lan_token is not None:
            token = request.query_params.get("token") or request.headers.get(
                "x-viewer-token"
            )
            if not token or not secrets.compare_digest(token, lan_token):
                return HTMLResponse(
                    _render_error_page("Forbidden: valid token required", 403),
                    status_code=403,
                )
            if request.app.state.token_consumed:
                return HTMLResponse(
                    _render_error_page(
                        "Forbidden: one-shot token has already been consumed", 403
                    ),
                    status_code=403,
                )
            request.app.state.token_consumed = True
        return await call_next(request)

    @app.exception_handler(404)
    async def not_found_handler(request: Request, exc: Exception) -> HTMLResponse:
        return HTMLResponse(
            _render_error_page("Page not found", 404),
            status_code=404,
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> HTMLResponse:
        return HTMLResponse(
            _render_error_page(str(exc.detail), exc.status_code),
            status_code=exc.status_code,
        )

    @app.get("/", response_class=HTMLResponse)
    def landing() -> HTMLResponse:
        try:
            result = load_fn(sample)
        except results.ResultError:
            return HTMLResponse(
                _render_error_page(f"No analysis found for sample {sample!r}", 404),
                status_code=404,
            )
        # Limited evidence is process opt-in only; URL parameters are ignored.
        show_limited = limited and lan_token is None
        context = report.build_context(result, settings, limited=show_limited)
        env = report.template_environment()
        html = env.get_template("landing.html.j2").render(**context)
        return HTMLResponse(content=html)

    return app


def run(app: FastAPI, host: str, port: int) -> None:
    """Run the viewer app with uvicorn."""
    import uvicorn

    uvicorn.run(app, host=host, port=port)
