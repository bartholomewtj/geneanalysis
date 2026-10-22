<#
.SYNOPSIS
    Run the test suite, or the catalogue coordinate verifier, inside the
    gene-analyser container.

.DESCRIPTION
    pysam publishes no Windows wheels, so the host .venv cannot import it and
    neither pytest nor scripts/verify_catalogue_coords.py run on the host
    (issue #164). Both work in the Docker image. This script is the one-liner
    for that: it mounts the working tree over the image's copy so the run tests
    your code, not the code baked in at build time.

    Everything after the script name is passed through verbatim.

.EXAMPLE
    .\scripts\test.ps1                       # full suite, quiet
    .\scripts\test.ps1 tests/test_panel.py -k imputed
    .\scripts\test.ps1 -Verify               # verify_catalogue_coords.py
#>
param(
    # Run scripts/verify_catalogue_coords.py instead of pytest. Needs the
    # ClinVar VCF under data/clinvar (run.ps1 -Fetch clinvar) and the GRCh38
    # FASTA directory under resources/fasta/GRCh38.
    [switch]$Verify,

    [Parameter(ValueFromRemainingArguments = $true)]
    [object[]]$Rest
)

$env:MSYS_NO_PATHCONV = '1'

$image = 'gene-analyser:local'
if (-not (docker image inspect $image 2>$null)) {
    Write-Host "Image $image not built. Run .\scripts\run.ps1 --help once to build it." -ForegroundColor Yellow
    exit 1
}

$root = (Resolve-Path "$PSScriptRoot\..").Path
# Fail before docker if Git Bash left *;C mount directories at the repo root
# (issue #179). The check does not delete anything. `exit 1` inside the
# helper terminates a PowerShell 5.1 session; 7+ only sets $LASTEXITCODE.
& "$PSScriptRoot\check_stray_mounts.ps1"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$mounts = @(
    '-v', "${root}\src:/app/src",
    '-v', "${root}\tests:/app/tests",
    '-v', "${root}\scripts:/app/scripts",
    '-v', "${root}\examples:/app/examples"
)
if ($Verify) {
    $fasta = Join-Path $root "resources\fasta\GRCh38"
    if (-not (Test-Path $fasta -PathType Container)) {
        Write-Host "error: FASTA directory not found at $fasta. Mount or place GRCh38 chromosome FASTA files there before running -Verify." -ForegroundColor Red
        exit 1
    }
    # The verifier reads the ClinVar VCF; nothing personal is under data/clinvar.
    $mounts += @(
        '-v', "${root}\data\clinvar:/app/data/clinvar:ro",
        '-v', "${root}\resources\fasta\GRCh38:/app/resources/fasta/GRCh38:ro"
    )
    docker run --rm @mounts --entrypoint python $image scripts/verify_catalogue_coords.py @Rest
} else {
    if (-not $Rest) { $Rest = @('-q') }
    docker run --rm @mounts --entrypoint pytest $image @Rest
}
exit $LASTEXITCODE
