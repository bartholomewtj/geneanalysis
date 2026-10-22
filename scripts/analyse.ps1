<#
.SYNOPSIS
    Analyse a consumer DNA export end to end and write both reports.

.DESCRIPTION
    One command for any supported vendor export: 23andMe, AncestryDNA,
    MyHeritage, FamilyTreeDNA, LivingDNA, tellmeGen, Genes for Good, CircleDNA,
    DNA.Land, or a generic CSV/TSV/VCF. The vendor and genome assembly are
    detected from the file rather than assumed.

    This script is a wrapper around `gene-analyser run`: stage order, defaults
    and the scoring/ancestry routing all live in cli.run, and the two paths no
    longer run different pipelines. The one thing this script owns is running
    PharmCAT on the host: pgx.py shells out to `docker run`, and there is no
    Docker socket inside the container the rest of the pipeline needs. Here
    PharmCAT runs on the host and its report is passed back in, so the CPIC
    results -- the only guideline-grade evidence in the report -- are not
    silently missing.

    Everything runs locally. The only network use is fetching reference data
    (ClinVar, PGS scoring files, the GRCh38 reference), which is cached under
    data/ and resources/ after the first run. Genotypes are never transmitted.

    src/ and scripts/ are bind-mounted over the copies baked into the image at
    build time, so a source edit is live immediately without -Rebuild. A
    dependency change (pyproject.toml or uv.lock) still needs -Rebuild; this
    script warns when either is newer than the image.

.PARAMETER File
    Path to the raw export. Keep it in data/raw/, which is gitignored.

.PARAMETER Sample
    Identifier for this analysis. Output goes to results/<Sample>/.

.PARAMETER Trait
    One or more traits to score. Each is searched in the PGS Catalog and the
    best array-covered scores are chosen.

.PARAMETER Pgs
    Explicit PGS Catalog IDs. Overrides -Trait when given. Takes a list the same
    way -Trait does: -Pgs PGS000018,PGS000011 or -Pgs "PGS000018","PGS000011".

.PARAMETER Covered
    Score the best array-coverable PGS Catalog model for every trait, then
    rank the report by how far each sits from the median. Exclusive with
    -Trait and -Pgs. Does not use the per-trait -Limit default of 6; pass
    -Limit N to cap it.

.PARAMETER Profile
    Path to profile.json (age, sex at birth, current medications). Optional --
    with none given the report renders exactly as it does today. Defaults to
    results/<Sample>/profile.json inside the container when left empty.

.PARAMETER ClinvarLimited
    Also lists 1-star single-submitter pathogenic ClinVar records in a collapsed block. Off by default; does not lower the main star floor.

.PARAMETER Impute
    Phase and impute against the reference panel before running the rest of
    the pipeline. Requires the panel to be downloaded (30-50 GB); takes
    hours per genome, depending on how many chromosomes are present in the
    genome. Imputation improves ancestry-model coverage, which is what lets
    percentiles be ancestry-matched at all, and adds a second,
    lower-confidence clinical tier. It does NOT change the polygenic scores:
    those always come from the array scorer reading the raw export, because
    the VCF batch scorer reports no coverage figures and the report withholds
    anything it produces. Without -Impute the run is minutes rather than
    hours, and is a genuinely useful mode rather than a degraded one.
    Requires -Detach and -Name when set.

.PARAMETER ForceImpute
    Recompute cached imputation chromosomes even when the cache looks valid.
    Requires -Impute.

.PARAMETER Detach
    Run the gene-analyser run container detached so it outlives this terminal
    if closed. The script waits for the container to exit before running
    PharmCAT on the host. Required when -Impute is set.

.PARAMETER Name
    Container name suffix for -Detach (e.g. -Name impute creates ga-impute).
    Required when -Detach is set.

.EXAMPLE
    .\scripts\analyse.ps1 -File data/raw/AncestryDNA.txt -Sample me -Trait "type 2 diabetes"

.EXAMPLE
    .\scripts\analyse.ps1 -File data/raw/genome.txt -Sample me `
        -Trait "type 2 diabetes","coronary artery disease" -Limit 8

.EXAMPLE
    # Full pipeline with imputation (detached container, host PharmCAT waits for completion)
    .\scripts\analyse.ps1 -File data/raw/AncestryDNA.txt -Sample me -Impute -Detach -Name impute -Trait "type 2 diabetes"

.EXAMPLE
    .\scripts\analyse.ps1 -File data/raw/AncestryDNA.txt -Sample me -Covered
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Mandatory = $true)][string]$File,
    [string]$Sample = "me",
    [string[]]$Trait = @(),
    # [string[]], not [string]: PowerShell parses a bare `a,b` argument as an
    # array, and casting that to [string] joins it with spaces instead of the
    # commas the CLI splits on. The IDs are rejoined with commas at the call.
    [string[]]$Pgs = @(),
    [switch]$Covered,
    [int]$Limit = 6,
    [string]$Profile = "",
    [switch]$ClinvarLimited,
    [switch]$Impute,
    [switch]$ForceImpute,
    [switch]$Detach,
    [string]$Name,
    [switch]$SkipPharmcat,
    [switch]$Rebuild
)

# Deliberately NOT 'Stop'. Every stage here is a native command that logs to
# stderr on success -- docker, and the pipeline's own logging. Under 'Stop',
# Windows PowerShell 5.1 wraps each stderr line in an ErrorRecord and aborts the
# script mid-run, so piping this script's output anywhere (`| Select-String`,
# `| Tee-Object`) killed it after the first log line while every command was
# actually succeeding. Failures are caught by checking $LASTEXITCODE explicitly,
# which is the only reliable signal for a native command anyway.
$ErrorActionPreference = 'Continue'
$runStart = Get-Date
$repo = Split-Path -Parent $PSScriptRoot
$hostRepo = $repo -replace '\\', '/'
$image = 'gene-analyser:local'
$pharmcatImage = 'pgkb/pharmcat:3.4.0'

function Step($text) { Write-Host "`n=== $text ===" -ForegroundColor Cyan }
function Warn($text) { Write-Host $text -ForegroundColor Yellow }

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "Docker is required: pysam has no Windows build."
}

docker image inspect $image *> $null
if ($Rebuild -or $LASTEXITCODE -ne 0) {
    Step "Building $image"
    docker build -t $image $repo
    if ($LASTEXITCODE -ne 0) { throw "docker build failed" }
} else {
    # Mounting src/ keeps code fresh, but dependencies are installed into the
    # image's venv at build time. If pyproject.toml or uv.lock is newer than
    # the image, the venv is stale and only -Rebuild fixes it. Warn, never
    # fail: a wrong clock must not be able to block a run.
    $created = docker image inspect $image --format '{{.Created}}' 2>$null
    if ($LASTEXITCODE -eq 0 -and $created) {
        # Truncate to whole seconds: docker prints RFC3339 with nanosecond
        # precision, which [datetime]::Parse rejects.
        $built = [datetime]::Parse($created.Substring(0, 19) + 'Z',
            [Globalization.CultureInfo]::InvariantCulture,
            [Globalization.DateTimeStyles]::AdjustToUniversal)
        foreach ($f in 'pyproject.toml', 'uv.lock') {
            $p = Join-Path $repo $f
            if ((Test-Path $p) -and (Get-Item $p).LastWriteTimeUtc -gt $built) {
                Warn "WARNING: $f is newer than the $image image. Dependencies may be stale -- re-run with -Rebuild."
            }
        }
    }
}

foreach ($dir in 'data/raw', 'results', 'resources') {
    New-Item -ItemType Directory -Force (Join-Path $repo $dir) | Out-Null
}

$mounts = @(
    '-v', "${hostRepo}/data:/app/data",
    '-v', "${hostRepo}/results:/app/results",
    '-v', "${hostRepo}/resources:/app/resources",
    # src/ and scripts/ are baked into the image at build time, so without
    # these an edit that is not followed by -Rebuild runs the previous
    # build's code while writing artifacts you will read as this build's
    # output (issue #64). The project is installed editable, so /app/src is
    # what actually gets imported.
    '-v', "${hostRepo}/src:/app/src",
    '-v', "${hostRepo}/scripts:/app/scripts",
    # The synthetic demo export lives here, and it is the input for a run that
    # needs no real genome. run.ps1 has always mounted it and this script did
    # not, which is the #88 shape again: a guard added to one runner and not
    # the other. The failure was silent -- the Dockerfile bakes
    # examples/demo-sample.txt in, so -File examples/demo-sample.txt read the
    # copy from the last image build and analysed it happily while the
    # regenerated file sat on the host being ignored.
    '-v', "${hostRepo}/examples:/app/examples"
)
function Analyser { docker run --rm --memory 10g @mounts $image @args }

$resolved = Join-Path $repo $File
if (-not (Test-Path $resolved)) { throw "Export not found: $resolved" }

$sampleDir = Join-Path $repo "results/$Sample"

if ($Impute -and -not $Detach) {
    throw "Imputation takes hours and dies when this window is closed. Re-run with -Detach -Name <name> (e.g. -Detach -Name impute), or run .\scripts\run.ps1 -Detach -Name impute impute ... first."
}
if ($Detach -and -not $Name) {
    throw "-Detach requires -Name so a second detached call cannot kill this one (e.g. -Name impute)."
}

# --- Pipeline ----------------------------------------------------------------
# One call: stage order, defaults and the scoring/ancestry routing all live in
# cli.run, so this script must not re-implement a stage. `run` degrades past a
# failed stage itself, so a non-zero exit here means ingest failed or a
# programming error escaped -- throwing is correct.
$runArgs = @($File, '--sample', $Sample, '--skip-pharmaco')
if ($Impute) { $runArgs += '--impute' }
if ($ClinvarLimited) { $runArgs += '--clinvar-limited' }
if ($ForceImpute) { $runArgs += '--impute-force' }
if ($Covered) { $runArgs += '--covered' }
elseif ($Pgs)    { $runArgs += @('--pgs', ($Pgs -join ',')) }
elseif ($Trait) { foreach ($t in $Trait) { $runArgs += @('--trait', $t) } }
# `--covered` is uncapped unless -Limit is actually passed. Always forwarding
# the default 6 would keep six traits and miss the point of walking the
# catalogue (issue #134). The per-trait default still has to go with -Trait.
if ($Covered) {
    if ($PSBoundParameters.ContainsKey('Limit')) {
        $runArgs += @('--limit', $Limit)
    }
} else {
    $runArgs += @('--limit', $Limit)
}
if ($Profile) { $runArgs += @('--profile', $Profile) }

if (-not $Pgs -and -not $Trait -and -not $Covered) {
    Warn "No -Trait, -Pgs or -Covered given; skipping polygenic scoring."
}
Step "Pipeline (gene-analyser run)"
if ($Detach) {
    $container = "ga-$Name"
    if (docker ps -q --filter "name=^$container$") {
        throw "$container is already running. Wait for it or pick a different -Name. Follow: docker logs -f $container"
    }
    if (docker ps -aq --filter "name=^$container$") {
        docker rm $container | Out-Null
    }
    docker run -d --name $container --memory 10g @mounts $image run @runArgs | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "failed to start $container" }

    Write-Host "Started $container (detached)." -ForegroundColor Green
    Write-Host "  Follow:  docker logs -f $container"
    Write-Host "  Status:  docker inspect $container --format '{{.State.Status}} {{.State.ExitCode}}'"
    Write-Host "  Clean:   docker rm $container"
    Write-Host "Waiting for $container to finish before host pharmacogenomics..."

    $waitOutput = docker wait $container
    if ($LASTEXITCODE -ne 0 -or [string]$waitOutput.Trim() -ne '0') {
        throw "gene-analyser run failed in container $container (exit code $waitOutput). If the ClinVar stage was skipped for a missing cache, fetch it first: .\scripts\run.ps1 -Fetch clinvar"
    }
} else {
    Analyser run @runArgs
    if ($LASTEXITCODE -ne 0) {
        throw "gene-analyser run failed. If the ClinVar stage was skipped for a missing cache, fetch it first: .\scripts\run.ps1 -Fetch clinvar"
    }
}

# --- Pharmacogenomics (on the host) ------------------------------------------
# PharmCAT runs here rather than inside the analyser container, which has no
# Docker socket. Its report is handed back to `pharmaco --report-json` so the
# parsing -- including the CYP2D6 refusal -- stays in one place.
#
# Running after `run` rather than before is deliberate: cli's staleness check
# drops a pgx.json older than the VCF pharmaco would read, and writing it last
# guarantees it is newer.
$rerender = $false
if (-not $SkipPharmcat) {
    Step "PharmCAT (CPIC drug-gene guidance)"
    $pharmDir = Join-Path $sampleDir "pharmcat"
    New-Item -ItemType Directory -Force $pharmDir | Out-Null
    Get-ChildItem $pharmDir -File -ErrorAction SilentlyContinue | Remove-Item -Force

    # PharmCAT's preprocessor aborts on the ingested VCF: it cannot normalize
    # the symbolic <INS>/<DEL> alleles that AncestryDNA's indel probes produce.
    # prepare-pgx strips those and renames contigs to the chr* names PharmCAT's
    # reference uses.
    Analyser prepare-pgx --sample $Sample
    if ($LASTEXITCODE -ne 0) { Warn "Could not prepare the PharmCAT input; no PGx card will be written." }

    if ($LASTEXITCODE -eq 0) {
        docker run --rm `
            -v "${hostRepo}/results/${Sample}:/data:ro" `
            -v "${hostRepo}/results/${Sample}/pharmcat:/out" `
            $pharmcatImage /pharmcat/pharmcat_pipeline /data/pgx_ready.vcf.gz -o /out -reporterJson

        $report = Get-ChildItem $pharmDir -Filter "*.report.json" -ErrorAction SilentlyContinue |
                  Select-Object -First 1
        if ($report) {
            Analyser pharmaco --sample $Sample --report-json "results/$Sample/pharmcat/$($report.Name)"
            if ($LASTEXITCODE -eq 0) { $rerender = $true }
        } else {
            Write-Host "PharmCAT failed to produce a report JSON; no PGx card will be written." -ForegroundColor Red
        }
    }
}

# --- Reports -----------------------------------------------------------------
# `run` already rendered both reports; re-render only so a fresh pgx.json
# reaches the PGx card. Skipped otherwise -- the report `run` wrote is already
# correct.
if ($rerender) {
    Step "Re-rendering reports with pharmacogenomics"
    $reportArgs = @('--sample', $Sample)
    if ($Profile) { $reportArgs += @('--profile', $Profile) }
    Analyser report @reportArgs
}

$cardPath = Join-Path $sampleDir 'pgx-card.html'
$freshCard = $rerender -and (Test-Path $cardPath) -and
    ((Get-Item $cardPath).LastWriteTime -ge $runStart)
if ($freshCard) {
    Write-Host "`nDone." -ForegroundColor Green
} else {
    Write-Host "`nFAILED: no fresh pharmacogenomic card was written for this run." -ForegroundColor Red
    Write-Host "The reports say the pharmacogenomics stage did not run. Do not hand over a card from an earlier run (none is left on disk)." -ForegroundColor Red
}
Get-ChildItem $sampleDir -File | Select-Object Name, @{n = 'KB'; e = { [math]::Round($_.Length / 1KB, 1) } } | Format-Table
Write-Host "HTML: $(Join-Path $sampleDir 'report.html')"
Write-Host "Markdown: $(Join-Path $sampleDir 'report.md')"
Write-Host "`nThese contain personal genetic data. results/ is gitignored; keep it that way." -ForegroundColor Yellow
if (-not $freshCard) { exit 1 }
