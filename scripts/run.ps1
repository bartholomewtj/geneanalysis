<#
.SYNOPSIS
    Run the gene-analyser CLI inside the Linux container.

.DESCRIPTION
    pysam has no Windows build, so the pipeline cannot run natively on Windows.
    This wrapper builds the image on first use and forwards its arguments to the
    CLI entrypoint.

    data/, results/, resources/, src/, scripts/ and examples/ are bind-mounted
    from the host. data/, results/ and resources/ keep the raw DNA export and
    every derived artifact off the image layer; src/, scripts/ and examples/
    are mounted over the copies baked in at build time, so a source edit is
    live immediately without -Rebuild. A dependency change (pyproject.toml or
    uv.lock) is not fixed by the mount -- the image's venv is still stale --
    so this script warns when either file is newer than the image. Paths you
    pass should be repo-relative (they are the same inside the container).

    Use --verbose, not -v: PowerShell binds -v to its own -Verbose common
    parameter before this script sees it, so the flag never reaches the CLI.

.EXAMPLE
    .\scripts\run.ps1 --help

.EXAMPLE
    # Minutes, no reference panel: imputation is off by default (skipping PGx)
    .\scripts\run.ps1 run data/raw/AncestryDNA.txt --sample me --pgs PGS000018 --skip-pharmaco

.EXAMPLE
    .\scripts\run.ps1 run data/raw/export.txt --sample me --skip-pharmaco --clinvar-limited

.EXAMPLE
    # Full pipeline with imputation (hours; needs the 30-50 GB panel; skipping PGx)
    .\scripts\run.ps1 run data/raw/AncestryDNA.txt --sample me --impute --trait "type 2 diabetes" --skip-pharmaco

.EXAMPLE
    # One-time reference data (ClinVar is ~250 MB; the panel is tens of GB)
    .\scripts\run.ps1 -Fetch clinvar

.EXAMPLE
    # Long stages: survive the shell closing, then follow the logs
    .\scripts\run.ps1 -Detach -Name ingest ingest data/raw/AncestryDNA.txt --sample me
    docker logs -f ga-ingest
#>
# PositionalBinding=$false is load-bearing. With the default, a pass-through
# call like `run.ps1 run genome.txt --sample me` binds "run" to -Fetch and
# quietly invokes the wrong script. Every non-switch argument must reach $Rest.
# ClinVar limited evidence is passed through as a CLI flag; no named switch is
# added here because this generic wrapper serves subcommands that do not define it.
[CmdletBinding(PositionalBinding = $false)]
param(
    # Fetch reference data instead of running the CLI: jars | clinvar | maps | panel | ancestry | all
    [string]$Fetch,

    # Rebuild the image even if it already exists.
    [switch]$Rebuild,

    # Run detached and print the container name. `ingest` takes ~45 minutes and
    # `impute` takes hours; attached, they die with the shell that started them
    # -- closing the terminal or a dropped session kills the run partway with no
    # usable artifact. Detached, the container outlives its client.
    [switch]$Detach,

    # Container name suffix for -Detach, so concurrent stages do not collide.
    # Required when -Detach is set.
    [string]$Name,

    # Cap container memory. The remap and Beagle are the memory-hungry steps;
    # left uncapped they can push Docker Desktop's VM into swap.
    [string]$Memory = '10g',

    # Everything else is forwarded verbatim to the CLI. Not named $Args: that
    # collides with PowerShell's automatic variable and silently arrives empty.
    #
    # [object[]], not [string[]], is load-bearing -- see the normalisation below.
    [Parameter(ValueFromRemainingArguments = $true)]
    [object[]]$Rest
)

# Deliberately NOT 'Stop', for the reason analyse.ps1 carries the same note.
# Every command here is a native one that logs to stderr while succeeding --
# docker, and the CLI's own logging. Under 'Stop', Windows PowerShell 5.1 wraps
# each stderr line in an ErrorRecord and aborts, so piping or redirecting this
# script's output (`| Select-String`, `> file`, `2>file`) killed it on the first
# log line while every command was exiting 0. The stage really ran; the caller
# just saw an empty error and a failure exit code, which is worse than either a
# clean pass or an honest failure.
#
# Failures are caught by checking $LASTEXITCODE explicitly, and by the `throw`
# statements below -- `throw` stays terminating regardless of this preference.
$ErrorActionPreference = 'Continue'

# PowerShell parses a bare `a,b,c` argument as an *array*, not a string. Bound
# to [string[]] every element is cast with $OFS, so
# `--pgs PGS000125,PGS004225` reached the CLI as the single space-joined string
# "PGS000125 PGS004225". The CLI splits on commas, found none, and requested one
# nonsense ID -- which failed, while the run still exited 0 and `score --replace`
# wrote the empty result over a good prs.json. Keeping $Rest as [object[]] leaves
# the array intact so the caller's commas can be restored here.
$Rest = @(foreach ($item in $Rest) {
    if ($item -is [array]) { $item -join ',' } else { [string]$item }
})

if ($Rest.Count -gt 0 -and [string]$Rest[0] -eq 'run' -and $Rest -notcontains '--skip-pharmaco') {
    throw "run.ps1 cannot produce a PGx card: the analyser container has no Docker socket, so the pharmaco stage is skipped and the report would omit the CYP2D6/HLA refusals. Use scripts/analyse.ps1 (it runs PharmCAT on the host), or re-run with --skip-pharmaco to accept a report without pharmacogenomics."
}

$repo = Split-Path -Parent $PSScriptRoot
$image = 'gene-analyser:local'

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "Docker is required on Windows: pysam has no Windows build. Install Docker Desktop."
}

$exists = docker image inspect $image 2>$null
if ($Rebuild -or $LASTEXITCODE -ne 0) {
    Write-Host "Building $image ..." -ForegroundColor Cyan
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
                Write-Host "WARNING: $f is newer than the $image image. Dependencies may be stale -- re-run with -Rebuild." -ForegroundColor Yellow
            }
        }
    }
}

foreach ($dir in 'data', 'results', 'data/raw', 'resources') {
    New-Item -ItemType Directory -Force (Join-Path $repo $dir) | Out-Null
}

$hostRepo = $repo -replace '\\', '/'
$mounts = @(
    '-v', "${hostRepo}/data:/app/data",
    '-v', "${hostRepo}/results:/app/results",
    # `snps` caches Ensembl assembly maps here. Unmounted, the container
    # re-downloads the GRCh37->38 map on every ingest -- minutes each time.
    '-v', "${hostRepo}/resources:/app/resources",
    # src/ and scripts/ are baked into the image at build time, so without
    # these an edit that is not followed by -Rebuild runs the previous
    # build's code while writing artifacts you will read as this build's
    # output (issue #64). The project is installed editable, so /app/src is
    # what actually gets imported.
    '-v', "${hostRepo}/src:/app/src",
    '-v', "${hostRepo}/scripts:/app/scripts",
    # The synthetic demo export lives here, and it is the input for a run that
    # needs no real genome.
    '-v', "${hostRepo}/examples:/app/examples"
)

$ports = @()
$publishEnv = @()
if ($Rest.Count -gt 0 -and [string]$Rest[0] -eq 'serve') {
    $port = '8001'
    $portSpecified = $false
    for ($i = 0; $i -lt $Rest.Count; $i++) {
        $token = [string]$Rest[$i]
        if ($token -match '^--port=(\d+)$') {
            $port = $Matches[1]
            $portSpecified = $true
            break
        } elseif (($token -eq '-p' -or $token -eq '--port') -and ($i + 1 -lt $Rest.Count)) {
            $port = [string]$Rest[$i + 1]
            $portSpecified = $true
            break
        }
    }
    if (-not $portSpecified) {
        $Rest += @('--port', $port)
    }

    $portInt = [int]$port
    $listener = $null
    $isBound = $false
    try {
        $ip = [System.Net.IPAddress]::Parse("127.0.0.1")
        $listener = [System.Net.Sockets.TcpListener]::new($ip, $portInt)
        $listener.Start()
    } catch {
        $isBound = $true
    } finally {
        if ($listener -ne $null) {
            $listener.Stop()
        }
    }

    if ($isBound) {
        $occupant = ""
        try {
            $matchingContainer = docker ps --format '{{.Names}} ({{.Ports}})' 2>$null | Select-String ":$port->" | Select-Object -First 1
            if ($matchingContainer) {
                $occupant = ($matchingContainer -replace '\s+', ' ').Trim()
            }
        } catch {}

        if (-not $occupant) {
            try {
                $conn = Get-NetTCPConnection -LocalPort $portInt -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($conn -and $conn.OwningProcess) {
                    $proc = Get-Process -Id $conn.OwningProcess -ErrorAction SilentlyContinue
                    if ($proc) {
                        $occupant = "$($proc.ProcessName) (PID $($proc.Id))"
                    } else {
                        $occupant = "PID $($conn.OwningProcess)"
                    }
                }
            } catch {}
        }

        if ($occupant) {
            throw "127.0.0.1:$port is already bound by $occupant. Pass --port N or stop that process (mediahub often holds 8000)."
        } else {
            throw "127.0.0.1:$port is already bound. Pass --port N or stop that process (mediahub often holds 8000)."
        }
    }

    $ports = @('-p', "127.0.0.1:${port}:${port}")
    # uvicorn inside the container must listen on 0.0.0.0 for this -p to
    # reach it. Not --lan: the host publish stays 127.0.0.1, no token.
    $publishEnv = @('-e', 'GENE_ANALYSER_DOCKER_PUBLISH=1')
}

# No -it: the CLI never prompts, and requesting a TTY fails outright when this
# is called from a script, a CI step or an agent rather than a console.
$common = @('--memory', $Memory) + $mounts + $ports + $publishEnv

if ($Detach) {
    if (-not $Name) {
        throw "-Detach requires -Name (do not reuse 'run'; pick a stage name so a second detached call cannot kill this one)."
    }

    # Not --rm: the exit code and logs must outlive the container, otherwise a
    # failed overnight run leaves nothing to diagnose.
    $container = "ga-$Name"
    if (docker ps -q --filter "name=^$container$") {
        throw "$container is already running. Wait for it or pick a different -Name. Follow: docker logs -f $container"
    }
    if (docker ps -aq --filter "name=^$container$") {
        docker rm $container | Out-Null
    }

    if ($Fetch) {
        docker run -d --name $container @common --entrypoint python $image `
            scripts/fetch_reference_data.py --what $Fetch @Rest | Out-Null
    } else {
        docker run -d --name $container @common $image @Rest | Out-Null
    }
    if ($LASTEXITCODE -ne 0) { throw "failed to start $container" }

    Write-Host "Started $container (detached)." -ForegroundColor Green
    Write-Host "  Follow:  docker logs -f $container"
    Write-Host "  Status:  docker inspect $container --format '{{.State.Status}} {{.State.ExitCode}}'"
    Write-Host "  Clean:   docker rm $container"
    exit 0
}

if ($Fetch) {
    # The fetch script is not the image entrypoint, so override it.
    docker run --rm @common --entrypoint python $image `
        scripts/fetch_reference_data.py --what $Fetch @Rest
} else {
    docker run --rm @common $image @Rest
}

exit $LASTEXITCODE
