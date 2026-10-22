<#
.SYNOPSIS
    Point git at the repo's tracked hooks, which block committing genomic data.

.DESCRIPTION
    Hooks in .git/hooks are not cloned, so the pre-commit guard has to be opted
    into once per clone. Setting core.hooksPath (rather than copying the file in)
    means later changes to scripts/hooks/ take effect without reinstalling.

    Run once after cloning:  .\scripts\install-hooks.ps1
#>
$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
Push-Location $repo
try {
    git config core.hooksPath scripts/hooks
    Write-Host "core.hooksPath -> scripts/hooks" -ForegroundColor Green
    Write-Host "Commits containing raw genotype data will now be refused."
}
finally {
    Pop-Location
}
