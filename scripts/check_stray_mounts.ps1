<#
.SYNOPSIS
    Fail if any *;C directory sits at the repo root.

.DESCRIPTION
    Git Bash (MSYS) rewrites Docker -v C:/.../src:/app/src into a semicolon
    path list, so Docker creates empty host directories named src;C (and the
    same for any other bind mount) and mounts those instead of the working
    tree. The suite then silently tests the image's baked-in copies.

    Does not delete anything. Delete the directories yourself and rerun from
    PowerShell, or set MSYS_NO_PATHCONV=1. Issue #179.
#>

$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$strays = @(
    Get-ChildItem -LiteralPath $root -Directory -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.Name.EndsWith(';C') }
)

if ($strays.Count -gt 0) {
    $names = ($strays | ForEach-Object { $_.Name }) -join ', '
    Write-Host "Stray Docker mount directories at the repo root: $names" -ForegroundColor Red
    Write-Host "These came from Git Bash rewriting Docker -v mounts."
    Write-Host "Delete them; rerun from PowerShell or with MSYS_NO_PATHCONV=1."
    exit 1
}
