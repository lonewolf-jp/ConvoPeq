#requires -Version 7.0
<#
.SYNOPSIS
    Cross-artifact consistency verifier for a single strict runtime evidence run (B-11 stage 1 S1-1).

.DESCRIPTION
    Reads one run's evidence directory and checks the properties that no single-artifact verifier
    can see. It does not replace isr-verify-evidence-provenance.ps1: that script decides which
    artifacts a run mode must provide, while this script asks whether the run is internally
    consistent.

      C1  evidence_manifest.json exists, is evidence_manifest_v1, and is a runtime manifest
      C2  runtimeRunId is non-empty
      C3  every artifact that the manifest reports as measured really is measured
          (provenance=runtime, runId matches the manifest, generatedAtNs > 0, status != not_measured)
      C4  every artifact that carries a runId carries the same one (detects mixed runs)
      C5  an artifact marked synthesized is not claiming to be a measurement
      C6  scenarioRun=true is backed by a scenario id and by measured scenario artifacts
      C7  the manifest artifact list matches the files on disk

    The script never rewrites an artifact. It writes evidence_consistency_report.json next to
    them and exits non-zero when any check fails.

.PARAMETER EvidenceRoot
    Directory that holds the run's evidence_manifest.json and artifacts.

.NOTES
    scenarioRun=false with a measured scenario artifact is NOT a violation. Since stage 3 the
    application itself measures retire latency, so "a scenario ran" and "an artifact was measured"
    are independent facts. What must fail is the reverse: declaring scenarioRun=true without the
    run that produced the scenario evidence.
#>
param(
    [Parameter(Mandatory = $true)][string]$EvidenceRoot
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$evidenceRoot = [System.IO.Path]::GetFullPath($EvidenceRoot)
$manifestName = 'evidence_manifest.json'
$reportName = 'evidence_consistency_report.json'
$manifestPath = Join-Path $evidenceRoot $manifestName
$scenarioArtifacts = @('retire_latency_report.json', 'payload_tier_report.json')

$violations = New-Object 'System.Collections.Generic.List[string]'
$checks = New-Object 'System.Collections.Generic.List[object]'

function Add-Check {
    param(
        [Parameter(Mandatory = $true)][string]$Id,
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string]$Result,
        [string]$Detail = ''
    )

    $checks.Add([ordered]@{ id = $Id; name = $Name; result = $Result; detail = $Detail }) | Out-Null
}

function Add-Violation {
    param(
        [Parameter(Mandatory = $true)][string]$Id,
        [Parameter(Mandatory = $true)][string]$Message
    )

    $violations.Add("[$Id] $Message") | Out-Null
}

function Test-HasProperty {
    param($Object, [Parameter(Mandatory = $true)][string]$Name)

    if ($null -eq $Object) { return $false }
    return ($Object.PSObject.Properties.Name -contains $Name)
}

function Read-JsonFile {
    param([Parameter(Mandatory = $true)][string]$Path)

    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    $raw = Get-Content -LiteralPath $Path -Raw -Encoding UTF8
    if ([string]::IsNullOrWhiteSpace($raw)) { return $null }

    try {
        return ($raw | ConvertFrom-Json)
    }
    catch {
        return $null
    }
}

function Test-PositiveInteger {
    param($Value)

    if ($null -eq $Value) { return $false }

    if ($Value -is [int] -or $Value -is [long]) {
        return ([long]$Value -gt 0)
    }

    $text = [string]$Value
    if ($text -notmatch '^[0-9]+$') { return $false }
    return ([long]$text -gt 0)
}

# The measured rule used by the exporter (assessArtifact) and the provenance verifier.
# Returns an object with Ok / Reason so callers can report why an artifact failed.
function Get-MeasuredAssessment {
    param($Data, [string]$RunId)

    if ($null -eq $Data) { return [ordered]@{ Ok = $false; Reason = 'malformed_json' } }

    if (-not (Test-HasProperty -Object $Data -Name 'provenance')) {
        return [ordered]@{ Ok = $false; Reason = 'provenance_missing' }
    }

    $provenance = [string]$Data.provenance
    if ($provenance -ne 'runtime') {
        return [ordered]@{ Ok = $false; Reason = "provenance_$provenance" }
    }

    if (-not (Test-HasProperty -Object $Data -Name 'runId') -or [string]::IsNullOrWhiteSpace([string]$Data.runId)) {
        return [ordered]@{ Ok = $false; Reason = 'run_id_missing' }
    }

    if ([string]$Data.runId -ne $RunId) {
        return [ordered]@{ Ok = $false; Reason = "run_id_mismatch($($Data.runId))" }
    }

    if (-not (Test-HasProperty -Object $Data -Name 'generatedAtNs') -or -not (Test-PositiveInteger -Value $Data.generatedAtNs)) {
        return [ordered]@{ Ok = $false; Reason = 'generated_at_missing' }
    }

    if ((Test-HasProperty -Object $Data -Name 'status') -and [string]$Data.status -eq 'not_measured') {
        return [ordered]@{ Ok = $false; Reason = 'status_not_measured' }
    }

    return [ordered]@{ Ok = $true; Reason = '' }
}

$nowNs = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() * 1000000

# ---- C1: manifest ----------------------------------------------------------
$manifest = $null
if (-not (Test-Path -LiteralPath $evidenceRoot -PathType Container)) {
    Add-Violation 'C1' "Evidence root not found: $evidenceRoot"
    Add-Check -Id 'C1' -Name 'manifest' -Result 'fail' -Detail 'evidence root not found'
}
elseif (-not (Test-Path -LiteralPath $manifestPath)) {
    Add-Violation 'C1' "Manifest not found: $manifestPath"
    Add-Check -Id 'C1' -Name 'manifest' -Result 'fail' -Detail 'manifest not found'
}
else {
    $manifest = Read-JsonFile -Path $manifestPath

    if ($null -eq $manifest) {
        Add-Violation 'C1' "Manifest is empty or not valid JSON: $manifestPath"
        Add-Check -Id 'C1' -Name 'manifest' -Result 'fail' -Detail 'manifest unreadable'
    }
    else {
        $schemaOk = (Test-HasProperty -Object $manifest -Name 'schema') -and [string]$manifest.schema -eq 'evidence_manifest_v1'
        $modeOk = (Test-HasProperty -Object $manifest -Name 'generationMode') -and [string]$manifest.generationMode -eq 'runtime'

        if (-not $schemaOk) {
            $actual = if (Test-HasProperty -Object $manifest -Name 'schema') { [string]$manifest.schema } else { '(missing)' }
            Add-Violation 'C1' "Manifest schema mismatch: expected=evidence_manifest_v1 actual=$actual"
        }

        if (-not $modeOk) {
            $actual = if (Test-HasProperty -Object $manifest -Name 'generationMode') { [string]$manifest.generationMode } else { '(missing)' }
            Add-Violation 'C1' "Manifest generationMode mismatch: expected=runtime actual=$actual"
        }

        if ($schemaOk -and $modeOk) {
            Add-Check -Id 'C1' -Name 'manifest' -Result 'pass'
        }
        else {
            Add-Check -Id 'C1' -Name 'manifest' -Result 'fail' -Detail 'schema or generationMode mismatch'
        }
    }
}

# ---- C2: run identity ------------------------------------------------------
$runtimeRunId = ''
if ($null -ne $manifest) {
    if (Test-HasProperty -Object $manifest -Name 'runtimeRunId') {
        $runtimeRunId = [string]$manifest.runtimeRunId
    }

    if ([string]::IsNullOrWhiteSpace($runtimeRunId)) {
        Add-Violation 'C2' 'Manifest runtimeRunId must not be empty'
        Add-Check -Id 'C2' -Name 'run identity' -Result 'fail' -Detail 'runtimeRunId empty'
    }
    else {
        Add-Check -Id 'C2' -Name 'run identity' -Result 'pass'
    }
}
else {
    Add-Check -Id 'C2' -Name 'run identity' -Result 'skip' -Detail 'no manifest'
}

# ---- Collect the artifact files once --------------------------------------
$artifactFiles = @()
if (Test-Path -LiteralPath $evidenceRoot -PathType Container) {
    $artifactFiles = @(Get-ChildItem -LiteralPath $evidenceRoot -File -Filter '*.json' -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -ne $manifestName -and $_.Name -ne $reportName })
}

$detailByName = @{}
if (($null -ne $manifest) -and (Test-HasProperty -Object $manifest -Name 'artifactDetail')) {
    foreach ($entry in @($manifest.artifactDetail)) {
        if ($null -eq $entry) { continue }
        if (-not (Test-HasProperty -Object $entry -Name 'name')) { continue }
        $detailByName[[string]$entry.name] = $entry
    }
}

# ---- C3: measured claims must be true -------------------------------------
if ($null -eq $manifest) {
    Add-Check -Id 'C3' -Name 'measured claims' -Result 'skip' -Detail 'no manifest'
}
else {
    $c3Failures = New-Object 'System.Collections.Generic.List[string]'

    foreach ($name in $detailByName.Keys) {
        $entry = $detailByName[$name]
        if (-not (Test-HasProperty -Object $entry -Name 'measured')) { continue }
        if (-not [bool]$entry.measured) { continue }

        $path = Join-Path $evidenceRoot $name
        if (-not (Test-Path -LiteralPath $path)) {
            $c3Failures.Add("$name (file_missing)") | Out-Null
            continue
        }

        $data = Read-JsonFile -Path $path
        $assessment = Get-MeasuredAssessment -Data $data -RunId $runtimeRunId
        if (-not $assessment.Ok) {
            $c3Failures.Add("$name ($($assessment.Reason))") | Out-Null
        }
    }

    foreach ($failure in $c3Failures) {
        Add-Violation 'C3' "Artifact reports measured=true but is not measured: $failure"
    }

    if ($c3Failures.Count -eq 0) {
        Add-Check -Id 'C3' -Name 'measured claims' -Result 'pass'
    }
    else {
        Add-Check -Id 'C3' -Name 'measured claims' -Result 'fail' -Detail ($c3Failures -join ', ')
    }
}

# ---- C4: one run id across every artifact ---------------------------------
if ($null -eq $manifest) {
    Add-Check -Id 'C4' -Name 'run id consistency' -Result 'skip' -Detail 'no manifest'
}
else {
    $c4Failures = New-Object 'System.Collections.Generic.List[string]'

    foreach ($file in $artifactFiles) {
        $data = Read-JsonFile -Path $file.FullName
        if ($null -eq $data) { continue }
        if (-not (Test-HasProperty -Object $data -Name 'runId')) { continue }

        $artifactRunId = [string]$data.runId
        if ([string]::IsNullOrWhiteSpace($artifactRunId)) {
            # runId プロパティを持つなら値が入っていなければならない。空は
            # 「別 run の証跡が混在」ではなく「識別子が欠けた証跡」であり、どちらも
            # run の同一性を主張できないので違反にする。
            $c4Failures.Add("$($file.Name) runId=(empty)") | Out-Null
            continue
        }

        if ($artifactRunId -ne $runtimeRunId) {
            $c4Failures.Add("$($file.Name) runId=$artifactRunId") | Out-Null
        }
    }

    foreach ($failure in $c4Failures) {
        Add-Violation 'C4' "Artifact runId is empty or does not match runtimeRunId=$runtimeRunId : $failure"
    }

    if ($c4Failures.Count -eq 0) {
        Add-Check -Id 'C4' -Name 'run id consistency' -Result 'pass'
    }
    else {
        Add-Check -Id 'C4' -Name 'run id consistency' -Result 'fail' -Detail ($c4Failures -join ', ')
    }
}

# ---- C5: synthesized artifacts must not look measured ---------------------
$c5Failures = New-Object 'System.Collections.Generic.List[string]'

foreach ($file in $artifactFiles) {
    $data = Read-JsonFile -Path $file.FullName
    if ($null -eq $data) { continue }
    if (-not (Test-HasProperty -Object $data -Name 'synthesized')) { continue }
    if (-not [bool]$data.synthesized) { continue }

    $provenance = if (Test-HasProperty -Object $data -Name 'provenance') { [string]$data.provenance } else { '(missing)' }
    $status = if (Test-HasProperty -Object $data -Name 'status') { [string]$data.status } else { '(missing)' }

    if ($provenance -ne 'synthesized' -or $status -ne 'not_measured') {
        $c5Failures.Add("$($file.Name) provenance=$provenance status=$status") | Out-Null
    }
}

foreach ($failure in $c5Failures) {
    Add-Violation 'C5' "Synthesized artifact does not declare itself unmeasured: $failure"
}

if ($c5Failures.Count -eq 0) {
    Add-Check -Id 'C5' -Name 'synthesis laundering' -Result 'pass'
}
else {
    Add-Check -Id 'C5' -Name 'synthesis laundering' -Result 'fail' -Detail ($c5Failures -join ', ')
}

# ---- C6: scenarioRun needs a scenario behind it ---------------------------
if ($null -eq $manifest) {
    Add-Check -Id 'C6' -Name 'scenario declaration' -Result 'skip' -Detail 'no manifest'
}
else {
    $scenarioRun = (Test-HasProperty -Object $manifest -Name 'scenarioRun') -and [bool]$manifest.scenarioRun

    if (-not $scenarioRun) {
        Add-Check -Id 'C6' -Name 'scenario declaration' -Result 'skip' -Detail 'scenarioRun is not declared'
    }
    else {
        $c6Failures = New-Object 'System.Collections.Generic.List[string]'

        $scenarioId = if (Test-HasProperty -Object $manifest -Name 'scenarioId') { [string]$manifest.scenarioId } else { '' }
        if ([string]::IsNullOrWhiteSpace($scenarioId)) {
            $c6Failures.Add('scenarioId is missing') | Out-Null
        }

        foreach ($name in $scenarioArtifacts) {
            if (-not $detailByName.ContainsKey($name)) {
                $c6Failures.Add("$name is absent from artifactDetail") | Out-Null
                continue
            }

            $entry = $detailByName[$name]
            if (-not (Test-HasProperty -Object $entry -Name 'measured') -or -not [bool]$entry.measured) {
                $c6Failures.Add("$name is not declared measured") | Out-Null
                continue
            }

            $path = Join-Path $evidenceRoot $name
            if (-not (Test-Path -LiteralPath $path)) {
                $c6Failures.Add("$name file is missing") | Out-Null
                continue
            }

            $assessment = Get-MeasuredAssessment -Data (Read-JsonFile -Path $path) -RunId $runtimeRunId
            if (-not $assessment.Ok) {
                $c6Failures.Add("$name is not measured ($($assessment.Reason))") | Out-Null
            }
        }

        foreach ($failure in $c6Failures) {
            Add-Violation 'C6' "scenarioRun=true is not supported by the run: $failure"
        }

        if ($c6Failures.Count -eq 0) {
            Add-Check -Id 'C6' -Name 'scenario declaration' -Result 'pass'
        }
        else {
            Add-Check -Id 'C6' -Name 'scenario declaration' -Result 'fail' -Detail ($c6Failures -join ', ')
        }
    }
}

# ---- C7: manifest artifact list matches the disk --------------------------
if ($null -eq $manifest) {
    Add-Check -Id 'C7' -Name 'artifact list' -Result 'skip' -Detail 'no manifest'
}
else {
    $declared = @()
    if (Test-HasProperty -Object $manifest -Name 'artifacts') {
        $declared = @($manifest.artifacts | ForEach-Object { [string]$_ })
    }

    $onDisk = @($artifactFiles | ForEach-Object { $_.Name })

    $missingOnDisk = @($declared | Where-Object { $onDisk -notcontains $_ })
    $notDeclared = @($onDisk | Where-Object { $declared -notcontains $_ })

    foreach ($name in $missingOnDisk) {
        Add-Violation 'C7' "Manifest lists an artifact that is not on disk: $name"
    }

    foreach ($name in $notDeclared) {
        Add-Violation 'C7' "Artifact is on disk but missing from the manifest list: $name"
    }

    if ($missingOnDisk.Count -eq 0 -and $notDeclared.Count -eq 0) {
        Add-Check -Id 'C7' -Name 'artifact list' -Result 'pass'
    }
    else {
        Add-Check -Id 'C7' -Name 'artifact list' -Result 'fail' -Detail "missing=$($missingOnDisk -join ',') undeclared=$($notDeclared -join ',')"
    }
}

# ---- Report --------------------------------------------------------------
$report = [ordered]@{
    schema        = 'evidence_consistency_report_v1'
    runId         = $runtimeRunId
    evidenceRoot  = $evidenceRoot
    generatedAtNs = $nowNs
    checks        = $checks.ToArray()
    violations    = $violations.ToArray()
    ready         = ($violations.Count -eq 0)
}

if (Test-Path -LiteralPath $evidenceRoot -PathType Container) {
    $reportPath = Join-Path $evidenceRoot $reportName
    $report | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $reportPath -Encoding utf8NoBOM
    Write-Host "[INFO] evidence consistency report written: $reportPath"
}

if ($violations.Count -gt 0) {
    foreach ($violation in $violations) {
        Write-Host "[ERROR] $violation"
    }

    throw "Evidence consistency check failed. violations=$($violations.Count)"
}

Write-Host "[PASS] evidence consistency gate (C1-C7)"
