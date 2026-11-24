#requires -Version 7.0
<#
.SYNOPSIS
    Self-test for isr-verify-evidence-provenance.ps1 (B-11 A-2 / A-5).

.DESCRIPTION
    Builds fixture repositories under a temporary directory and runs the verifier
    as a child process against each one, so the test exercises exactly what CI
    runs (same script, same exit codes).

    Accepted cases:
      - full proof run whose required artifacts are measured by the runtime
      - Release scope (proofLevel=off) without HB in the required set
      - optional telemetry artifacts that are not measured but name a reason
      - live mode with a measured live_runtime_evidence.json

    Rejected cases:
      - seed provenance anywhere the gate requires a measurement
      - status=not_measured on a required artifact
      - a required artifact missing from artifactDetail
      - Release (proofLevel=off) that claims HB was measured
      - scenarioRun=true without the CI scenario reports
      - an optional artifact that is not measured and gives no reason
      - live mode whose live_runtime_evidence.json is a placeholder
#>
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$verifier = Join-Path $PSScriptRoot 'isr-verify-evidence-provenance.ps1'
$common = Join-Path $PSScriptRoot 'isr-verify-common.ps1'
foreach ($script in @($verifier, $common)) {
    if (-not (Test-Path $script)) { throw "required script not found: $script" }
}

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("evidence-provenance-selftest-" + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tempRoot | Out-Null

$script:failures = 0

function New-Fixture {
    param([string]$Name)
    $root = Join-Path $tempRoot $Name
    $scripts = Join-Path $root '.github\scripts'
    New-Item -ItemType Directory -Path $scripts -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $root 'evidence') -Force | Out-Null
    Copy-Item -Path $verifier -Destination $scripts
    Copy-Item -Path $common -Destination $scripts
    return $root
}

function Set-Manifest {
    param([string]$Root, [hashtable]$Manifest)
    $Manifest | ConvertTo-Json -Depth 20 | Set-Content -Path (Join-Path $Root 'evidence\evidence_manifest.json') -Encoding utf8NoBOM
}

function Set-Artifact {
    param([string]$Root, [string]$Name, [hashtable]$Body)
    $Body | ConvertTo-Json -Depth 20 | Set-Content -Path (Join-Path $Root "evidence\$Name") -Encoding utf8NoBOM
}

function Invoke-Verifier {
    param([string]$Root, [hashtable]$Environment = @{})

    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = (Get-Command pwsh).Source
    $psi.ArgumentList.Add('-NoProfile')
    $psi.ArgumentList.Add('-File')
    $psi.ArgumentList.Add((Join-Path $Root '.github\scripts\isr-verify-evidence-provenance.ps1'))
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    foreach ($key in $Environment.Keys) { $psi.Environment[$key] = [string]$Environment[$key] }

    $process = [System.Diagnostics.Process]::Start($psi)
    $stdout = $process.StandardOutput.ReadToEnd()
    $stderr = $process.StandardError.ReadToEnd()
    $process.WaitForExit()
    return [pscustomobject]@{ ExitCode = $process.ExitCode; Output = ($stdout + $stderr) }
}

function Assert-Case {
    param([string]$Name, [bool]$ExpectPass, [scriptblock]$Build, [hashtable]$Environment = @{})

    $root = New-Fixture -Name $Name
    & $Build $root
    $result = Invoke-Verifier -Root $root -Environment $Environment

    $passed = if ($ExpectPass) { $result.ExitCode -eq 0 } else { $result.ExitCode -ne 0 }
    if ($passed) {
        Write-Host ("[PASS] {0} (exit={1})" -f $Name, $result.ExitCode)
    } else {
        $script:failures++
        Write-Host ("[FAIL] {0} (exit={1}, expected {2})" -f $Name, $result.ExitCode, $(if ($ExpectPass) { 'pass' } else { 'reject' }))
        Write-Host ($result.Output.Trim())
    }
}

# ---- helper content -------------------------------------------------------
$runId = 'selftest-run'
$gen = 1700000000000000000

function New-Artifact {
    param([string]$Schema, [string]$Provenance = 'runtime', [string]$Status = 'ok', [bool]$WithRunMetadata = $true)
    $body = @{ schema = $Schema; provenance = $Provenance; status = $Status }
    if ($WithRunMetadata) {
        $body['runId'] = $runId
        $body['generatedAtNs'] = $gen
    }
    return $body
}

function New-Detail {
    param([string]$Name, [bool]$Measured, [string]$Provenance = 'runtime', [string]$Status = 'ok', [string]$Reason = '')
    return @{ name = $Name; source = 'runtime'; exists = $true; measured = $Measured; provenance = $Provenance; status = $Status; reason = $Reason }
}

function New-BaseManifest {
    param([string]$ProofLevel = 'full', [bool]$ScenarioRun = $false)
    return @{
        schema         = 'evidence_manifest_v1'
        generationMode = 'runtime'
        runtimeRunId   = $runId
        runId          = $runId
        generatedAtNs  = $gen
        buildMode      = 'CI'
        proofLevel     = $ProofLevel
        scenarioRun    = $ScenarioRun
        artifacts      = @()
        artifactDetail = @()
    }
}

$alwaysArtifacts = @(
    @{ name = 'closure_graph.json';        schema = 'closure_graph_v1' },
    @{ name = 'mutation_fault_trace.json'; schema = 'mutation_fault_trace_v1' },
    @{ name = 'retire_timeline.json';      schema = 'retire_timeline_v2' },
    @{ name = 'shutdown_trace.json';       schema = 'shutdown_trace_v4' }
)

function Add-AlwaysMeasured {
    param([string]$Root, [hashtable]$Manifest)
    foreach ($entry in $alwaysArtifacts) {
        Set-Artifact -Root $Root -Name $entry.name -Body (New-Artifact -Schema $entry.schema)
        $Manifest.artifacts += $entry.name
        $Manifest.artifactDetail += (New-Detail -Name $entry.name -Measured $true)
    }
}

function Add-HbMeasured {
    param([string]$Root, [hashtable]$Manifest)
    Set-Artifact -Root $Root -Name 'hb_graph_trace.json' -Body (New-Artifact -Schema 'hb_trace_v1')
    Set-Artifact -Root $Root -Name 'hb_violation_report.json' -Body (New-Artifact -Schema 'hb_violation_report_v1')
    $Manifest.artifacts += @('hb_graph_trace.json', 'hb_violation_report.json')
    $Manifest.artifactDetail += (New-Detail -Name 'hb_graph_trace.json' -Measured $true)
    $Manifest.artifactDetail += (New-Detail -Name 'hb_violation_report.json' -Measured $true)
}

# ---- accepted -------------------------------------------------------------
Assert-Case -Name 'pass-full-measured' -ExpectPass $true -Build {
    param($root)
    $m = New-BaseManifest -ProofLevel 'full'
    Add-AlwaysMeasured -Root $root -Manifest $m
    Add-HbMeasured -Root $root -Manifest $m
    Set-Manifest -Root $root -Manifest $m
}

Assert-Case -Name 'pass-release-scope' -ExpectPass $true -Build {
    param($root)
    $m = New-BaseManifest -ProofLevel 'off'
    Add-AlwaysMeasured -Root $root -Manifest $m
    Set-Manifest -Root $root -Manifest $m
}

Assert-Case -Name 'pass-optional-with-reason' -ExpectPass $true -Build {
    param($root)
    $m = New-BaseManifest -ProofLevel 'full'
    Add-AlwaysMeasured -Root $root -Manifest $m
    Add-HbMeasured -Root $root -Manifest $m
    Set-Artifact -Root $root -Name 'deferred_health.json' -Body @{ deferredCount = 0 }
    $m.artifacts += 'deferred_health.json'
    $m.artifactDetail += (New-Detail -Name 'deferred_health.json' -Measured $false -Provenance 'runtime' -Status 'not_measured' -Reason 'no telemetry snapshot was provided')
    Set-Manifest -Root $root -Manifest $m
}

Assert-Case -Name 'pass-live-measured' -ExpectPass $true -Build {
    param($root)
    $m = New-BaseManifest -ProofLevel 'full'
    Add-AlwaysMeasured -Root $root -Manifest $m
    Add-HbMeasured -Root $root -Manifest $m
    Set-Artifact -Root $root -Name 'live_runtime_evidence.json' -Body (New-Artifact -Schema 'live_runtime_evidence_v1')
    $m.artifacts += 'live_runtime_evidence.json'
    $m.artifactDetail += (New-Detail -Name 'live_runtime_evidence.json' -Measured $true)
    Set-Manifest -Root $root -Manifest $m
}

Assert-Case -Name 'pass-scenario-measured' -ExpectPass $true -Build {
    param($root)
    $m = New-BaseManifest -ProofLevel 'full' -ScenarioRun $true
    Add-AlwaysMeasured -Root $root -Manifest $m
    Add-HbMeasured -Root $root -Manifest $m
    foreach ($name in @('retire_latency_report.json', 'payload_tier_report.json')) {
        $schema = if ($name -like 'retire*') { 'retire_latency_report_v1' } else { 'payload_tier_report_v1' }
        Set-Artifact -Root $root -Name $name -Body (New-Artifact -Schema $schema)
        $m.artifacts += $name
        $m.artifactDetail += (New-Detail -Name $name -Measured $true)
    }
    Set-Manifest -Root $root -Manifest $m
}

# ---- rejected -------------------------------------------------------------
Assert-Case -Name 'fail-seed-provenance' -ExpectPass $false -Build {
    param($root)
    $m = New-BaseManifest -ProofLevel 'full'
    Add-AlwaysMeasured -Root $root -Manifest $m
    Add-HbMeasured -Root $root -Manifest $m
    Set-Artifact -Root $root -Name 'closure_graph.json' -Body (New-Artifact -Schema 'closure_graph_v1' -Provenance 'seed')
    Set-Manifest -Root $root -Manifest $m
}

Assert-Case -Name 'fail-status-not-measured' -ExpectPass $false -Build {
    param($root)
    $m = New-BaseManifest -ProofLevel 'full'
    Add-AlwaysMeasured -Root $root -Manifest $m
    Add-HbMeasured -Root $root -Manifest $m
    Set-Artifact -Root $root -Name 'retire_timeline.json' -Body (New-Artifact -Schema 'retire_timeline_v2' -Status 'not_measured')
    Set-Manifest -Root $root -Manifest $m
}

Assert-Case -Name 'fail-missing-detail' -ExpectPass $false -Build {
    param($root)
    $m = New-BaseManifest -ProofLevel 'full'
    Add-AlwaysMeasured -Root $root -Manifest $m
    Add-HbMeasured -Root $root -Manifest $m
    $m.artifactDetail = @($m.artifactDetail | Where-Object { $_.name -ne 'shutdown_trace.json' })
    Set-Manifest -Root $root -Manifest $m
}

Assert-Case -Name 'fail-release-hb-measured' -ExpectPass $false -Build {
    param($root)
    $m = New-BaseManifest -ProofLevel 'off'
    Add-AlwaysMeasured -Root $root -Manifest $m
    Add-HbMeasured -Root $root -Manifest $m
    Set-Manifest -Root $root -Manifest $m
}

Assert-Case -Name 'fail-scenario-missing-reports' -ExpectPass $false -Build {
    param($root)
    $m = New-BaseManifest -ProofLevel 'full' -ScenarioRun $true
    Add-AlwaysMeasured -Root $root -Manifest $m
    Add-HbMeasured -Root $root -Manifest $m
    Set-Manifest -Root $root -Manifest $m
}

Assert-Case -Name 'fail-optional-without-reason' -ExpectPass $false -Build {
    param($root)
    $m = New-BaseManifest -ProofLevel 'full'
    Add-AlwaysMeasured -Root $root -Manifest $m
    Add-HbMeasured -Root $root -Manifest $m
    Set-Artifact -Root $root -Name 'deferred_health.json' -Body @{ deferredCount = 0 }
    $m.artifacts += 'deferred_health.json'
    $m.artifactDetail += (New-Detail -Name 'deferred_health.json' -Measured $false -Provenance 'runtime' -Status 'not_measured' -Reason '')
    Set-Manifest -Root $root -Manifest $m
}

Assert-Case -Name 'fail-live-placeholder' -ExpectPass $false -Build {
    param($root)
    $m = New-BaseManifest -ProofLevel 'full'
    Add-AlwaysMeasured -Root $root -Manifest $m
    Add-HbMeasured -Root $root -Manifest $m
    Set-Artifact -Root $root -Name 'live_runtime_evidence.json' -Body (New-Artifact -Schema 'live_runtime_evidence_v1' -Status 'not_measured')
    $m.artifacts += 'live_runtime_evidence.json'
    $m.artifactDetail += (New-Detail -Name 'live_runtime_evidence.json' -Measured $false -Status 'not_measured' -Reason 'live run was not requested')
    Set-Manifest -Root $root -Manifest $m
}

Remove-Item -Path $tempRoot -Recurse -Force -ErrorAction SilentlyContinue

if ($script:failures -gt 0) {
    Write-Host ("FAILED: {0} case(s)" -f $script:failures)
    exit 1
}

Write-Host 'ALL CASES PASSED'
exit 0
