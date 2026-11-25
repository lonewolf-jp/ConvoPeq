#requires -Version 7.0
<#
.SYNOPSIS
    Self-test for isr-verify-evidence-consistency.ps1 (B-11 stage 1 S1-1).

.DESCRIPTION
    Builds one evidence directory per case and runs the verifier as a child process, so the test
    exercises exactly what the tier runner calls.

    Accepted cases:
      T1  every declared artifact is measured and carries one run id
      T7  scenarioRun=false with measured scenario artifacts (execution and measurement are independent)
      T10 shutdown_trace.json as v4 (the measured emitter)
      T12 an unknown schema that is measured (the check is not a schema registry)

    Rejected cases:
      T2  an artifact from another run (mixed run ids)
      T3  measured=true while the artifact is seed
      T4  synthesized=true while the artifact claims to be a measurement
      T5  scenarioRun=true without a scenario id
      T6  scenarioRun=true while a scenario artifact is not measured
      T8  a file that the manifest does not list
      T9  an empty directory
      T13 an artifact whose runId property is present but empty

    T11 runs the provenance verifier on the same fixtures and requires both scripts to agree on
    the measured outcome, so the shared rule cannot drift between them.
#>
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$verifier = Join-Path $PSScriptRoot 'isr-verify-evidence-consistency.ps1'
$provenanceVerifier = Join-Path $PSScriptRoot 'isr-verify-evidence-provenance.ps1'
$common = Join-Path $PSScriptRoot 'isr-verify-common.ps1'

foreach ($script in @($verifier, $provenanceVerifier, $common)) {
    if (-not (Test-Path -LiteralPath $script)) { throw "required script not found: $script" }
}

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("evidence-consistency-selftest-" + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tempRoot | Out-Null

$script:failures = 0
$runId = 'consistency-run'
$gen = 1700000000000000000

function New-EvidenceDir {
    param([string]$Name)
    $dir = Join-Path $tempRoot $Name
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    return $dir
}

function Set-Json {
    param([string]$Path, [hashtable]$Body)
    $Body | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $Path -Encoding utf8NoBOM
}

function New-Artifact {
    param(
        [string]$Schema,
        [string]$Provenance = 'runtime',
        [string]$Status = 'generated',
        [string]$ArtifactRunId = $runId,
        [switch]$NoRunId,
        [switch]$Synthesized
    )

    $body = @{ schema = $Schema; provenance = $Provenance; status = $Status; generatedAtNs = $gen }
    if (-not $NoRunId) { $body['runId'] = $ArtifactRunId }
    if ($Synthesized) { $body['synthesized'] = $true }
    return $body
}

function New-Detail {
    param(
        [string]$Name,
        [bool]$Measured = $true,
        [string]$Provenance = 'runtime',
        [string]$Status = 'generated'
    )

    return @{ name = $Name; source = 'runtime'; exists = $true; measured = $Measured; provenance = $Provenance; status = $Status; reason = '' }
}

function New-Manifest {
    param(
        [bool]$ScenarioRun = $false,
        [string]$ScenarioId = '',
        [string[]]$Artifacts = @(),
        [object[]]$Detail = @()
    )

    $body = @{
        schema         = 'evidence_manifest_v1'
        generationMode = 'runtime'
        runtimeRunId   = $runId
        runId          = $runId
        buildMode      = 'CI'
        proofLevel     = 'full'
        generatedAtNs  = $gen
        scenarioRun    = $ScenarioRun
        artifacts      = @($Artifacts)
        artifactDetail = @($Detail)
    }

    if (-not [string]::IsNullOrWhiteSpace($ScenarioId)) { $body['scenarioId'] = $ScenarioId }
    return $body
}

# Writes the four base artifacts and returns manifest pieces for them.
function Add-BaseArtifacts {
    param([string]$Dir, [hashtable]$Manifest)

    $base = @(
        @{ name = 'closure_graph.json';        schema = 'closure_graph_v1' },
        @{ name = 'mutation_fault_trace.json'; schema = 'mutation_fault_trace_v1' },
        @{ name = 'retire_timeline.json';      schema = 'retire_timeline_v2' },
        @{ name = 'shutdown_trace.json';       schema = 'shutdown_trace_v1' }
    )

    foreach ($item in $base) {
        Set-Json -Path (Join-Path $Dir $item.name) -Body (New-Artifact -Schema $item.schema)
        $Manifest.artifacts += $item.name
        $Manifest.artifactDetail += (New-Detail -Name $item.name)
    }

    return $Manifest
}

function Invoke-Consistency {
    param([string]$EvidenceRoot)

    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = (Get-Command pwsh).Source
    $psi.ArgumentList.Add('-NoProfile')
    $psi.ArgumentList.Add('-File')
    $psi.ArgumentList.Add($verifier)
    $psi.ArgumentList.Add('-EvidenceRoot')
    $psi.ArgumentList.Add($EvidenceRoot)
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false

    $process = [System.Diagnostics.Process]::Start($psi)
    $stdout = $process.StandardOutput.ReadToEnd()
    $stderr = $process.StandardError.ReadToEnd()
    $process.WaitForExit()
    return [pscustomobject]@{ ExitCode = $process.ExitCode; Output = ($stdout + $stderr) }
}

function Assert-Case {
    param([string]$Name, [bool]$ExpectPass, [scriptblock]$Build)

    $dir = New-EvidenceDir -Name $Name
    & $Build $dir
    $result = Invoke-Consistency -EvidenceRoot $dir

    $passed = if ($ExpectPass) { $result.ExitCode -eq 0 } else { $result.ExitCode -ne 0 }
    if ($passed) {
        Write-Host ("[PASS] {0} (exit={1})" -f $Name, $result.ExitCode)
    }
    else {
        $script:failures++
        Write-Host ("[FAIL] {0} (exit={1}, expected {2})" -f $Name, $result.ExitCode, $(if ($ExpectPass) { 'pass' } else { 'reject' }))
        Write-Host ($result.Output.Trim())
    }
}

# ---- accepted -------------------------------------------------------------
Assert-Case -Name 'T1-all-measured' -ExpectPass $true -Build {
    param($dir)
    $m = New-Manifest
    $m = Add-BaseArtifacts -Dir $dir -Manifest $m
    Set-Json -Path (Join-Path $dir 'evidence_manifest.json') -Body $m
}

Assert-Case -Name 'T7-scenario-not-declared-but-measured' -ExpectPass $true -Build {
    param($dir)
    $m = New-Manifest -ScenarioRun $false
    $m = Add-BaseArtifacts -Dir $dir -Manifest $m
    foreach ($name in @('retire_latency_report.json', 'payload_tier_report.json')) {
        $schema = if ($name -like 'retire*') { 'retire_latency_report_v1' } else { 'payload_tier_report_v1' }
        Set-Json -Path (Join-Path $dir $name) -Body (New-Artifact -Schema $schema)
        $m.artifacts += $name
        $m.artifactDetail += (New-Detail -Name $name)
    }
    Set-Json -Path (Join-Path $dir 'evidence_manifest.json') -Body $m
}

Assert-Case -Name 'T10-shutdown-trace-v4' -ExpectPass $true -Build {
    param($dir)
    $m = New-Manifest
    $m = Add-BaseArtifacts -Dir $dir -Manifest $m
    Set-Json -Path (Join-Path $dir 'shutdown_trace.json') -Body (New-Artifact -Schema 'shutdown_trace_v4')
    Set-Json -Path (Join-Path $dir 'evidence_manifest.json') -Body $m
}

Assert-Case -Name 'T12-unknown-schema-measured' -ExpectPass $true -Build {
    param($dir)
    $m = New-Manifest
    $m = Add-BaseArtifacts -Dir $dir -Manifest $m
    Set-Json -Path (Join-Path $dir 'future_artifact.json') -Body (New-Artifact -Schema 'future_artifact_v9')
    $m.artifacts += 'future_artifact.json'
    $m.artifactDetail += (New-Detail -Name 'future_artifact.json')
    Set-Json -Path (Join-Path $dir 'evidence_manifest.json') -Body $m
}

# ---- rejected -------------------------------------------------------------
Assert-Case -Name 'T2-mixed-run-id' -ExpectPass $false -Build {
    param($dir)
    $m = New-Manifest
    $m = Add-BaseArtifacts -Dir $dir -Manifest $m
    Set-Json -Path (Join-Path $dir 'mutation_fault_trace.json') -Body (New-Artifact -Schema 'mutation_fault_trace_v1' -ArtifactRunId 'another-run')
    Set-Json -Path (Join-Path $dir 'evidence_manifest.json') -Body $m
}

Assert-Case -Name 'T3-measured-claim-on-seed' -ExpectPass $false -Build {
    param($dir)
    $m = New-Manifest
    $m = Add-BaseArtifacts -Dir $dir -Manifest $m
    Set-Json -Path (Join-Path $dir 'closure_graph.json') -Body (New-Artifact -Schema 'closure_graph_v1' -Provenance 'seed' -Status 'generated')
    Set-Json -Path (Join-Path $dir 'evidence_manifest.json') -Body $m
}

Assert-Case -Name 'T4-synthesized-claims-measured' -ExpectPass $false -Build {
    param($dir)
    $m = New-Manifest
    $m = Add-BaseArtifacts -Dir $dir -Manifest $m
    Set-Json -Path (Join-Path $dir 'closure_graph.json') -Body (New-Artifact -Schema 'closure_graph_v1' -Synthesized)
    Set-Json -Path (Join-Path $dir 'evidence_manifest.json') -Body $m
}

Assert-Case -Name 'T5-scenario-without-id' -ExpectPass $false -Build {
    param($dir)
    $m = New-Manifest -ScenarioRun $true
    $m = Add-BaseArtifacts -Dir $dir -Manifest $m
    foreach ($name in @('retire_latency_report.json', 'payload_tier_report.json')) {
        $schema = if ($name -like 'retire*') { 'retire_latency_report_v1' } else { 'payload_tier_report_v1' }
        Set-Json -Path (Join-Path $dir $name) -Body (New-Artifact -Schema $schema)
        $m.artifacts += $name
        $m.artifactDetail += (New-Detail -Name $name)
    }
    Set-Json -Path (Join-Path $dir 'evidence_manifest.json') -Body $m
}

Assert-Case -Name 'T6-scenario-artifact-not-measured' -ExpectPass $false -Build {
    param($dir)
    $m = New-Manifest -ScenarioRun $true -ScenarioId 'scenario-1'
    $m = Add-BaseArtifacts -Dir $dir -Manifest $m
    foreach ($name in @('retire_latency_report.json', 'payload_tier_report.json')) {
        $schema = if ($name -like 'retire*') { 'retire_latency_report_v1' } else { 'payload_tier_report_v1' }
        $measured = ($name -like 'retire*')
        Set-Json -Path (Join-Path $dir $name) -Body (New-Artifact -Schema $schema -Status $(if ($measured) { 'generated' } else { 'not_measured' }))
        $m.artifacts += $name
        $m.artifactDetail += (New-Detail -Name $name -Measured $measured -Status $(if ($measured) { 'generated' } else { 'not_measured' }))
    }
    Set-Json -Path (Join-Path $dir 'evidence_manifest.json') -Body $m
}

Assert-Case -Name 'T8-undeclared-file' -ExpectPass $false -Build {
    param($dir)
    $m = New-Manifest
    $m = Add-BaseArtifacts -Dir $dir -Manifest $m
    Set-Json -Path (Join-Path $dir 'stray.json') -Body (New-Artifact -Schema 'stray_v1')
    Set-Json -Path (Join-Path $dir 'evidence_manifest.json') -Body $m
}

Assert-Case -Name 'T9-empty-directory' -ExpectPass $false -Build {
    param($dir)
    # 意図的に何も書かない。
    $null = $dir
}

Assert-Case -Name 'T13-empty-run-id' -ExpectPass $false -Build {
    param($dir)
    $m = New-Manifest
    $m = Add-BaseArtifacts -Dir $dir -Manifest $m
    # runId プロパティは持つが値が空。measured=false にして C3 ではなく C4 だけが
    # 反応する形にする。
    Set-Json -Path (Join-Path $dir 'mutation_fault_trace.json') -Body (New-Artifact -Schema 'mutation_fault_trace_v1' -ArtifactRunId '')
    $m.artifactDetail = @($m.artifactDetail | Where-Object { $_.name -ne 'mutation_fault_trace.json' })
    $m.artifactDetail += (New-Detail -Name 'mutation_fault_trace.json' -Measured $false -Status 'not_measured')
    Set-Json -Path (Join-Path $dir 'evidence_manifest.json') -Body $m
}

# ---- T11: the measured rule must agree with the provenance verifier -------
function New-ProvenanceFixture {
    param([string]$Name)
    $root = Join-Path $tempRoot $Name
    $scripts = Join-Path $root '.github\scripts'
    New-Item -ItemType Directory -Path $scripts -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $root 'evidence') -Force | Out-Null
    Copy-Item -Path $provenanceVerifier -Destination $scripts
    Copy-Item -Path $common -Destination $scripts
    return $root
}

function Set-ProvenanceRun {
    param([string]$Root, [switch]$DropClosureFile)

    $evidence = Join-Path $Root 'evidence'
    $m = New-Manifest
    $m = Add-BaseArtifacts -Dir $evidence -Manifest $m

    foreach ($name in @('hb_graph_trace.json', 'hb_violation_report.json')) {
        $schema = if ($name -like 'hb_graph*') { 'hb_trace_v1' } else { 'hb_violation_report_v1' }
        Set-Json -Path (Join-Path $evidence $name) -Body (New-Artifact -Schema $schema)
        $m.artifacts += $name
        $m.artifactDetail += (New-Detail -Name $name)
    }

    if ($DropClosureFile) {
        Remove-Item -LiteralPath (Join-Path $evidence 'closure_graph.json') -Force
    }

    Set-Json -Path (Join-Path $evidence 'evidence_manifest.json') -Body $m
}

function Invoke-Provenance {
    param([string]$Root)

    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = (Get-Command pwsh).Source
    $psi.ArgumentList.Add('-NoProfile')
    $psi.ArgumentList.Add('-File')
    $psi.ArgumentList.Add((Join-Path $Root '.github\scripts\isr-verify-evidence-provenance.ps1'))
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false

    $process = [System.Diagnostics.Process]::Start($psi)
    $stdout = $process.StandardOutput.ReadToEnd()
    $stderr = $process.StandardError.ReadToEnd()
    $process.WaitForExit()
    return [pscustomobject]@{ ExitCode = $process.ExitCode; Output = ($stdout + $stderr) }
}

function Assert-Agreement {
    param([string]$Name, [scriptblock]$Build, [bool]$ExpectPass)

    $root = New-ProvenanceFixture -Name $Name
    & $Build $root

    $provenance = Invoke-Provenance -Root $root
    $consistency = Invoke-Consistency -EvidenceRoot (Join-Path $root 'evidence')

    $provenanceOk = ($provenance.ExitCode -eq 0)
    $consistencyOk = ($consistency.ExitCode -eq 0)
    $expectedOk = $ExpectPass

    if ($provenanceOk -eq $consistencyOk -and $provenanceOk -eq $expectedOk) {
        Write-Host ("[PASS] {0} (both exit={1})" -f $Name, $provenance.ExitCode)
    }
    else {
        $script:failures++
        Write-Host ("[FAIL] {0} provenance={1} consistency={2} expected={3}" -f $Name, $provenance.ExitCode, $consistency.ExitCode, $(if ($ExpectPass) { 'pass' } else { 'reject' }))
        Write-Host '--- provenance'
        Write-Host ($provenance.Output.Trim())
        Write-Host '--- consistency'
        Write-Host ($consistency.Output.Trim())
    }
}

Assert-Agreement -Name 'T11a-all-measured' -ExpectPass $true -Build {
    param($root)
    Set-ProvenanceRun -Root $root
}

Assert-Agreement -Name 'T11b-seed-artifact' -ExpectPass $false -Build {
    param($root)
    Set-ProvenanceRun -Root $root
    Set-Json -Path (Join-Path $root 'evidence\closure_graph.json') -Body (New-Artifact -Schema 'closure_graph_v1' -Provenance 'seed')
}

Assert-Agreement -Name 'T11c-placeholder-status' -ExpectPass $false -Build {
    param($root)
    Set-ProvenanceRun -Root $root
    Set-Json -Path (Join-Path $root 'evidence\retire_timeline.json') -Body (New-Artifact -Schema 'retire_timeline_v2' -Status 'not_measured')
}

Assert-Agreement -Name 'T11d-missing-required-file' -ExpectPass $false -Build {
    param($root)
    Set-ProvenanceRun -Root $root -DropClosureFile
}

Remove-Item -Path $tempRoot -Recurse -Force -ErrorAction SilentlyContinue

if ($script:failures -gt 0) {
    Write-Host ("FAILED: {0} case(s)" -f $script:failures)
    exit 1
}

Write-Host 'ALL CASES PASSED'
exit 0
