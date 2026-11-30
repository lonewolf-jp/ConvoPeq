#requires -Version 7.0
<#
.SYNOPSIS
    Self-test for isr-finalize-runtime-evidence.ps1.

.DESCRIPTION
    Builds one evidence directory per case in a temporary tree and runs the finalizer exactly the
    way isr-run-runtime-evidence.ps1 calls it. The repository evidence directory is never touched.

    Accepted cases:
      F1  a complete measured run: every artifact keeps its run id, artifactDetail marks all
          measured, and the per-run copy holds the manifest and every artifact
      F2  -ScenarioId given with measured scenario artifacts: scenarioRun=true and the
          consistency gate (C6) passes
      F3  an artifact omits generatedAtNs: the finalizer does not invent one, and the artifact is
          reported measured=false with reason=runtime_metadata_missing
      F4  a synthesized placeholder written by -AllowSynthesis: provenance=synthesized and
          status=not_measured survive into the per-run copy

    Rejected cases:
      F5  a required artifact is missing and -AllowSynthesis was not passed
      F6  an artifact carries another run's id
      F7  the manifest runtimeRunId is empty
      F8  the manifest runtimeRunId differs from -RunId
      F9  the manifest generationMode is seed
      F10 -ScenarioId given while a scenario artifact is not measured (C6 rejects)

    Regression guard:
      F11 synthesis never produces a truthy verdict field (no withinThreshold / verified on the
          synthesized placeholders), so v6 and v7 fail closed on them
      F12 an unattributed artifact is not marked measured
      F13 an artifact with status=not_measured is not marked measured

    Every case runs the finalizer as a child process, so an exception is an exit code rather than
    something that could be swallowed by the test.
#>
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$finalizer = Join-Path $PSScriptRoot 'isr-finalize-runtime-evidence.ps1'
$consistency = Join-Path $PSScriptRoot 'isr-verify-evidence-consistency.ps1'
foreach ($script in @($finalizer, $consistency)) {
    if (-not (Test-Path -LiteralPath $script)) { throw "required script not found: $script" }
}

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('isr-finalize-selftest-' + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tempRoot | Out-Null

$script:failures = 0
$gen = 1700000000000000000

function Set-Json {
    param([string]$Path, [hashtable]$Body)
    $Body | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $Path -Encoding utf8NoBOM
}

function New-Run {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string]$RunId,
        [string[]]$Drop = @(),
        [hashtable]$Override = @{},
        [hashtable]$ManifestOverride = @{},
        [switch]$OmitGeneratedAtNs
    )

    $dir = Join-Path $tempRoot $Name
    New-Item -ItemType Directory -Path $dir -Force | Out-Null

    $artifacts = [ordered]@{
        'closure_graph.json'         = @{ schema = 'closure_graph_v1'; provenance = 'runtime'; status = 'valid'; runId = $RunId; generatedAtNs = $gen }
        'mutation_fault_trace.json'  = @{ schema = 'mutation_fault_trace_v1'; provenance = 'runtime'; status = 'generated'; violations = 0; runId = $RunId; generatedAtNs = $gen }
        'hb_graph_trace.json'        = @{ schema = 'hb_trace_v1'; provenance = 'runtime'; eventCount = 0; events = @(); runId = $RunId; generatedAtNs = $gen }
        'hb_violation_report.json'   = @{ schema = 'hb_violation_report_v1'; provenance = 'runtime'; status = 'ok'; violations = @(); scenarioResults = @(); runId = $RunId; generatedAtNs = $gen }
        'retire_timeline.json'       = @{ schema = 'retire_timeline_v2'; provenance = 'runtime'; runId = $RunId; generatedAtNs = $gen }
        'shutdown_trace.json'        = @{ schema = 'shutdown_trace_v4'; provenance = 'runtime'; phase = 10; verified = $true; transitionViolations = 0; sh1_callbackCount = 0; sh2_activeCrossfade = 0; sh3_pendingRetire = 0; sh4_observerCount = 0; sh5_lateCallbackCount = 0; sh6_postStopEnqueueCount = 0; runId = $RunId; generatedAtNs = $gen }
        'retire_latency_report.json' = @{ schema = 'retire_latency_report_v1'; provenance = 'runtime'; status = 'measured'; withinThreshold = $true; runId = $RunId; generatedAtNs = $gen }
        'payload_tier_report.json'   = @{ schema = 'payload_tier_report_v1'; provenance = 'runtime'; status = 'generated'; families = @(); transitionObserved = $false; topologyPublishCount = 1; measurementComplete = $true; runId = $RunId; generatedAtNs = $gen }
        'runtime_budget_report.json' = @{ schema = 'runtime_budget_report_v1'; provenance = 'runtime'; artifactTotalBytes = 1; runId = $RunId; generatedAtNs = $gen }
        'recovery_trace.json'        = @{ schema = 'recovery_trace_v1'; provenance = 'runtime'; recoveryActions = @(); runId = $RunId; generatedAtNs = $gen }
    }

    foreach ($name in $Drop) { $artifacts.Remove($name) }
    foreach ($name in $Override.Keys) {
        if (-not $artifacts.Contains($name)) { continue }
        $body = @{}
        foreach ($k in $artifacts[$name].Keys) { $body[$k] = $artifacts[$name][$k] }
        foreach ($k in $Override[$name].Keys) { $body[$k] = $Override[$name][$k] }
        $artifacts[$name] = $body
    }
    if ($OmitGeneratedAtNs) {
        foreach ($name in @($artifacts.Keys)) { $artifacts[$name].Remove('generatedAtNs') }
    }

    foreach ($name in $artifacts.Keys) {
        Set-Json -Path (Join-Path $dir $name) -Body $artifacts[$name]
    }

    $manifest = @{
        schema         = 'evidence_manifest_v1'
        generationMode = 'runtime'
        runtimeRunId   = $RunId
        runId          = $RunId
        buildMode      = 'CI'
        proofLevel     = 'full'
        generatedAtNs  = $gen
        clockDomain    = 'unix-epoch-ns'
        artifacts      = @()
    }
    foreach ($k in $ManifestOverride.Keys) { $manifest[$k] = $ManifestOverride[$k] }
    Set-Json -Path (Join-Path $dir 'evidence_manifest.json') -Body $manifest

    return $dir
}

function Invoke-Finalize {
    param([string]$EvidenceRoot, [string]$RunId, [string[]]$ExtraArgs = @())

    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = (Get-Command pwsh).Source
    $psi.ArgumentList.Add('-NoProfile')
    $psi.ArgumentList.Add('-File')
    $psi.ArgumentList.Add($finalizer)
    $psi.ArgumentList.Add('-EvidenceRoot')
    $psi.ArgumentList.Add($EvidenceRoot)
    $psi.ArgumentList.Add('-RunId')
    $psi.ArgumentList.Add($RunId)
    foreach ($a in $ExtraArgs) { $psi.ArgumentList.Add($a) }
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false

    $process = [System.Diagnostics.Process]::Start($psi)
    $stdout = $process.StandardOutput.ReadToEnd()
    $stderr = $process.StandardError.ReadToEnd()
    $process.WaitForExit()
    return [pscustomobject]@{ ExitCode = $process.ExitCode; Output = ($stdout + $stderr) }
}

function Invoke-Consistency {
    param([string]$EvidenceRoot)

    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = (Get-Command pwsh).Source
    $psi.ArgumentList.Add('-NoProfile')
    $psi.ArgumentList.Add('-File')
    $psi.ArgumentList.Add($consistency)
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

function Add-Result {
    param([string]$Name, [bool]$Ok, [string]$Detail)
    if ($Ok) {
        Write-Host ("[PASS] {0} {1}" -f $Name, $Detail)
    }
    else {
        $script:failures++
        Write-Host ("[FAIL] {0} {1}" -f $Name, $Detail)
    }
}

function Get-Json {
    param([string]$Path)
    return (Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json)
}

# ---- F1: complete measured run --------------------------------------------
$f1Dir = New-Run -Name 'F1' -RunId 'run-f1'
$f1 = Invoke-Finalize -EvidenceRoot $f1Dir -RunId 'run-f1'
$f1Copy = Join-Path (Join-Path (Join-Path $f1Dir 'runs') 'run-f1') 'evidence'
$f1Manifest = if (Test-Path (Join-Path $f1Dir 'evidence_manifest.json')) { Get-Json -Path (Join-Path $f1Dir 'evidence_manifest.json') } else { $null }
$f1AllMeasured = $false
if ($null -ne $f1Manifest) {
    $unmeasured = @($f1Manifest.artifactDetail | Where-Object { -not [bool]$_.measured })
    $f1AllMeasured = ($unmeasured.Count -eq 0)
}
$f1CopyComplete = (Test-Path (Join-Path $f1Copy 'evidence_manifest.json')) -and
                  (Test-Path (Join-Path $f1Copy 'shutdown_trace.json')) -and
                  (Test-Path (Join-Path $f1Copy 'payload_tier_report.json'))
$f1Consistency = Invoke-Consistency -EvidenceRoot $f1Copy
Add-Result -Name 'F1-measured-run' -Ok ($f1.ExitCode -eq 0 -and $f1AllMeasured -and $f1CopyComplete -and $f1Consistency.ExitCode -eq 0) `
    -Detail ("exit={0} allMeasured={1} copy={2} consistency={3}" -f $f1.ExitCode, $f1AllMeasured, $f1CopyComplete, $f1Consistency.ExitCode)

# ---- F2: declared scenario with measured artifacts ------------------------
$f2Dir = New-Run -Name 'F2' -RunId 'run-f2'
$f2 = Invoke-Finalize -EvidenceRoot $f2Dir -RunId 'run-f2' -ExtraArgs @('-ScenarioId', 'scenario-declared')
$f2Manifest = Get-Json -Path (Join-Path (Join-Path (Join-Path (Join-Path $f2Dir 'runs') 'run-f2') 'evidence') 'evidence_manifest.json')
$f2Consistency = Invoke-Consistency -EvidenceRoot (Join-Path (Join-Path (Join-Path $f2Dir 'runs') 'run-f2') 'evidence')
Add-Result -Name 'F2-scenario-declared' -Ok ($f2.ExitCode -eq 0 -and [bool]$f2Manifest.scenarioRun -and [string]$f2Manifest.scenarioId -eq 'scenario-declared' -and $f2Consistency.ExitCode -eq 0) `
    -Detail ("scenarioRun={0} scenarioId={1} consistency={2}" -f $f2Manifest.scenarioRun, $f2Manifest.scenarioId, $f2Consistency.ExitCode)

# ---- F3: a missing generatedAtNs is not invented ---------------------------
# 収集側の時計で埋めると「測っていない時刻」を測った時刻として記録することになる。
# 埋めずに measured=false / reason=runtime_metadata_missing で落とすのが正しい。
$f3Dir = New-Run -Name 'F3' -RunId 'run-f3' -OmitGeneratedAtNs
$f3 = Invoke-Finalize -EvidenceRoot $f3Dir -RunId 'run-f3'
$f3Manifest = Get-Json -Path (Join-Path $f3Dir 'evidence_manifest.json')
$f3Detail = @($f3Manifest.artifactDetail | Where-Object { $_.name -eq 'shutdown_trace.json' })[0]
$f3Artifact = Get-Json -Path (Join-Path $f3Dir 'shutdown_trace.json')
$f3KeptMissing = -not ($f3Artifact.PSObject.Properties.Name -contains 'generatedAtNs')
Add-Result -Name 'F3-generatedAtNs-not-invented' -Ok ($f3.ExitCode -eq 0 -and $f3KeptMissing -and -not [bool]$f3Detail.measured -and [string]$f3Detail.reason -eq 'runtime_metadata_missing') `
    -Detail ("exit={0} keptMissing={1} measured={2} reason={3}" -f $f3.ExitCode, $f3KeptMissing, $f3Detail.measured, $f3Detail.reason)

# ---- F4: synthesized placeholder keeps its unmeasured identity ------------
$f4Dir = New-Run -Name 'F4' -RunId 'run-f4' -Drop @('closure_graph.json')
$f4 = Invoke-Finalize -EvidenceRoot $f4Dir -RunId 'run-f4' -ExtraArgs @('-AllowSynthesis')
$f4Synth = Get-Json -Path (Join-Path (Join-Path (Join-Path (Join-Path $f4Dir 'runs') 'run-f4') 'evidence') 'closure_graph.json')
$f4Detail = @((Get-Json -Path (Join-Path $f4Dir 'evidence_manifest.json')).artifactDetail | Where-Object { $_.name -eq 'closure_graph.json' })[0]
Add-Result -Name 'F4-synthesized-placeholder' -Ok ($f4.ExitCode -eq 0 -and [string]$f4Synth.provenance -eq 'synthesized' -and [string]$f4Synth.status -eq 'not_measured' -and -not [bool]$f4Detail.measured) `
    -Detail ("exit={0} provenance={1} status={2} measured={3}" -f $f4.ExitCode, $f4Synth.provenance, $f4Synth.status, $f4Detail.measured)

# ---- F5: missing artifact without -AllowSynthesis -------------------------
$f5Dir = New-Run -Name 'F5' -RunId 'run-f5' -Drop @('shutdown_trace.json')
$f5 = Invoke-Finalize -EvidenceRoot $f5Dir -RunId 'run-f5'
Add-Result -Name 'F5-missing-without-synthesis' -Ok ($f5.ExitCode -ne 0 -and $f5.Output -match 'missing required artifacts') `
    -Detail ("exit={0}" -f $f5.ExitCode)

# ---- F6: artifact from another run ---------------------------------------
$f6Dir = New-Run -Name 'F6' -RunId 'run-f6' -Override @{ 'hb_graph_trace.json' = @{ runId = 'run-other' } }
$f6 = Invoke-Finalize -EvidenceRoot $f6Dir -RunId 'run-f6'
$f6Artifact = Get-Json -Path (Join-Path $f6Dir 'hb_graph_trace.json')
Add-Result -Name 'F6-foreign-run-id' -Ok ($f6.ExitCode -ne 0 -and [string]$f6Artifact.runId -eq 'run-other') `
    -Detail ("exit={0} runId={1} (must not be reassigned)" -f $f6.ExitCode, $f6Artifact.runId)

# ---- F7: empty manifest runtimeRunId -------------------------------------
$f7Dir = New-Run -Name 'F7' -RunId 'run-f7' -ManifestOverride @{ runtimeRunId = '' }
$f7 = Invoke-Finalize -EvidenceRoot $f7Dir -RunId 'run-f7'
Add-Result -Name 'F7-empty-manifest-runid' -Ok ($f7.ExitCode -ne 0) -Detail ("exit={0}" -f $f7.ExitCode)

# ---- F8: manifest and -RunId disagree ------------------------------------
$f8Dir = New-Run -Name 'F8' -RunId 'run-f8' -ManifestOverride @{ runtimeRunId = 'run-somewhere-else' }
$f8 = Invoke-Finalize -EvidenceRoot $f8Dir -RunId 'run-f8'
Add-Result -Name 'F8-manifest-runid-mismatch' -Ok ($f8.ExitCode -ne 0) -Detail ("exit={0}" -f $f8.ExitCode)

# ---- F9: seed generation mode is not a strict runtime run ----------------
$f9Dir = New-Run -Name 'F9' -RunId 'run-f9' -ManifestOverride @{ generationMode = 'seed' }
$f9 = Invoke-Finalize -EvidenceRoot $f9Dir -RunId 'run-f9'
Add-Result -Name 'F9-seed-generation-mode' -Ok ($f9.ExitCode -ne 0) -Detail ("exit={0}" -f $f9.ExitCode)

# ---- F10: scenario declared while a scenario artifact is unmeasured ------
$f10Dir = New-Run -Name 'F10' -RunId 'run-f10' -Override @{
    'retire_latency_report.json' = @{ status = 'not_measured' }
    'payload_tier_report.json'   = @{ status = 'not_measured' }
}
$f10 = Invoke-Finalize -EvidenceRoot $f10Dir -RunId 'run-f10' -ExtraArgs @('-ScenarioId', 'scenario-unmeasured')
$f10Consistency = Invoke-Consistency -EvidenceRoot (Join-Path (Join-Path (Join-Path $f10Dir 'runs') 'run-f10') 'evidence')
Add-Result -Name 'F10-scenario-unmeasured' -Ok ($f10.ExitCode -eq 0 -and $f10Consistency.ExitCode -ne 0 -and $f10Consistency.Output -match 'C6') `
    -Detail ("finalize={0} consistency={1}" -f $f10.ExitCode, $f10Consistency.ExitCode)

# ---- F11: synthesized placeholders never carry a pass verdict -----------
$f11Dir = New-Run -Name 'F11' -RunId 'run-f11' -Drop @('shutdown_trace.json', 'retire_latency_report.json', 'hb_violation_report.json')
$null = Invoke-Finalize -EvidenceRoot $f11Dir -RunId 'run-f11' -ExtraArgs @('-AllowSynthesis')
$f11Shutdown = Get-Json -Path (Join-Path $f11Dir 'shutdown_trace.json')
$f11Latency = Get-Json -Path (Join-Path $f11Dir 'retire_latency_report.json')
$f11Hb = Get-Json -Path (Join-Path $f11Dir 'hb_violation_report.json')
$f11Clean = (-not ($f11Shutdown.PSObject.Properties.Name -contains 'verified')) -and
            (-not ($f11Latency.PSObject.Properties.Name -contains 'withinThreshold')) -and
            ([string]$f11Hb.status -eq 'not_measured')
Add-Result -Name 'F11-no-pass-verdict' -Ok $f11Clean -Detail ("shutdown.verified={0} latency.withinThreshold={1} hb.status={2}" -f `
            ($f11Shutdown.PSObject.Properties.Name -contains 'verified'), ($f11Latency.PSObject.Properties.Name -contains 'withinThreshold'), $f11Hb.status)

# ---- F12: an unattributed artifact is not a measurement -------------------
# provenance=runtime だけが「測定主体が書いた」の申告である。unattributed を measured に
# してはいけない（収集側が付けた識別子は測定の主張ではない）。
$f12Dir = New-Run -Name 'F12' -RunId 'run-f12' -Override @{
    'hb_graph_trace.json' = @{ provenance = 'unattributed' }
}
$f12 = Invoke-Finalize -EvidenceRoot $f12Dir -RunId 'run-f12'
$f12Detail = @((Get-Json -Path (Join-Path $f12Dir 'evidence_manifest.json')).artifactDetail | Where-Object { $_.name -eq 'hb_graph_trace.json' })[0]
Add-Result -Name 'F12-unattributed-not-measured' -Ok ($f12.ExitCode -eq 0 -and -not [bool]$f12Detail.measured -and [string]$f12Detail.reason -eq 'provenance_unattributed') `
    -Detail ("measured={0} reason={1}" -f $f12Detail.measured, $f12Detail.reason)

# ---- F13: status=not_measured on a runtime artifact is not a measurement --
$f13Dir = New-Run -Name 'F13' -RunId 'run-f13' -Override @{
    'retire_latency_report.json' = @{ status = 'not_measured' }
}
$f13 = Invoke-Finalize -EvidenceRoot $f13Dir -RunId 'run-f13'
$f13Detail = @((Get-Json -Path (Join-Path $f13Dir 'evidence_manifest.json')).artifactDetail | Where-Object { $_.name -eq 'retire_latency_report.json' })[0]
Add-Result -Name 'F13-not-measured-status' -Ok ($f13.ExitCode -eq 0 -and -not [bool]$f13Detail.measured -and [string]$f13Detail.reason -eq 'status_not_measured') `
    -Detail ("measured={0} reason={1}" -f $f13Detail.measured, $f13Detail.reason)

Remove-Item -Path $tempRoot -Recurse -Force -ErrorAction SilentlyContinue

if ($script:failures -gt 0) {
    Write-Host ("FAILED: {0} case(s)" -f $script:failures)
    exit 1
}

Write-Host 'ALL CASES PASSED'
exit 0
