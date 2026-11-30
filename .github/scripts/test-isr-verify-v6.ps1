#requires -Version 7.0
<#
.SYNOPSIS
    Self-test for isr-verify-v6.ps1 accepting shutdown_trace v1 and v4.

.DESCRIPTION
    isr-verify-common.ps1 resolves the evidence directory from $PSScriptRoot, so the test copies the
    shared helper and the verifier into a temporary tree with the same layout:

        <temp>/.github/scripts/isr-verify-common.ps1
        <temp>/.github/scripts/isr-verify-v6.ps1
        <temp>/.github/scripts/isr-verify-v2.ps1     (single-schema regression)
        <temp>/evidence/shutdown_trace.json

    The repository evidence directory is never touched.

    Accepted cases:
      T1  v1 with verified=true and every sh counter at zero
      T2  v4 with transitionViolations=0 and verified=true

    Rejected cases:
      T3  v4 with verified=false
      T4  v4 with transitionViolations=1
      T5  v4 with sh3_pendingRetire=2
      T5b v4 with sh5_lateCallbackCount=1 while verified=true (contradictory input)
      T6  v4 without transitionViolations (the key is required by schema, not by presence)
      T7  an unknown schema
      T8  v4 without verified

    Regression cases (single-value -Schema callers must not change):
      R1  isr-verify-v2.ps1 passes and prints the same single schema in its PASS line
      R2  its schema-mismatch message carries no '|' separator
#>
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoScripts = $PSScriptRoot
$helper = Join-Path $repoScripts 'isr-verify-common.ps1'
$target = Join-Path $repoScripts 'isr-verify-v6.ps1'
$single = Join-Path $repoScripts 'isr-verify-v2.ps1'

foreach ($script in @($helper, $target, $single)) {
    if (-not (Test-Path -LiteralPath $script)) { throw "required script not found: $script" }
}

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('isr-verify-v6-selftest-' + [System.Guid]::NewGuid().ToString('N'))
$scriptDir = Join-Path $tempRoot '.github\scripts'
$evidenceDir = Join-Path $tempRoot 'evidence'
New-Item -ItemType Directory -Path $scriptDir -Force | Out-Null
New-Item -ItemType Directory -Path $evidenceDir -Force | Out-Null

foreach ($script in @($helper, $target, $single)) {
    Copy-Item -LiteralPath $script -Destination (Join-Path $scriptDir (Split-Path -Leaf $script))
}

$script:failures = 0

function Set-Json {
    param([string]$Path, [hashtable]$Body)
    $Body | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $Path -Encoding utf8NoBOM
}

# A shutdown_trace body that satisfies v6. Overrides are applied last so each case can break one thing.
function New-ShutdownTrace {
    param(
        [string]$Schema = 'shutdown_trace_v4',
        [switch]$NoVerified,
        [switch]$NoTransitionViolations,
        [bool]$Verified = $true,
        [long]$TransitionViolations = 0,
        [long]$Sh1 = 0,
        [long]$Sh2 = 0,
        [long]$Sh3 = 0,
        [long]$Sh4 = 0,
        [long]$Sh5 = 0,
        [long]$Sh6 = 0
    )

    $body = @{
        schema               = $Schema
        provenance           = 'runtime'
        phase                = 10
        phaseName            = 'ShutdownComplete'
        healthState          = 0
        healthStateName      = 'Healthy'
        blockingReason       = 'None'
        blockingReasonCode   = 0
        sh1_callbackCount    = $Sh1
        sh2_activeCrossfade  = $Sh2
        sh3_pendingRetire    = $Sh3
        sh4_observerCount    = $Sh4
        sh5_lateCallbackCount = $Sh5
        sh6_postStopEnqueueCount = $Sh6
    }

    if (-not $NoTransitionViolations) { $body['transitionViolations'] = $TransitionViolations }
    if (-not $NoVerified) { $body['verified'] = $Verified }
    return $body
}

function Invoke-Verifier {
    param([string]$ScriptName)

    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = (Get-Command pwsh).Source
    $psi.ArgumentList.Add('-NoProfile')
    $psi.ArgumentList.Add('-File')
    $psi.ArgumentList.Add((Join-Path $scriptDir $ScriptName))
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    $psi.WorkingDirectory = $tempRoot

    $process = [System.Diagnostics.Process]::Start($psi)
    $stdout = $process.StandardOutput.ReadToEnd()
    $stderr = $process.StandardError.ReadToEnd()
    $process.WaitForExit()
    return [pscustomobject]@{ ExitCode = $process.ExitCode; Output = ($stdout + $stderr) }
}

function Reset-Evidence {
    Get-ChildItem -LiteralPath $evidenceDir -File | Remove-Item -Force
}

function Assert-Case {
    param(
        [string]$Name,
        [bool]$ExpectPass,
        [string]$ExpectText = '',
        [string]$ForbidText = '',
        [scriptblock]$Build
    )

    Reset-Evidence
    & $Build

    $scriptName = if ($Name.StartsWith('R')) { 'isr-verify-v2.ps1' } else { 'isr-verify-v6.ps1' }
    $result = Invoke-Verifier -ScriptName $scriptName

    $problems = @()
    $passedExit = if ($ExpectPass) { $result.ExitCode -eq 0 } else { $result.ExitCode -ne 0 }
    if (-not $passedExit) {
        $problems += ('exit={0} expected={1}' -f $result.ExitCode, $(if ($ExpectPass) { 'pass' } else { 'reject' }))
    }
    if (-not [string]::IsNullOrEmpty($ExpectText) -and -not $result.Output.Contains($ExpectText)) {
        $problems += ('missing text: {0}' -f $ExpectText)
    }
    if (-not [string]::IsNullOrEmpty($ForbidText) -and $result.Output.Contains($ForbidText)) {
        $problems += ('unexpected text: {0}' -f $ForbidText)
    }

    if ($problems.Count -eq 0) {
        Write-Host ('[PASS] {0} (exit={1})' -f $Name, $result.ExitCode)
    }
    else {
        $script:failures++
        Write-Host ('[FAIL] {0}: {1}' -f $Name, ($problems -join '; '))
        Write-Host ($result.Output.Trim())
    }
}

# ---- accepted -------------------------------------------------------------

Assert-Case -Name 'T1-v1-verified' -ExpectPass $true -Build {
    Set-Json -Path (Join-Path $evidenceDir 'shutdown_trace.json') -Body (New-ShutdownTrace -Schema 'shutdown_trace_v1' -NoTransitionViolations)
}

Assert-Case -Name 'T2-v4-verified' -ExpectPass $true -Build {
    Set-Json -Path (Join-Path $evidenceDir 'shutdown_trace.json') -Body (New-ShutdownTrace)
}

# ---- rejected -------------------------------------------------------------

Assert-Case -Name 'T3-v4-unverified' -ExpectPass $false -ExpectText 'Shutdown FSM verification failed' -Build {
    Set-Json -Path (Join-Path $evidenceDir 'shutdown_trace.json') -Body (New-ShutdownTrace -Verified $false)
}

Assert-Case -Name 'T4-v4-transition-violations' -ExpectPass $false -ExpectText 'Shutdown transition violations detected' -Build {
    Set-Json -Path (Join-Path $evidenceDir 'shutdown_trace.json') -Body (New-ShutdownTrace -TransitionViolations 1)
}

Assert-Case -Name 'T5-v4-pending-retire' -ExpectPass $false -ExpectText 'Shutdown FSM verification failed' -Build {
    Set-Json -Path (Join-Path $evidenceDir 'shutdown_trace.json') -Body (New-ShutdownTrace -Verified $false -Sh3 2)
}

Assert-Case -Name 'T5b-v4-late-callback-contradiction' -ExpectPass $false -ExpectText 'Late callbacks detected after audio stop' -Build {
    Set-Json -Path (Join-Path $evidenceDir 'shutdown_trace.json') -Body (New-ShutdownTrace -Verified $true -Sh5 1)
}

Assert-Case -Name 'T6-v4-missing-transition-violations' -ExpectPass $false -ExpectText "Missing required property 'transitionViolations'" -Build {
    Set-Json -Path (Join-Path $evidenceDir 'shutdown_trace.json') -Body (New-ShutdownTrace -NoTransitionViolations)
}

Assert-Case -Name 'T7-unknown-schema' -ExpectPass $false -ExpectText 'expected=shutdown_trace_v1|shutdown_trace_v4' -Build {
    Set-Json -Path (Join-Path $evidenceDir 'shutdown_trace.json') -Body (New-ShutdownTrace -Schema 'shutdown_trace_v9')
}

Assert-Case -Name 'T8-v4-missing-verified' -ExpectPass $false -ExpectText "Missing required property 'verified'" -Build {
    Set-Json -Path (Join-Path $evidenceDir 'shutdown_trace.json') -Body (New-ShutdownTrace -NoVerified)
}

# ---- single-schema regression ---------------------------------------------

Assert-Case -Name 'R1-single-schema-pass' -ExpectPass $true -ForbidText 'schema=mutation_fault_trace_v1|' -Build {
    Set-Json -Path (Join-Path $evidenceDir 'mutation_fault_trace.json') -Body @{ schema = 'mutation_fault_trace_v1'; status = 'generated'; violations = 0 }
}

Assert-Case -Name 'R2-single-schema-message' -ExpectPass $false -ExpectText 'expected=mutation_fault_trace_v1 actual=mutation_fault_trace_v99' -ForbidText 'expected=mutation_fault_trace_v1|' -Build {
    Set-Json -Path (Join-Path $evidenceDir 'mutation_fault_trace.json') -Body @{ schema = 'mutation_fault_trace_v99'; status = 'generated'; violations = 0 }
}

Remove-Item -Path $tempRoot -Recurse -Force -ErrorAction SilentlyContinue

if ($script:failures -gt 0) {
    Write-Host ('FAILED: {0} case(s)' -f $script:failures)
    exit 1
}

Write-Host 'ALL CASES PASSED'
exit 0
