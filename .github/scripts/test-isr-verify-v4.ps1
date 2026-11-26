#requires -Version 7.0
<#
.SYNOPSIS
    Self-test for isr-verify-v4.ps1 (payload tier family contract).

.DESCRIPTION
    isr-verify-common.ps1 resolves the evidence directory from $PSScriptRoot, so the test copies the
    shared helper and the verifier into a temporary tree with the same layout:

        <temp>/.github/scripts/isr-verify-common.ps1
        <temp>/.github/scripts/isr-verify-v4.ps1
        <temp>/evidence/payload_tier_report.json

    The repository evidence directory is never touched.

    Accepted cases:
      T1  activeNode only (transitionObserved=false)
      T2  transition observed with fadingNode and transitionNext
      T3  status=ok (legacy allowance kept by the contract)

    Rejected cases:
      T4  status=not_measured
      T5  unknown family
      T6  unknown tier
      T7  retireSlot family
      T8  MutableAuthority tier
      T9  transitionObserved=true without fadingNode
      T10 transitionObserved=false with fadingNode
      T11 transitionObserved=true without the transition families
      T12 topologyPublishCount>=1 with activeNode.observations=0
      T13 topologyPublishCount>=1 without activeNode
      T14 violations>0
      T15 violations missing
      T16 duplicate family
      T17 activeNode with the wrong tier
      T18 observations missing
#>
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoScripts = $PSScriptRoot
$helper = Join-Path $repoScripts 'isr-verify-common.ps1'
$target = Join-Path $repoScripts 'isr-verify-v4.ps1'

foreach ($script in @($helper, $target)) {
    if (-not (Test-Path -LiteralPath $script)) { throw "required script not found: $script" }
}

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('isr-verify-v4-selftest-' + [System.Guid]::NewGuid().ToString('N'))
$scriptDir = Join-Path $tempRoot '.github\scripts'
$evidenceDir = Join-Path $tempRoot 'evidence'
New-Item -ItemType Directory -Path $scriptDir -Force | Out-Null
New-Item -ItemType Directory -Path $evidenceDir -Force | Out-Null

foreach ($script in @($helper, $target)) {
    Copy-Item -LiteralPath $script -Destination (Join-Path $scriptDir (Split-Path -Leaf $script))
}

$script:failures = 0

function Set-Json {
    param([string]$Path, [hashtable]$Body)
    $Body | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $Path -Encoding utf8NoBOM
}

function New-PayloadTierReport {
    param(
        [string]$Status = 'generated',
        [bool]$TransitionObserved = $false,
        [long]$TopologyPublishCount = 1,
        [long]$Violations = 0,
        [array]$Families = @(
            @{ name = 'activeNode'; tier = 'InlineImmutable'; observations = 1 }
        ),
        [switch]$NoViolations,
        [switch]$NoTopologyPublishCount,
        [switch]$NoTransitionObserved
    )

    $body = @{
        artifact     = 'payload_tier_report.json'
        schema       = 'payload_tier_report_v1'
        provenance   = 'runtime'
        status       = $Status
        runId        = 'v4-selftest'
        generatedAtNs = 1
        families     = $Families
    }

    if (-not $NoTransitionObserved) { $body['transitionObserved'] = $TransitionObserved }
    if (-not $NoTopologyPublishCount) { $body['topologyPublishCount'] = $TopologyPublishCount }
    if (-not $NoViolations) { $body['violations'] = $Violations }

    return $body
}

function Invoke-Verifier {
    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = (Get-Command pwsh).Source
    $psi.ArgumentList.Add('-NoProfile')
    $psi.ArgumentList.Add('-File')
    $psi.ArgumentList.Add((Join-Path $scriptDir 'isr-verify-v4.ps1'))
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

function Assert-Case {
    param(
        [string]$Name,
        [bool]$ExpectPass,
        [string]$ExpectText = '',
        [scriptblock]$Build
    )

    Get-ChildItem -LiteralPath $evidenceDir -File | Remove-Item -Force
    & $Build

    $result = Invoke-Verifier

    $problems = @()
    $passedExit = if ($ExpectPass) { $result.ExitCode -eq 0 } else { $result.ExitCode -ne 0 }
    if (-not $passedExit) {
        $problems += ('exit={0} expected={1}' -f $result.ExitCode, $(if ($ExpectPass) { 'pass' } else { 'reject' }))
    }
    if (-not [string]::IsNullOrEmpty($ExpectText) -and -not $result.Output.Contains($ExpectText)) {
        $problems += ('missing text: {0}' -f $ExpectText)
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

$reportPath = Join-Path $evidenceDir 'payload_tier_report.json'

# ---- accepted -------------------------------------------------------------

Assert-Case -Name 'T1-active-only' -ExpectPass $true -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport)
}

Assert-Case -Name 'T2-transition' -ExpectPass $true -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -TransitionObserved $true -Families @(
        @{ name = 'activeNode'; tier = 'InlineImmutable'; observations = 1 }
        @{ name = 'fadingNode'; tier = 'ImmutableShared'; observations = 1 }
        @{ name = 'transitionNext'; tier = 'ImmutableShared'; observations = 1 }
    ))
}

Assert-Case -Name 'T3-status-ok' -ExpectPass $true -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Status 'ok')
}

# ---- rejected -------------------------------------------------------------

Assert-Case -Name 'T4-not-measured' -ExpectPass $false -ExpectText 'status' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Status 'not_measured')
}

Assert-Case -Name 'T5-unknown-family' -ExpectPass $false -ExpectText 'Unknown payload tier family' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Families @(
        @{ name = 'activeNode'; tier = 'InlineImmutable'; observations = 1 }
        @{ name = 'retiredNode'; tier = 'ImmutableShared'; observations = 1 }
    ))
}

Assert-Case -Name 'T6-unknown-tier' -ExpectPass $false -ExpectText 'Payload tier mismatch' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Families @(
        @{ name = 'activeNode'; tier = 'UnknownTier'; observations = 1 }
    ))
}

Assert-Case -Name 'T7-retire-slot' -ExpectPass $false -ExpectText 'Obsolete payload tier family' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Families @(
        @{ name = 'activeNode'; tier = 'InlineImmutable'; observations = 1 }
        @{ name = 'retireSlot'; tier = 'ImmutableShared'; observations = 1 }
    ))
}

Assert-Case -Name 'T8-mutable-authority' -ExpectPass $false -ExpectText 'Forbidden payload tier value' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Families @(
        @{ name = 'activeNode'; tier = 'MutableAuthority'; observations = 1 }
    ))
}

Assert-Case -Name 'T9-transition-without-fading' -ExpectPass $false -ExpectText 'fadingNode' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -TransitionObserved $true -Families @(
        @{ name = 'activeNode'; tier = 'InlineImmutable'; observations = 1 }
        @{ name = 'transitionNext'; tier = 'ImmutableShared'; observations = 1 }
    ))
}

Assert-Case -Name 'T10-fading-without-transition' -ExpectPass $false -ExpectText 'Unexpected payload tier family' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -TransitionObserved $false -Families @(
        @{ name = 'activeNode'; tier = 'InlineImmutable'; observations = 1 }
        @{ name = 'fadingNode'; tier = 'ImmutableShared'; observations = 1 }
    ))
}

Assert-Case -Name 'T11-transition-roles-missing' -ExpectPass $false -ExpectText 'Missing payload tier family' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -TransitionObserved $true -Families @(
        @{ name = 'activeNode'; tier = 'InlineImmutable'; observations = 1 }
    ))
}

Assert-Case -Name 'T12-zero-active-observations' -ExpectPass $false -ExpectText 'activeNode.observations' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Families @(
        @{ name = 'activeNode'; tier = 'InlineImmutable'; observations = 0 }
    ))
}

Assert-Case -Name 'T13-missing-active' -ExpectPass $false -ExpectText 'Missing payload tier family' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -TopologyPublishCount 2 -Families @(
        @{ name = 'fadingNode'; tier = 'ImmutableShared'; observations = 1 }
        @{ name = 'transitionNext'; tier = 'ImmutableShared'; observations = 1 }
    ) -TransitionObserved $true)
}

Assert-Case -Name 'T14-violations' -ExpectPass $false -ExpectText 'violations' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Violations 1)
}

Assert-Case -Name 'T15-violations-missing' -ExpectPass $false -ExpectText 'violations' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -NoViolations)
}

Assert-Case -Name 'T16-duplicate-family' -ExpectPass $false -ExpectText 'Duplicate payload tier family' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Families @(
        @{ name = 'activeNode'; tier = 'InlineImmutable'; observations = 1 }
        @{ name = 'activeNode'; tier = 'InlineImmutable'; observations = 1 }
    ))
}

Assert-Case -Name 'T17-wrong-active-tier' -ExpectPass $false -ExpectText 'Payload tier mismatch' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Families @(
        @{ name = 'activeNode'; tier = 'ImmutableShared'; observations = 1 }
    ))
}

Assert-Case -Name 'T18-observations-missing' -ExpectPass $false -ExpectText 'observations' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Families @(
        @{ name = 'activeNode'; tier = 'InlineImmutable' }
    ))
}

Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue

if ($script:failures -ne 0) {
    Write-Host ('[FAIL] isr-verify-v4 self-test: {0} case(s) failed' -f $script:failures)
    exit 1
}

Write-Host '[PASS] isr-verify-v4 self-test: all cases passed'
