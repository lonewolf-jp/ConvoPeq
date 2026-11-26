#requires -Version 7.0
<#
.SYNOPSIS
    Self-test for isr-verify-v9.ps1 (payload tier aggregate contract).

.DESCRIPTION
    isr-verify-common.ps1 resolves the evidence directory from $PSScriptRoot, so the test copies the
    shared helper and the verifier into a temporary tree with the same layout:

        <temp>/.github/scripts/isr-verify-common.ps1
        <temp>/.github/scripts/isr-verify-v9.ps1
        <temp>/evidence/payload_tier_report.json

    The repository evidence directory is never touched.

    Accepted cases:
      T1  a measured single-node report

    Rejected cases:
      T2  status=not_measured
      T3  measurementComplete=false
      T4  violations>0
      T5  rtLocalLeaks mismatch
      T6  violations mismatch
      T7  descriptorCount invariant broken
      T8  evaluated invariant broken
      T9  rejected != sum(rejected reasons)
      T10 family/node count mismatch
      T11 transitionObserved=true without the transition families
      T12 retireSlot family
      T13 missing aggregateValidation
      T14 missing nodeTierScan field
      T15 negative counter
#>
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoScripts = $PSScriptRoot
$helper = Join-Path $repoScripts 'isr-verify-common.ps1'
$target = Join-Path $repoScripts 'isr-verify-v9.ps1'

foreach ($script in @($helper, $target)) {
    if (-not (Test-Path -LiteralPath $script)) { throw "required script not found: $script" }
}

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('isr-verify-v9-selftest-' + [System.Guid]::NewGuid().ToString('N'))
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
        [bool]$MeasurementComplete = $true,
        [long]$Violations = 0,
        [long]$RtLocalLeaks = 0,
        [bool]$TransitionObserved = $false,
        [long]$TopologyPublishCount = 1,
        [array]$Families = @(
            @{ name = 'activeNode'; tier = 'InlineImmutable'; observations = 1 }
        ),
        [hashtable]$Aggregate = $null,
        [hashtable]$NodeScan = $null,
        [switch]$NoAggregate,
        [switch]$NoNodeScan
    )

    if ($null -eq $Aggregate) {
        $Aggregate = @{
            descriptorCount       = 1
            evaluated             = 1
            notEvaluated          = 0
            accepted              = 1
            rejected              = 0
            skippedEmptyTopology  = 2
            rejectedInvalidTier   = 0
            rejectedForbiddenTier = 0
            rejectedRtLocalLeak   = 0
            rejectedExternalPinnedWithoutLifetime = 0
            rejectedInlineImmutableWithExternalResource = 0
        }
    }

    if ($null -eq $NodeScan) {
        $NodeScan = @{
            nodeCount           = 1
            rtLocalOnlyCount    = 0
            forbiddenCount      = 0
            invalidCount        = 0
            externalPinnedCount = 0
        }
    }

    $body = @{
        artifact            = 'payload_tier_report.json'
        schema              = 'payload_tier_report_v1'
        provenance          = 'runtime'
        status              = $Status
        runId               = 'v9-selftest'
        generatedAtNs       = 1
        measurementComplete = $MeasurementComplete
        transitionObserved  = $TransitionObserved
        topologyPublishCount = $TopologyPublishCount
        families            = $Families
        familyObservations  = @{
            activeNode     = 1
            fadingNode     = 0
            transitionNext = 0
            fadingAndTransitionNextShareRuntimeUuid = $false
        }
        historyOverflowCount = 0
        historyRetained      = 1
        violations           = $Violations
        rtLocalLeaks         = $RtLocalLeaks
    }

    if (-not $NoAggregate) { $body['aggregateValidation'] = $Aggregate }
    if (-not $NoNodeScan) { $body['nodeTierScan'] = $NodeScan }

    return $body
}

function Invoke-Verifier {
    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = (Get-Command pwsh).Source
    $psi.ArgumentList.Add('-NoProfile')
    $psi.ArgumentList.Add('-File')
    $psi.ArgumentList.Add((Join-Path $scriptDir 'isr-verify-v9.ps1'))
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

Assert-Case -Name 'T1-valid' -ExpectPass $true -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport)
}

Assert-Case -Name 'T2-not-measured' -ExpectPass $false -ExpectText 'status' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Status 'not_measured')
}

Assert-Case -Name 'T3-incomplete' -ExpectPass $false -ExpectText 'measurementComplete' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -MeasurementComplete $false)
}

Assert-Case -Name 'T4-violations' -ExpectPass $false -ExpectText 'violations' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Violations 1 -NodeScan @{
        nodeCount = 1; rtLocalOnlyCount = 0; forbiddenCount = 1; invalidCount = 0; externalPinnedCount = 0
    })
}

Assert-Case -Name 'T5-rtlocal-mismatch' -ExpectPass $false -ExpectText 'rtLocalLeaks mismatch' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -RtLocalLeaks 0 -Violations 1 -Aggregate @{
        descriptorCount = 1; evaluated = 1; notEvaluated = 0; accepted = 0; rejected = 1
        skippedEmptyTopology = 0
        rejectedInvalidTier = 0; rejectedForbiddenTier = 0; rejectedRtLocalLeak = 1
        rejectedExternalPinnedWithoutLifetime = 0
        rejectedInlineImmutableWithExternalResource = 0
    })
}

Assert-Case -Name 'T6-violations-mismatch' -ExpectPass $false -ExpectText 'violations mismatch' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Violations 0 -Aggregate @{
        descriptorCount = 1; evaluated = 1; notEvaluated = 0; accepted = 0; rejected = 1
        skippedEmptyTopology = 0
        rejectedInvalidTier = 1; rejectedForbiddenTier = 0; rejectedRtLocalLeak = 0
        rejectedExternalPinnedWithoutLifetime = 0
        rejectedInlineImmutableWithExternalResource = 0
    })
}

Assert-Case -Name 'T7-descriptor-invariant' -ExpectPass $false -ExpectText 'descriptorCount' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Aggregate @{
        descriptorCount = 2; evaluated = 1; notEvaluated = 0; accepted = 1; rejected = 0
        skippedEmptyTopology = 0
        rejectedInvalidTier = 0; rejectedForbiddenTier = 0; rejectedRtLocalLeak = 0
        rejectedExternalPinnedWithoutLifetime = 0
        rejectedInlineImmutableWithExternalResource = 0
    })
}

Assert-Case -Name 'T8-evaluated-invariant' -ExpectPass $false -ExpectText 'evaluated != accepted' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Aggregate @{
        descriptorCount = 2; evaluated = 2; notEvaluated = 0; accepted = 1; rejected = 0
        skippedEmptyTopology = 0
        rejectedInvalidTier = 0; rejectedForbiddenTier = 0; rejectedRtLocalLeak = 0
        rejectedExternalPinnedWithoutLifetime = 0
        rejectedInlineImmutableWithExternalResource = 0
    })
}

Assert-Case -Name 'T9-reject-reasons' -ExpectPass $false -ExpectText 'rejected != sum' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Aggregate @{
        descriptorCount = 1; evaluated = 1; notEvaluated = 0; accepted = 0; rejected = 1
        skippedEmptyTopology = 0
        rejectedInvalidTier = 0; rejectedForbiddenTier = 0; rejectedRtLocalLeak = 0
        rejectedExternalPinnedWithoutLifetime = 0
        rejectedInlineImmutableWithExternalResource = 0
    } -Violations 1)
}

Assert-Case -Name 'T10-family-node-mismatch' -ExpectPass $false -ExpectText 'Family/node mismatch' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -NodeScan @{
        nodeCount = 2; rtLocalOnlyCount = 0; forbiddenCount = 0; invalidCount = 0; externalPinnedCount = 0
    })
}

Assert-Case -Name 'T11-transition-missing' -ExpectPass $false -ExpectText 'transitionObserved=true' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -TransitionObserved $true)
}

Assert-Case -Name 'T12-retire-slot' -ExpectPass $false -ExpectText 'retireSlot' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -Families @(
        @{ name = 'activeNode'; tier = 'InlineImmutable'; observations = 1 }
        @{ name = 'retireSlot'; tier = 'ImmutableShared'; observations = 0 }
    ))
}

Assert-Case -Name 'T13-missing-aggregate' -ExpectPass $false -ExpectText 'aggregateValidation' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -NoAggregate)
}

Assert-Case -Name 'T14-missing-node-scan-field' -ExpectPass $false -ExpectText 'externalPinnedCount' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -NodeScan @{
        nodeCount = 1; rtLocalOnlyCount = 0; forbiddenCount = 0; invalidCount = 0
    })
}

Assert-Case -Name 'T15-negative-counter' -ExpectPass $false -ExpectText 'non-negative' -Build {
    Set-Json -Path $reportPath -Body (New-PayloadTierReport -NodeScan @{
        nodeCount = 1; rtLocalOnlyCount = 0; forbiddenCount = -1; invalidCount = 0; externalPinnedCount = 0
    })
}

Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue

if ($script:failures -ne 0) {
    Write-Host ('[FAIL] isr-verify-v9 self-test: {0} case(s) failed' -f $script:failures)
    exit 1
}

Write-Host '[PASS] isr-verify-v9 self-test: all cases passed'
