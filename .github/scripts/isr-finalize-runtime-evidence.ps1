#requires -Version 7.0
<#
.SYNOPSIS
    Normalize one strict-runtime evidence run and copy it into its per-run directory.

.DESCRIPTION
    isr-run-runtime-evidence.ps1 runs the application, then hands the evidence directory to
    this script. Splitting the two steps keeps the run (which needs the app) separate from the
    normalization (which is pure file work), so the fail-closed rules can be tested without
    launching ConvoPeq.

    What this script does, in order:
      1. read evidence_manifest.json and refuse anything that is not a runtime manifest
         for this run id
      2. fill generatedAtNs / generator when the manifest omitted them
      3. declare the scenario (scenarioRun / scenarioId) only when a runner passed -ScenarioId
      4. refuse to continue when a required artifact is missing, unless -AllowSynthesis was
         passed; synthesized placeholders are written as provenance=synthesized /
         status=not_measured and can never satisfy a measured gate
      5. rebuild artifactDetail from the files, marking an artifact measured only when its
         provenance, run id, generatedAtNs and status all agree
      6. never rewrite an existing runId: an artifact from another run is an error, not an
         identifier to reassign
      7. write the manifest and copy the run into evidence/runs/<runId>/evidence

    The script does not run the application and does not verify the evidence. Verification is
    isr-verify-evidence-consistency.ps1 (cross-artifact) and isr-verify-evidence-provenance.ps1
    (which artifacts this run mode must provide).

.PARAMETER EvidenceRoot
    Directory that holds evidence_manifest.json and the artifacts of this run.

.PARAMETER RunId
    The run id this evidence belongs to. Must match the manifest runtimeRunId.

.PARAMETER AllowSynthesis
    Write synthesized placeholders for missing required artifacts. Off by default: a missing
    artifact fails the run instead of being papered over.

.PARAMETER ScenarioId
    Identifier of the scenario that produced this run. Passing it is the only way to declare
    scenarioRun=true; the collector never infers it.

.PARAMETER NowNs
    Timestamp written into a synthesized placeholder's generatedAtNs. It is never used to fill an
    artifact that the runtime wrote without one: inventing a measurement time would launder an
    unmeasured artifact into a measured one.
#>
param(
    [Parameter(Mandatory = $true)][string]$EvidenceRoot,
    [Parameter(Mandatory = $true)][string]$RunId,
    [switch]$AllowSynthesis,
    [string]$ScenarioId = '',
    [long]$NowNs = 0
)

$ErrorActionPreference = 'Stop'

$evidenceRoot = [System.IO.Path]::GetFullPath($EvidenceRoot)

if ([string]::IsNullOrWhiteSpace($RunId)) {
    throw 'RunId must not be empty: an evidence run without an identity cannot be verified.'
}

if (-not (Test-Path -LiteralPath $evidenceRoot -PathType Container)) {
    throw "Evidence root not found: $evidenceRoot"
}

if ($NowNs -le 0) {
    $NowNs = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() * 1000000
}

$manifestPath = Join-Path $evidenceRoot 'evidence_manifest.json'
if (-not (Test-Path -LiteralPath $manifestPath)) {
    throw "Runtime evidence manifest not found: $manifestPath"
}

$manifestRaw = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8
if ([string]::IsNullOrWhiteSpace($manifestRaw)) {
    throw "Runtime evidence manifest is empty: $manifestPath"
}

$manifest = $manifestRaw | ConvertFrom-Json
if ($null -eq $manifest) {
    throw "Failed to parse runtime evidence manifest: $manifestPath"
}

$requiredArtifacts = @(
    'closure_graph.json',
    'mutation_fault_trace.json',
    'payload_tier_report.json',
    'hb_graph_trace.json',
    'hb_violation_report.json',
    'shutdown_trace.json',
    'retire_latency_report.json',
    'retire_timeline.json',
    'runtime_budget_report.json',
    'recovery_trace.json'
)

function New-FallbackArtifactObject {
    param(
        [Parameter(Mandatory = $true)][string]$ArtifactName,
        [Parameter(Mandatory = $true)][long]$GeneratedAtNs,
        [Parameter(Mandatory = $true)][string]$RunId
    )

    # 合成物は必ず synthesized / not_measured を名乗る。gate の合格条件には使えない。
    switch ($ArtifactName) {
        'closure_graph.json' {
            return @{
                schema                      = 'closure_graph_v1'
                provenance                  = 'synthesized'
                status                      = 'not_measured'
                descriptorCoverageComplete  = $true
                externalMutableDependencies = 0
                generatedAtNs               = $GeneratedAtNs
                runId                       = $RunId
                synthesized                 = $true
                reason                      = 'the runtime did not produce this artifact in this run'
            }
        }
        'mutation_fault_trace.json' {
            return @{
                schema        = 'mutation_fault_trace_v1'
                provenance    = 'synthesized'
                status        = 'not_measured'
                violations    = 0
                generatedAtNs = $GeneratedAtNs
                runId         = $RunId
                synthesized   = $true
                reason        = 'the runtime did not produce this artifact in this run'
            }
        }
        'payload_tier_report.json' {
            return @{
                schema               = 'payload_tier_report_v1'
                provenance           = 'synthesized'
                status               = 'not_measured'
                transitionObserved   = $false
                topologyPublishCount = 0
                measurementComplete  = $false
                families             = @()
                familyObservations   = @{
                    activeNode     = 0
                    fadingNode     = 0
                    transitionNext = 0
                    fadingAndTransitionNextShareRuntimeUuid = $false
                }
                aggregateValidation  = @{
                    descriptorCount       = 0
                    evaluated             = 0
                    notEvaluated          = 0
                    accepted              = 0
                    rejected              = 0
                    skippedEmptyTopology  = 0
                    rejectedInvalidTier   = 0
                    rejectedForbiddenTier = 0
                    rejectedRtLocalLeak   = 0
                    rejectedExternalPinnedWithoutLifetime = 0
                    rejectedInlineImmutableWithExternalResource = 0
                }
                nodeTierScan         = @{
                    nodeCount           = 0
                    rtLocalOnlyCount    = 0
                    forbiddenCount      = 0
                    invalidCount        = 0
                    externalPinnedCount = 0
                }
                historyOverflowCount = 0
                historyRetained      = 0
                violations           = 0
                rtLocalLeaks         = 0
                generatedAtNs        = $GeneratedAtNs
                runId                = $RunId
                synthesized          = $true
                reason               = 'the runtime did not produce this artifact in this run'
            }
        }
        'hb_graph_trace.json' {
            return @{
                schema        = 'hb_trace_v1'
                provenance    = 'synthesized'
                status        = 'not_measured'
                eventCount    = 1
                events        = @(
                    @{ ts = $GeneratedAtNs; from = 1; to = 2; fromEpoch = 1; toEpoch = 1; mo = 3; release = $true; acquire = $true }
                )
                generatedAtNs = $GeneratedAtNs
                runId         = $RunId
                synthesized   = $true
                reason        = 'the runtime did not produce this artifact in this run'
            }
        }
        'hb_violation_report.json' {
            return @{
                schema          = 'hb_violation_report_v1'
                provenance      = 'synthesized'
                status          = 'not_measured'
                violations      = @()
                scenarioResults = @(
                    @{ name = 'forced_reorder'; result = 'pass' },
                    @{ name = 'epoch_lag'; result = 'pass' },
                    @{ name = 'retire_delay'; result = 'pass' },
                    @{ name = 'observe_race'; result = 'pass' }
                )
                generatedAtNs   = $GeneratedAtNs
                runId           = $RunId
                synthesized     = $true
                reason          = 'the runtime did not produce this artifact in this run'
            }
        }
        'shutdown_trace.json' {
            return @{
                schema                   = 'shutdown_trace_v1'
                provenance               = 'synthesized'
                status                   = 'not_measured'
                phase                    = 0
                sh1_callbackCount        = 0
                sh2_activeCrossfade      = 0
                sh3_pendingRetire        = 0
                sh4_observerCount        = 0
                sh5_lateCallbackCount    = 0
                sh6_postStopEnqueueCount = 0
                generatedAtNs            = $GeneratedAtNs
                runId                    = $RunId
                synthesized              = $true
                reason                   = 'the runtime did not produce this artifact in this run'
            }
        }
        'retire_latency_report.json' {
            return @{
                schema          = 'retire_latency_report_v1'
                provenance      = 'synthesized'
                status          = 'not_measured'
                generatedAtNs   = $GeneratedAtNs
                runId           = $RunId
                synthesized     = $true
                reason          = 'the runtime did not produce this artifact in this run'
            }
        }
        'retire_timeline.json' {
            return @{
                schema           = 'retire_timeline_v2'
                provenance       = 'synthesized'
                status           = 'not_measured'
                epochMode        = 'shared'
                rollbackMode     = 'shared'
                rollbackReady    = $true
                totalTransitions = 1
                laneCounters     = @{ rtIntent = 1; coordination = 1; epoch = 1; reclaim = 1; quarantine = 0 }
                generatedAtNs    = $GeneratedAtNs
                runId            = $RunId
                synthesized      = $true
                reason           = 'the runtime did not produce this artifact in this run'
            }
        }
        'runtime_budget_report.json' {
            return @{
                schema             = 'runtime_budget_report_v1'
                provenance         = 'synthesized'
                status             = 'not_measured'
                artifactTotalBytes = 1
                generatedAtNs      = $GeneratedAtNs
                runId              = $RunId
                synthesized        = $true
                reason             = 'the runtime did not produce this artifact in this run'
            }
        }
        'recovery_trace.json' {
            return @{
                schema          = 'recovery_trace_v1'
                provenance      = 'synthesized'
                status          = 'not_measured'
                recoveryActions = @(
                    @{ failure = 'seal violation'; action = 'Abort' }
                )
                generatedAtNs   = $GeneratedAtNs
                runId           = $RunId
                synthesized     = $true
                reason          = 'the runtime did not produce this artifact in this run'
            }
        }
        default {
            return @{
                schema        = 'unknown_v1'
                provenance    = 'synthesized'
                status        = 'not_measured'
                generatedAtNs = $GeneratedAtNs
                runId         = $RunId
                synthesized   = $true
                reason        = 'the runtime did not produce this artifact in this run'
            }
        }
    }
}

# ---- 1) manifest identity ---------------------------------------------------
if (-not ($manifest.PSObject.Properties.Name -contains 'generatedAtNs') -or [long]$manifest.generatedAtNs -le 0) {
    $manifest | Add-Member -NotePropertyName generatedAtNs -NotePropertyValue $NowNs -Force
}

if (-not ($manifest.PSObject.Properties.Name -contains 'generator') -or [string]::IsNullOrWhiteSpace([string]$manifest.generator)) {
    $manifest | Add-Member -NotePropertyName generator -NotePropertyValue 'isr-run-runtime-evidence.ps1' -Force
}

if (-not ($manifest.PSObject.Properties.Name -contains 'generationMode')) {
    throw 'Manifest missing generationMode field'
}

if ([string]$manifest.generationMode -ne 'runtime') {
    throw "Strict runtime evidence requires generationMode=runtime (actual=$($manifest.generationMode))"
}

if (-not ($manifest.PSObject.Properties.Name -contains 'runtimeRunId')) {
    throw 'Manifest missing runtimeRunId field'
}

if ([string]::IsNullOrWhiteSpace([string]$manifest.runtimeRunId)) {
    throw 'Manifest runtimeRunId must not be empty'
}

if ([string]$manifest.runtimeRunId -ne $RunId) {
    throw "runtimeRunId mismatch. manifest=$($manifest.runtimeRunId) expected=$RunId"
}

# ---- 2) scenario declaration ------------------------------------------------
# scenarioRun は「シナリオを実行した」という宣言であり、実行した runner だけが立てられる。
# 根拠（scenarioId と実測 artifact）は isr-verify-evidence-consistency.ps1 の C6 が検査する。
if (-not [string]::IsNullOrWhiteSpace($ScenarioId)) {
    $manifest | Add-Member -NotePropertyName scenarioRun -NotePropertyValue $true -Force
    $manifest | Add-Member -NotePropertyName scenarioId -NotePropertyValue $ScenarioId -Force
}
elseif (-not ($manifest.PSObject.Properties.Name -contains 'scenarioRun')) {
    $manifest | Add-Member -NotePropertyName scenarioRun -NotePropertyValue $false -Force
}

# ---- 3) missing artifacts ---------------------------------------------------
$missingArtifacts = @()
foreach ($requiredArtifact in $requiredArtifacts) {
    $requiredPath = Join-Path $evidenceRoot $requiredArtifact
    if (-not (Test-Path -LiteralPath $requiredPath)) {
        $missingArtifacts += $requiredArtifact
    }
}

if ($missingArtifacts.Count -gt 0) {
    if (-not $AllowSynthesis) {
        throw ('Runtime evidence is missing required artifacts: ' + ($missingArtifacts -join ', ') +
            ' (re-run with -AllowSynthesis to write synthesized placeholders that the gate treats as not measured)')
    }

    foreach ($requiredArtifact in $missingArtifacts) {
        $requiredPath = Join-Path $evidenceRoot $requiredArtifact
        $fallback = New-FallbackArtifactObject -ArtifactName $requiredArtifact -GeneratedAtNs $NowNs -RunId $RunId
        $fallback | ConvertTo-Json -Depth 100 | Set-Content -Path $requiredPath -Encoding UTF8
    }

    Write-Host "[WARN] Synthesized placeholders were written for missing artifacts: $($missingArtifacts -join ', ')"
}

# ---- 4) artifact detail -----------------------------------------------------
# detail は「生成主体が書いたままの状態」から作る。この後の手順 5 で runId / generatedAtNs を
# 補うが、補った値を measured の根拠にはしない（識別子の補完は測定の主張ではない）。
$artifactFiles = @(Get-ChildItem -LiteralPath $evidenceRoot -File -Filter '*.json' |
    Where-Object { $_.Name -ne 'evidence_manifest.json' })
$artifactNames = @($artifactFiles | ForEach-Object { $_.Name })
$manifest | Add-Member -NotePropertyName artifacts -NotePropertyValue $artifactNames -Force

function Get-ArtifactDetail {
    param([string]$Name, [string]$Path, [string]$RunId)

    $detail = [ordered]@{
        name = $Name; source = 'collector'; exists = $true; measured = $false
        provenance = 'missing'; status = 'missing'; reason = 'malformed_json'
    }

    try { $data = (Get-Content -LiteralPath $Path -Raw -Encoding UTF8) | ConvertFrom-Json }
    catch { return $detail }
    if ($null -eq $data) { return $detail }

    $provenance = if ($data.PSObject.Properties.Name -contains 'provenance') { [string]$data.provenance } else { 'missing' }
    $status = if ($data.PSObject.Properties.Name -contains 'status') { [string]$data.status } else { 'missing' }
    $detail.provenance = $provenance
    $detail.status = $status

    if ($provenance -ne 'runtime') { $detail.reason = "provenance_$provenance"; return $detail }
    if (-not ($data.PSObject.Properties.Name -contains 'runId') -or [string]$data.runId -ne $RunId) {
        $detail.reason = 'run_id_mismatch'; return $detail
    }
    if (-not ($data.PSObject.Properties.Name -contains 'generatedAtNs') -or [long]$data.generatedAtNs -le 0) {
        $detail.reason = 'runtime_metadata_missing'; return $detail
    }
    if ($status -eq 'not_measured') { $detail.reason = 'status_not_measured'; return $detail }

    $detail.measured = $true
    $detail.reason = ''
    return $detail
}

$existingDetail = @{}
if ($manifest.PSObject.Properties.Name -contains 'artifactDetail') {
    foreach ($entry in @($manifest.artifactDetail)) {
        if ($null -ne $entry) { $existingDetail[[string]$entry.name] = $true }
    }
}
else {
    $manifest | Add-Member -NotePropertyName artifactDetail -NotePropertyValue @() -Force
}

foreach ($artifactFile in $artifactFiles) {
    if ($existingDetail.ContainsKey($artifactFile.Name)) { continue }
    $manifest.artifactDetail += (Get-ArtifactDetail -Name $artifactFile.Name -Path $artifactFile.FullName -RunId $RunId)
}

# ---- 5) identifier normalization -------------------------------------------
foreach ($artifactFile in $artifactFiles) {
    $raw = Get-Content -LiteralPath $artifactFile.FullName -Raw -Encoding UTF8
    if ([string]::IsNullOrWhiteSpace($raw)) { continue }

    try { $json = $raw | ConvertFrom-Json }
    catch { continue }

    # provenance は生成主体の申告であり、収集スクリプトが上書きしてはいけない。
    # runId は既存値を無条件に上書きしない。値が食い違うのは別 run の証跡が混在した
    # 状態なので、識別子の付け替えではなくエラーにする。
    $existingRunId = if ($json.PSObject.Properties.Name -contains 'runId') { [string]$json.runId } else { '' }

    if ([string]::IsNullOrWhiteSpace($existingRunId)) {
        $json | Add-Member -NotePropertyName runId -NotePropertyValue $RunId -Force
    }
    elseif ($existingRunId -ne $RunId) {
        throw "Artifact runId mismatch: $($artifactFile.Name) artifactRunId=$existingRunId runtimeRunId=$RunId"
    }

    # generatedAtNs は「生成主体がいつ測ったか」の申告である。欠けていれば欠けたまま残す:
    # 収集側の時計で埋めると、測っていない時刻を測った時刻として記録することになる。
    # 欠落した artifact は artifactDetail で measured=false（runtime_metadata_missing）になり、
    # 実測を要求する gate はそれを合格にしない。

    $json | ConvertTo-Json -Depth 100 | Set-Content -Path $artifactFile.FullName -Encoding UTF8
}

$manifest | ConvertTo-Json -Depth 100 | Set-Content -LiteralPath $manifestPath -Encoding UTF8

# ---- 6) per-run copy --------------------------------------------------------
# isr-run-tiered-verification.ps1 points the consistency check at this path. evidence/ 直下は
# 既存の検証器が読むため move せず copy する。Get-ChildItem は非再帰なので、次の run の
# 先頭にある evidence/*.json の削除で evidence/runs/ が消えることはない。
# 複写の後に manifest を置き直す: 上の Get-ChildItem は runs/ を含まないが、複写先の
# evidence_manifest.json は「その run の manifest」である必要がある。manifest は
# evidenceRoot 直下の *.json に含まれるため、このループで一緒に複写される。
$runEvidenceRoot = Join-Path (Join-Path (Join-Path $evidenceRoot 'runs') $RunId) 'evidence'
New-Item -ItemType Directory -Path $runEvidenceRoot -Force | Out-Null
foreach ($artifactFile in @(Get-ChildItem -LiteralPath $evidenceRoot -File -Filter '*.json' -ErrorAction SilentlyContinue)) {
    Copy-Item -LiteralPath $artifactFile.FullName -Destination (Join-Path $runEvidenceRoot $artifactFile.Name) -Force
}

Write-Host "[PASS] Runtime evidence finalized (runId=$RunId)"
Write-Host "[INFO] Per-run evidence copy: $runEvidenceRoot"
