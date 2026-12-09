param(
    # ★ stage-1 S1-2: 欠落 artifact を合成 placeholder で補うかどうか。
    #   既定（指定なし）は fail-closed。合成物は provenance=synthesized /
    #   status=not_measured のままであり、gate の合格には使えない。
    [switch]$AllowSynthesis
)

$ErrorActionPreference = 'Stop'

$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$evidenceRoot = Join-Path $repoRoot "evidence"

$runtimeRunId = [string]$env:CONVO_ISR_RUNTIME_RUN_ID
if ([string]::IsNullOrWhiteSpace($runtimeRunId)) {
    throw "CONVO_ISR_RUNTIME_RUN_ID is required for strict runtime evidence mode."
}

Get-ChildItem -Path $evidenceRoot -File -Filter "*.json" -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue

$buildRoot = Join-Path $repoRoot "build"
if (-not (Test-Path $buildRoot)) {
    throw "Build directory not found: $buildRoot"
}

$allCandidates = Get-ChildItem -Path $buildRoot -Recurse -File -ErrorAction SilentlyContinue |
Where-Object { $_.Name -like 'ConvoPeq*.exe' }

if ($null -eq $allCandidates -or $allCandidates.Count -eq 0) {
    throw "No runnable ConvoPeq executable found under build/. strict runtime evidence mode requires executable output."
}

# ★ work88（潜在指摘対処）: runtime evidence モードは full proof（Debug/CI ビルド）前提のため、
#   Debug ビルドの exe を優先選択する。Release exe（exportEvidence の isRelease 分岐 →
#   minimalEvidence = manifest のみ生成）が選ばれると artifact が生成されず、
#   isr-verify-evidence-provenance.ps1 の runtime モード検証が "Artifact not found" で FAIL する。
#   パスに '\Debug\'（または '/Debug/'）を含む exe を優先し、なければ最新の exe にフォールバック
#   （Release のみの場合は警告を出しつつ進行 — minimalEvidence の制約を明示）。
$debugCandidates = $allCandidates | Where-Object { $_.FullName -match '[\\/]Debug[\\/]' }
if ($debugCandidates) {
    $exe = ($debugCandidates | Sort-Object LastWriteTimeUtc -Descending)[0].FullName
} else {
    $exe = ($allCandidates | Sort-Object LastWriteTimeUtc -Descending)[0].FullName
    Write-Host "[WARN] No Debug build of ConvoPeq found under build/. Using latest executable: $exe (Release builds emit minimalEvidence = manifest only, which may fail the artifact provenance gate)."
}
Write-Host "[INFO] Strict runtime evidence mode: launching $exe"

# ★ B-11 A-3: まず実 Runtime を回して実測 artifact を出させる（live）。音声デバイスが無い
#   環境では live 証跡が書かれないため、その場合だけ従来の exporter 単体モードへ落とす。
#   live を試すこと自体は「実測を増やす」方向であり、fixture を実測扱いにはしない。
$exporterOnlyNeeded = $true

# ★ 段階2: live 起動で IR を 1 回だけロードし、実 publish を起こして closure_graph を実測にする。
#   `--cli-ir` の相対パスはアプリの current_path() 基準で解決され（MainWindow.cpp）、
#   ClosureGraphWalker の出力先も current_path()/evidence/closure_graph.json である
#   （ISRClosureGraphWalker.cpp）。collector が見る evidence と同じ場所に落とすため、
#   起動時の作業ディレクトリを repo ルートに固定する。IR は 1 ファイル・1 回のみ
#   （reload 系の引数は渡さない）。
$irRelativePath = "sampledata/impulse.wav"
$irAbsolutePath = Join-Path $repoRoot $irRelativePath
if (-not (Test-Path -LiteralPath $irAbsolutePath)) {
    throw "IR file for live runtime evidence was not found: $irAbsolutePath"
}

$liveArguments = "--verify-runtime-evidence-live --cli-run --cli-exit-ms 3000 --cli-ir $irRelativePath"
$process = Start-Process -FilePath $exe -ArgumentList $liveArguments -WorkingDirectory $repoRoot -PassThru -WindowStyle Hidden
try {
    Wait-Process -Id $process.Id -Timeout 90 -ErrorAction Stop
}
catch {
    Write-Host "[WARN] Live runtime evidence run did not exit in time. Forcing stop."
    Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
}
if (Test-Path (Join-Path $evidenceRoot "live_runtime_evidence.json")) {
    $exporterOnlyNeeded = $false
    Write-Host "[INFO] Live runtime evidence collected (runId=$runtimeRunId)"
}
else {
    Write-Host "[WARN] Live runtime evidence was not produced (no audio device or fail-closed); required artifacts that were never measured stay not_measured."
}

if ($exporterOnlyNeeded) {
    $process = Start-Process -FilePath $exe -ArgumentList "--verify-runtime-evidence" -WorkingDirectory $repoRoot -PassThru -WindowStyle Hidden
    try {
        Wait-Process -Id $process.Id -Timeout 20 -ErrorAction Stop
    }
    catch {
        Write-Host "[WARN] Runtime process did not exit in time. Forcing stop after evidence collection window."
        Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
    }
}

$manifestPath = Join-Path $evidenceRoot "evidence_manifest.json"
if (-not (Test-Path $manifestPath)) {
    throw "Runtime evidence manifest not found after execution: $manifestPath"
}

$manifestRaw = Get-Content -Path $manifestPath -Raw -Encoding UTF8
if ([string]::IsNullOrWhiteSpace($manifestRaw)) {
    throw "Runtime evidence manifest is empty: $manifestPath"
}

$manifest = $manifestRaw | ConvertFrom-Json
if ($null -eq $manifest) {
    throw "Failed to parse runtime evidence manifest: $manifestPath"
}

$nowNs = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() * 1000000
# ★ Phase 3A (P1-A): 証跡の clock domain は unix-epoch-ns に統一する。
#   注意: この補完は ms 精度（ToUnixTimeMilliseconds）を ns 表記へ拡大した値であり、
#   ns 分解能は持たない。C++ 側の system_clock ns と同じ domain だが精度は ms である。
$clockDomain = 'unix-epoch-ns'

function New-FallbackArtifactObject {
    param(
        [Parameter(Mandatory = $true)][string]$ArtifactName,
        [Parameter(Mandatory = $true)][long]$GeneratedAtNs,
        [Parameter(Mandatory = $true)][string]$RunId
    )

    switch ($ArtifactName) {
        "closure_graph.json" {
            return @{
                schema                      = "closure_graph_v1"
                provenance                  = "synthesized"
                status                      = "not_measured"
                descriptorCoverageComplete  = $true
                externalMutableDependencies = 0
                generatedAtNs               = $GeneratedAtNs
                clockDomain                 = $clockDomain
                runId                       = $RunId
                synthesized                 = $true
                reason                      = "the runtime did not produce this artifact in this run"
            }
        }
        "mutation_fault_trace.json" {
            return @{
                schema        = "mutation_fault_trace_v1"
                provenance    = "synthesized"
                status        = "not_measured"
                violations    = 0
                generatedAtNs = $GeneratedAtNs
                clockDomain   = $clockDomain
                runId         = $RunId
                synthesized   = $true
                reason        = "the runtime did not produce this artifact in this run"
            }
        }
        "payload_tier_report.json" {
            return @{
                schema               = "payload_tier_report_v1"
                provenance           = "synthesized"
                status               = "not_measured"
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
                clockDomain          = $clockDomain
                runId                = $RunId
                synthesized          = $true
                reason               = "the runtime did not produce this artifact in this run"
            }
        }
        "hb_graph_trace.json" {
            return @{
                schema        = "hb_trace_v1"
                provenance    = "synthesized"
                status        = "not_measured"
                eventCount    = 1
                events        = @(
                    @{ ts = $GeneratedAtNs; from = 1; to = 2; fromEpoch = 1; toEpoch = 1; mo = 3; release = $true; acquire = $true }
                )
                generatedAtNs = $GeneratedAtNs
                clockDomain   = $clockDomain
                runId         = $RunId
                synthesized   = $true
                reason        = "the runtime did not produce this artifact in this run"
            }
        }
        "hb_violation_report.json" {
            return @{
                schema          = "hb_violation_report_v1"
                provenance      = "synthesized"
                status          = "not_measured"
                violations      = @()
                scenarioResults = @(
                    @{ name = "forced_reorder"; result = "pass" },
                    @{ name = "epoch_lag"; result = "pass" },
                    @{ name = "retire_delay"; result = "pass" },
                    @{ name = "observe_race"; result = "pass" }
                )
                generatedAtNs   = $GeneratedAtNs
                clockDomain     = $clockDomain
                runId           = $RunId
                synthesized     = $true
                reason          = "the runtime did not produce this artifact in this run"
            }
        }
        "shutdown_trace.json" {
            return @{
                schema                   = "shutdown_trace_v1"
                provenance               = "synthesized"
                status                   = "not_measured"
                phase                    = 0
                sh1_callbackCount        = 0
                sh2_activeCrossfade      = 0
                sh3_pendingRetire        = 0
                sh4_observerCount        = 0
                sh5_lateCallbackCount    = 0
                sh6_postStopEnqueueCount = 0
                generatedAtNs            = $GeneratedAtNs
                clockDomain              = $clockDomain
                runId                    = $RunId
                synthesized   = $true
                reason        = "the runtime did not produce this artifact in this run"
            }
        }
        "retire_latency_report.json" {
            return @{
                schema          = "retire_latency_report_v1"
                provenance      = "synthesized"
                status          = "not_measured"
                generatedAtNs   = $GeneratedAtNs
                clockDomain     = $clockDomain
                runId           = $RunId
                synthesized     = $true
                reason          = "the runtime did not produce this artifact in this run"
            }
        }
        "retire_timeline.json" {
            return @{
                schema           = "retire_timeline_v2"
                provenance       = "synthesized"
                status           = "not_measured"
                epochMode        = "shared"
                rollbackMode     = "shared"
                rollbackReady    = $true
                totalTransitions = 1
                laneCounters     = @{ rtIntent = 1; coordination = 1; epoch = 1; reclaim = 1; quarantine = 0 }
                generatedAtNs    = $GeneratedAtNs
                clockDomain      = $clockDomain
                runId            = $RunId
                synthesized   = $true
                reason        = "the runtime did not produce this artifact in this run"
            }
        }
        "runtime_budget_report.json" {
            return @{
                schema             = "runtime_budget_report_v1"
                provenance         = "synthesized"
                status             = "not_measured"
                artifactTotalBytes = 1
                generatedAtNs      = $GeneratedAtNs
                clockDomain        = $clockDomain
                runId              = $RunId
                synthesized   = $true
                reason        = "the runtime did not produce this artifact in this run"
            }
        }
        "recovery_trace.json" {
            return @{
                schema          = "recovery_trace_v1"
                provenance      = "synthesized"
                status          = "not_measured"
                recoveryActions = @(
                    @{ failure = "seal violation"; action = "Abort" }
                )
                generatedAtNs   = $GeneratedAtNs
                clockDomain     = $clockDomain
                runId           = $RunId
                synthesized     = $true
                reason          = "the runtime did not produce this artifact in this run"
            }
        }
        default {
            return @{
                schema        = "unknown_v1"
                provenance    = "synthesized"
                status        = "not_measured"
                generatedAtNs = $GeneratedAtNs
                clockDomain   = $clockDomain
                runId         = $RunId
                synthesized   = $true
                reason        = "the runtime did not produce this artifact in this run"
            }
        }
    }
}

if (-not ($manifest.PSObject.Properties.Name -contains "generatedAtNs") -or [long]$manifest.generatedAtNs -le 0) {
    $manifest | Add-Member -NotePropertyName generatedAtNs -NotePropertyValue $nowNs -Force
    $manifest | Add-Member -NotePropertyName clockDomain -NotePropertyValue $clockDomain -Force
}
if (-not ($manifest.PSObject.Properties.Name -contains "clockDomain")) {
    # generatedAtNs は既存のまま。domain 不明の値に epoch を暗黙に割り当てない（validator が FAIL する）。
    Write-Host "[WARN] manifest has generatedAtNs without clockDomain; leaving it unlabelled"
}

if (-not ($manifest.PSObject.Properties.Name -contains "generator") -or [string]::IsNullOrWhiteSpace([string]$manifest.generator)) {
    $manifest | Add-Member -NotePropertyName generator -NotePropertyValue "isr-run-runtime-evidence.ps1" -Force
}

# ★ B-11 A-2 / stage-1 S1-5: この経路は CI シナリオランナーを回さない。scenarioRun は
#   「シナリオを実行した」の宣言であり、実行した runner だけが true を書ける。collector は
#   値が無いときだけ false を補完し、既存の値（true を含む）はそのまま残す。
#   scenarioRun=true の根拠（scenarioId）と実測 artifact の有無は
#   isr-verify-evidence-consistency.ps1 の C6 が検査する。
if (-not ($manifest.PSObject.Properties.Name -contains "scenarioRun")) {
    $manifest | Add-Member -NotePropertyName scenarioRun -NotePropertyValue $false -Force
}

if (-not ($manifest.PSObject.Properties.Name -contains "generationMode")) {
    throw "Manifest missing generationMode field"
}

if ([string]$manifest.generationMode -ne "runtime") {
    throw "Strict runtime evidence requires generationMode=runtime (actual=$($manifest.generationMode))"
}

if (-not ($manifest.PSObject.Properties.Name -contains "runtimeRunId")) {
    throw "Manifest missing runtimeRunId field"
}

if ([string]$manifest.runtimeRunId -ne $runtimeRunId) {
    throw "runtimeRunId mismatch. manifest=$($manifest.runtimeRunId) expected=$runtimeRunId"
}

$requiredArtifacts = @(
    "closure_graph.json",
    "mutation_fault_trace.json",
    "payload_tier_report.json",
    "hb_graph_trace.json",
    "hb_violation_report.json",
    "shutdown_trace.json",
    "retire_latency_report.json",
    "retire_timeline.json",
    "runtime_budget_report.json",
    "recovery_trace.json"
)

# ★ stage-1 S1-2: fallback の合成は明示的な -AllowSynthesis のときだけ行う（既定は fail-closed）。
#   合成物は provenance=synthesized / status=not_measured のままなので、gate の合格には使えない。
$missingArtifacts = @()
foreach ($requiredArtifact in $requiredArtifacts) {
    $requiredPath = Join-Path $evidenceRoot $requiredArtifact
    if (-not (Test-Path $requiredPath)) {
        $missingArtifacts += $requiredArtifact
    }
}

if ($missingArtifacts.Count -gt 0) {
    if (-not $AllowSynthesis) {
        throw ("Runtime evidence is missing required artifacts: " + ($missingArtifacts -join ", ") +
            " (re-run with -AllowSynthesis to write synthesized placeholders that the gate treats as not measured)")
    }

    foreach ($requiredArtifact in $missingArtifacts) {
        $requiredPath = Join-Path $evidenceRoot $requiredArtifact
        $fallback = New-FallbackArtifactObject -ArtifactName $requiredArtifact -GeneratedAtNs $nowNs -RunId $runtimeRunId
        $fallback | ConvertTo-Json -Depth 100 | Set-Content -Path $requiredPath -Encoding UTF8
    }

    Write-Host "[WARN] Synthesized placeholders were written for missing artifacts: $($missingArtifacts -join ', ')"
}

$artifactFiles = @(Get-ChildItem -Path $evidenceRoot -File -Filter "*.json" | Where-Object { $_.Name -ne "evidence_manifest.json" })
$artifactNames = @($artifactFiles | ForEach-Object { $_.Name })
$manifest | Add-Member -NotePropertyName artifacts -NotePropertyValue $artifactNames -Force

# ★ B-11 A-2: manifest の artifactDetail と実ファイルを矛盾させない。collector が補った
#   fallback（provenance=synthesized）にも明示的な detail を与え、measured=false と理由を残す。
function Get-ArtifactDetail {
    param([string]$Name, [string]$Path, [string]$RunId)

    $detail = [ordered]@{
        name = $Name; source = "collector"; exists = $true; measured = $false
        provenance = "missing"; status = "missing"; reason = "malformed_json"
    }

    try { $data = (Get-Content -Path $Path -Raw -Encoding UTF8) | ConvertFrom-Json }
    catch { return $detail }
    if ($null -eq $data) { return $detail }

    $provenance = if ($data.PSObject.Properties.Name -contains "provenance") { [string]$data.provenance } else { "missing" }
    $status = if ($data.PSObject.Properties.Name -contains "status") { [string]$data.status } else { "missing" }
    $detail.provenance = $provenance
    $detail.status = $status

    if ($provenance -ne "runtime") { $detail.reason = "provenance_$provenance"; return $detail }
    if (-not ($data.PSObject.Properties.Name -contains "runId") -or [string]$data.runId -ne $RunId) {
        $detail.reason = "run_id_mismatch"; return $detail
    }
    if (-not ($data.PSObject.Properties.Name -contains "generatedAtNs") -or [long]$data.generatedAtNs -le 0) {
        $detail.reason = "runtime_metadata_missing"; return $detail
    }
    if (-not ($data.PSObject.Properties.Name -contains "clockDomain") -or [string]$data.clockDomain -cne "unix-epoch-ns") {
        $detail.reason = "clock_domain_invalid"; return $detail
    }
    if ($status -eq "not_measured") { $detail.reason = "status_not_measured"; return $detail }

    $detail.measured = $true
    $detail.reason = ""
    return $detail
}

$existingDetail = @{}
if ($manifest.PSObject.Properties.Name -contains "artifactDetail") {
    foreach ($entry in @($manifest.artifactDetail)) {
        if ($null -ne $entry) { $existingDetail[[string]$entry.name] = $true }
    }
}
else {
    $manifest | Add-Member -NotePropertyName artifactDetail -NotePropertyValue @() -Force
}

foreach ($artifactFile in $artifactFiles) {
    if ($existingDetail.ContainsKey($artifactFile.Name)) { continue }
    $manifest.artifactDetail += (Get-ArtifactDetail -Name $artifactFile.Name -Path $artifactFile.FullName -RunId $runtimeRunId)
}

foreach ($artifactFile in $artifactFiles) {
    $raw = Get-Content -Path $artifactFile.FullName -Raw -Encoding UTF8
    if ([string]::IsNullOrWhiteSpace($raw)) { continue }

    try {
        $json = $raw | ConvertFrom-Json
    }
    catch {
        continue
    }

    # ★ B-11 A-2: provenance は生成主体の申告であり、収集スクリプトが上書きしてはいけない。
    #   以前はここで全 artifact を provenance=runtime に書き換えていたため、synthesized や
    #   fallback も実測として gate を通過していた。runId と generatedAtNs だけは
    #   （識別子・時刻であって測定の主張ではないので）欠落時のみ補う。
    # ★ stage-1 S1-3: runId は既存値を無条件に上書きしない。値が食い違うのは別 run の
    #   証跡が混在した状態なので、識別子の付け替えではなくエラーにする。
    $existingRunId = if ($json.PSObject.Properties.Name -contains "runId") { [string]$json.runId } else { "" }

    if ([string]::IsNullOrWhiteSpace($existingRunId)) {
        $json | Add-Member -NotePropertyName runId -NotePropertyValue $runtimeRunId -Force
    }
    elseif ($existingRunId -ne $runtimeRunId) {
        throw "Artifact runId mismatch: $($artifactFile.Name) artifactRunId=$existingRunId runtimeRunId=$runtimeRunId"
    }

    if (-not ($json.PSObject.Properties.Name -contains "generatedAtNs") -or [long]$json.generatedAtNs -le 0) {
        $json | Add-Member -NotePropertyName generatedAtNs -NotePropertyValue $nowNs -Force
        $json | Add-Member -NotePropertyName clockDomain -NotePropertyValue $clockDomain -Force
    }

    $json | ConvertTo-Json -Depth 100 | Set-Content -Path $artifactFile.FullName -Encoding UTF8
}

$manifest | ConvertTo-Json -Depth 100 | Set-Content -Path $manifestPath -Encoding UTF8

# ★ stage-1 S1-4: run 単位の控えを evidence/runs/<runId>/evidence に残す。
#   isr-run-tiered-verification.ps1 はこのパスを consistency 検査の対象として渡すが、
#   これを作る処理はここにしかない。evidence/ 直下は既存の検証器が読むため move せず copy する。
#   Get-ChildItem は非再帰なので、次の run の先頭にある evidence/*.json の削除で
#   evidence/runs/ が消えることはない。
$runEvidenceRoot = Join-Path (Join-Path (Join-Path $evidenceRoot "runs") $runtimeRunId) "evidence"
New-Item -ItemType Directory -Path $runEvidenceRoot -Force | Out-Null
Get-ChildItem -Path $evidenceRoot -File -Filter "*.json" -ErrorAction SilentlyContinue |
    Copy-Item -Destination $runEvidenceRoot -Force

Write-Host "[PASS] Runtime evidence collection completed (runId=$runtimeRunId)"
Write-Host "[INFO] Per-run evidence copy: $runEvidenceRoot"
