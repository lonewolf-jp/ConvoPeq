param(
    # ★ stage-1 S1-2: 欠落 artifact を合成 placeholder で補うかどうか。
    #   既定（指定なし）は fail-closed。合成物は provenance=synthesized /
    #   status=not_measured のままであり、gate の合格には使えない。
    [switch]$AllowSynthesis,
    # ★ stage-1 S1-5: 実測シナリオを回した runner だけが渡す識別子。
    #   渡されたときだけ manifest に scenarioRun=true / scenarioId を書く。
    #   collector が true を勝手に立てることはない。
    [string]$ScenarioId = ''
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
$process = Start-Process -FilePath $exe -ArgumentList "--verify-runtime-evidence-live --cli-run --cli-exit-ms 3000" -PassThru -WindowStyle Hidden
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
    $process = Start-Process -FilePath $exe -ArgumentList "--verify-runtime-evidence" -PassThru -WindowStyle Hidden
    try {
        Wait-Process -Id $process.Id -Timeout 20 -ErrorAction Stop
    }
    catch {
        Write-Host "[WARN] Runtime process did not exit in time. Forcing stop after evidence collection window."
        Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
    }
}

# ★ stage-1 S1-1/S1-3/S1-4: 以降の正規化（manifest の同一性確認、runId の照合、artifactDetail の
#   再構築、run 単位ディレクトリへの複写）は isr-finalize-runtime-evidence.ps1 が行う。
#   ここではアプリを動かして実測 artifact を出させるところまでに留める。
$finalizeArgs = @{
    EvidenceRoot = $evidenceRoot
    RunId        = $runtimeRunId
}
if ($AllowSynthesis) { $finalizeArgs['AllowSynthesis'] = $true }
if (-not [string]::IsNullOrWhiteSpace($ScenarioId)) { $finalizeArgs['ScenarioId'] = $ScenarioId }

& (Join-Path $PSScriptRoot 'isr-finalize-runtime-evidence.ps1') @finalizeArgs
