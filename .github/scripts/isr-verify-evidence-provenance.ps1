$ErrorActionPreference = 'Stop'

$manifest = . "$PSScriptRoot\isr-verify-common.ps1" -ArtifactName "evidence_manifest.json" -Schema "evidence_manifest_v1" -RequiredKeys @("generationMode", "artifacts")

Assert-ValueInSet -Value $manifest.generationMode -Allowed @("seed", "runtime") -FieldName "generationMode"
Assert-IsArray -Value $manifest.artifacts -FieldName "artifacts"

$schemaByArtifact = @{
    "closure_graph.json"         = "closure_graph_v1"
    "mutation_fault_trace.json"  = "mutation_fault_trace_v1"
    "hb_graph_trace.json"        = "hb_trace_v1"
    "hb_violation_report.json"   = "hb_violation_report_v1"
    "retire_timeline.json"       = "retire_timeline_v2"
    "shutdown_trace.json"        = "shutdown_trace_v1"
    "retire_latency_report.json" = "retire_latency_report_v1"
    "payload_tier_report.json"   = "payload_tier_report_v1"
}

if ($manifest.generationMode -eq 'runtime') {
    $strictRuntimeMode = [string]$env:ISR_REQUIRE_RUNTIME_EVIDENCE -eq '1'

    Assert-HasProperty -Object $manifest -Name "runtimeRunId"
    $runtimeRunId = [string]$manifest.runtimeRunId
    if ([string]::IsNullOrWhiteSpace($runtimeRunId)) {
        throw "Manifest runtimeRunId must not be empty in runtime mode"
    }

    Assert-HasProperty -Object $manifest -Name "generatedAtNs"
    Assert-NonNegativeInteger -Value $manifest.generatedAtNs -FieldName "manifest.generatedAtNs"
    if ([long]$manifest.generatedAtNs -le 0) {
        throw "Manifest generatedAtNs must be > 0 in runtime mode"
    }

    if ($strictRuntimeMode) {
        if ($manifest.PSObject.Properties.Name -contains "generator") {
            $generator = [string]$manifest.generator
            if ($generator -eq 'isr-generate-runtime-evidence.ps1') {
                throw "Strict runtime mode prohibits synthetic generator-only evidence (generator=$generator)"
            }
        }
    }

    $artifactList = @($manifest.artifacts)
    if ($artifactList.Count -eq 0) {
        $evidenceRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\evidence"))
        if (Test-Path $evidenceRoot) {
            $artifactList = @(
                Get-ChildItem -Path $evidenceRoot -File -Filter "*.json" |
                Where-Object { $_.Name -ne "evidence_manifest.json" } |
                ForEach-Object { $_.Name }
            )
        }

        if ($artifactList.Count -eq 0) {
            throw "Runtime mode requires non-empty artifact list"
        }
    }

    $evidenceRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\evidence"))

    # ★ B-11 A-2: shutdown_trace は executor が v1 placeholder、実測 emitter が v4 を書く。
    #   実測値を受け入れるため、この artifact だけ schema を集合で判定する（後述の
    #   Assert-MeasuredArtifact 内）。他の artifact は単一 schema のまま。
    $shutdownTraceSchemas = @('shutdown_trace_v1', 'shutdown_trace_v4')

    foreach ($artifact in $artifactList) {
        $artifactName = [string]$artifact
        if (-not $schemaByArtifact.ContainsKey($artifactName)) {
            continue
        }

        if ($artifactName -eq 'shutdown_trace.json') {
            # 実測 emitter は v4、exporter の placeholder は v1 を書く。集合で判定する。
            $path = Join-Path $evidenceRoot $artifactName
            if (-not (Test-Path $path)) { throw "Artifact not found: $artifactName" }
            $raw = Get-Content -Path $path -Raw -Encoding UTF8
            if ([string]::IsNullOrWhiteSpace($raw)) { throw "Artifact is empty: $artifactName" }
            $data = $raw | ConvertFrom-Json
            if ($null -eq $data) { throw "Artifact JSON parse failed: $artifactName" }
            if ($shutdownTraceSchemas -notcontains [string]$data.schema) {
                throw "Schema mismatch for $artifactName. expected=$($shutdownTraceSchemas -join '|') actual=$($data.schema)"
            }
            foreach ($key in @('provenance', 'runId', 'generatedAtNs')) {
                Assert-HasProperty -Object $data -Name $key
            }
        }
        else {
            $data = . "$PSScriptRoot\isr-verify-common.ps1" -ArtifactName $artifactName -Schema $schemaByArtifact[$artifactName] -RequiredKeys @("provenance", "runId", "generatedAtNs")
        }

        if ([string]$data.provenance -ne 'runtime') {
            throw "Artifact provenance mismatch: $artifactName expected=runtime actual=$($data.provenance)"
        }

        if ([string]$data.runId -ne $runtimeRunId) {
            throw "Artifact runId mismatch: $artifactName artifactRunId=$($data.runId) runtimeRunId=$runtimeRunId"
        }

        Assert-NonNegativeInteger -Value $data.generatedAtNs -FieldName "$artifactName.generatedAtNs"
        if ([long]$data.generatedAtNs -le 0) {
            throw "Artifact generatedAtNs must be > 0: $artifactName"
        }

        if ($data.PSObject.Properties.Name -contains 'status' -and [string]$data.status -eq 'not_measured') {
            throw "Artifact is a placeholder (status=not_measured) and cannot satisfy the runtime evidence gate: $artifactName"
        }
    }

    # ---- ★ B-11 A-2: 実行モード別の必須集合 ----------------------------------
    #   manifest の自己申告（proofLevel / scenarioRun）と、要求されたモード
    #   （strict runtime / live）から、その run が証明だと名乗る artifact を決める。
    #   「ファイルがある」ことではなく「その run の実測である」ことを合格条件にする。
    $proofLevel = if ($manifest.PSObject.Properties.Name -contains 'proofLevel') { [string]$manifest.proofLevel } else { 'full' }
    if (-not ($manifest.PSObject.Properties.Name -contains 'proofLevel')) {
        Write-Host "[INFO] manifest has no proofLevel; treating the run as full proof scope (conservative)"
    }
    Assert-ValueInSet -Value $proofLevel -Allowed @('off', 'partial', 'full') -FieldName "manifest.proofLevel"

    $scenarioRun = ($manifest.PSObject.Properties.Name -contains 'scenarioRun') -and [bool]$manifest.scenarioRun
    $liveRequested = ($env:CONVO_ISR_LIVE_MODE -eq '1') -or
                     (Test-Path (Join-Path $evidenceRoot 'live_runtime_evidence.json'))

    $requiredArtifacts = New-Object 'System.Collections.Generic.List[string]'
    foreach ($name in @('mutation_fault_trace.json', 'closure_graph.json', 'retire_timeline.json', 'shutdown_trace.json')) {
        $requiredArtifacts.Add($name)
    }
    if ($proofLevel -ne 'off') {
        foreach ($name in @('hb_graph_trace.json', 'hb_violation_report.json')) {
            $requiredArtifacts.Add($name)
        }
    }
    if ($scenarioRun) {
        foreach ($name in @('retire_latency_report.json', 'payload_tier_report.json')) {
            $requiredArtifacts.Add($name)
        }
    }
    if ($liveRequested) {
        $requiredArtifacts.Add('live_runtime_evidence.json')
    }

    $detailByName = @{}
    if ($manifest.PSObject.Properties.Name -contains 'artifactDetail') {
        foreach ($entry in @($manifest.artifactDetail)) {
            if ($null -eq $entry) { continue }
            $detailByName[[string]$entry.name] = $entry
        }
    }

    foreach ($requiredName in $requiredArtifacts) {
        if (-not $detailByName.ContainsKey($requiredName)) {
            throw "Manifest artifactDetail is missing the required artifact: $requiredName (proofLevel=$proofLevel scenarioRun=$scenarioRun live=$liveRequested)"
        }

        $entry = $detailByName[$requiredName]
        if (-not [bool]$entry.measured) {
            throw "Required artifact is not measured: $requiredName provenance=$($entry.provenance) status=$($entry.status) reason=$($entry.reason)"
        }

        # manifest の申告だけを信用せず、実ファイルの内容と照合する。
        $path = Join-Path $evidenceRoot $requiredName
        if (-not (Test-Path $path)) {
            throw "Required artifact file is missing: $requiredName"
        }

        $raw = Get-Content -Path $path -Raw -Encoding UTF8
        if ([string]::IsNullOrWhiteSpace($raw)) {
            throw "Required artifact is empty: $requiredName"
        }

        $data = $raw | ConvertFrom-Json
        if ($null -eq $data) {
            throw "Required artifact JSON parse failed: $requiredName"
        }

        if ($requiredName -eq 'shutdown_trace.json') {
            if ($shutdownTraceSchemas -notcontains [string]$data.schema) {
                throw "Schema mismatch for $requiredName. expected=$($shutdownTraceSchemas -join '|') actual=$($data.schema)"
            }
        }
        elseif ($requiredName -eq 'live_runtime_evidence.json') {
            if ([string]$data.schema -ne 'live_runtime_evidence_v1') {
                throw "Schema mismatch for $requiredName. expected=live_runtime_evidence_v1 actual=$($data.schema)"
            }
        }
        elseif ($schemaByArtifact.ContainsKey($requiredName)) {
            if ([string]$data.schema -ne $schemaByArtifact[$requiredName]) {
                throw "Schema mismatch for $requiredName. expected=$($schemaByArtifact[$requiredName]) actual=$($data.schema)"
            }
        }

        if ([string]$data.provenance -ne 'runtime') {
            throw "Required artifact provenance mismatch: $requiredName expected=runtime actual=$($data.provenance)"
        }

        if ($data.PSObject.Properties.Name -contains 'runId' -and [string]$data.runId -ne $runtimeRunId) {
            throw "Required artifact runId mismatch: $requiredName artifactRunId=$($data.runId) runtimeRunId=$runtimeRunId"
        }

        if ($data.PSObject.Properties.Name -contains 'status' -and [string]$data.status -eq 'not_measured') {
            throw "Required artifact is a placeholder (status=not_measured): $requiredName"
        }
    }

    # ---- ★ B-11 A-5: proof scope と manifest の矛盾を許さない ----------------
    #   Release（proofLevel=off）は HB を証明範囲に含めない。したがって HB を
    #   measured と申告してはいけない（未測定と「違反なし」を同一視しない）。
    if ($proofLevel -eq 'off') {
        foreach ($hbName in @('hb_graph_trace.json', 'hb_violation_report.json')) {
            if ($detailByName.ContainsKey($hbName) -and [bool]$detailByName[$hbName].measured) {
                throw "Proof scope contradiction: proofLevel=off (Release) but $hbName claims measured=true"
            }
        }
    }

    # ---- 条件付き artifact: 未測定なら理由が要る ------------------------------
    foreach ($optionalName in @('publication_failure_log.json', 'publication_progress_log.json', 'deferred_health.json')) {
        if (-not $detailByName.ContainsKey($optionalName)) { continue }
        $entry = $detailByName[$optionalName]
        if (-not [bool]$entry.measured) {
            if ([string]::IsNullOrWhiteSpace([string]$entry.reason)) {
                throw "Optional artifact is not measured but carries no reason: $optionalName"
            }
            Write-Host "[INFO] optional artifact not measured: $optionalName reason=$($entry.reason)"
        }
    }

    Write-Host "[PASS] evidence provenance gate (runtime mode)"
    return
}

if ($manifest.generationMode -ne 'seed') {
    throw "Unsupported generationMode: $($manifest.generationMode)"
}

Assert-HasProperty -Object $manifest -Name "runId"
$seedRunId = [string]$manifest.runId
if ([string]::IsNullOrWhiteSpace($seedRunId)) {
    throw "Manifest runId must not be empty in seed mode"
}

$requiredArtifacts = @(
    "closure_graph.json",
    "mutation_fault_trace.json",
    "hb_graph_trace.json",
    "hb_violation_report.json",
    "retire_timeline.json",
    "shutdown_trace.json",
    "retire_latency_report.json",
    "payload_tier_report.json"
)

$manifestSet = New-Object 'System.Collections.Generic.HashSet[string]'
foreach ($name in @($manifest.artifacts)) {
    [void]$manifestSet.Add([string]$name)
}

foreach ($artifact in $requiredArtifacts) {
    if (-not $manifestSet.Contains($artifact)) {
        throw "Manifest missing required artifact entry: $artifact"
    }

    $data = . "$PSScriptRoot\isr-verify-common.ps1" -ArtifactName $artifact -Schema $schemaByArtifact[$artifact] -RequiredKeys @("provenance", "runId")

    if ([string]$data.provenance -ne 'seed') {
        throw "Artifact provenance mismatch: $artifact expected=seed actual=$($data.provenance)"
    }

    if ([string]$data.runId -ne $seedRunId) {
        throw "Artifact runId mismatch: $artifact artifactRunId=$($data.runId) manifestRunId=$seedRunId"
    }
}

Write-Host "[PASS] evidence provenance gate (seed mode)"
