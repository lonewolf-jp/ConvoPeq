$ErrorActionPreference = 'Stop'

# ★ 段階4: payload_tier_report.json の集計契約。
#   manifest は読まない（payload report 単体で完結させる）。
#   未測定 (status=not_measured) と不完全測定 (measurementComplete=false) を合格させない。
$data = . "$PSScriptRoot\isr-verify-common.ps1" `
    -ArtifactName "payload_tier_report.json" `
    -Schema "payload_tier_report_v1" `
    -RequiredKeys @("status", "violations", "rtLocalLeaks", "measurementComplete",
                    "transitionObserved", "topologyPublishCount", "families",
                    "familyObservations", "aggregateValidation", "nodeTierScan")

Assert-ValueInSet -Value $data.status -Allowed @("generated") -FieldName "status"

if ($data.measurementComplete -isnot [bool]) {
    throw "Field 'measurementComplete' must be boolean"
}

if (-not [bool]$data.measurementComplete) {
    throw "Payload tier measurement is incomplete (measurementComplete=false)"
}

Assert-NonNegativeInteger -Value $data.violations -FieldName "violations"
Assert-NonNegativeInteger -Value $data.rtLocalLeaks -FieldName "rtLocalLeaks"

Assert-NonNegativeInteger -Value $data.topologyPublishCount -FieldName "topologyPublishCount"

if ($data.transitionObserved -isnot [bool]) {
    throw "Field 'transitionObserved' must be boolean"
}

# ---- aggregateValidation の不変条件 ----------------------------------------
$aggregate = $data.aggregateValidation
if ($aggregate -isnot [System.Management.Automation.PSCustomObject]) {
    throw "Field 'aggregateValidation' must be an object"
}

foreach ($field in @('descriptorCount', 'evaluated', 'notEvaluated', 'accepted', 'rejected',
                     'skippedEmptyTopology', 'rejectedInvalidTier', 'rejectedForbiddenTier',
                     'rejectedRtLocalLeak', 'rejectedExternalPinnedWithoutLifetime',
                     'rejectedInlineImmutableWithExternalResource')) {
    Assert-HasProperty -Object $aggregate -Name $field
    Assert-NonNegativeInteger -Value $aggregate.$field -FieldName "aggregateValidation.$field"
}

$descriptorCount = [long]$aggregate.descriptorCount
$evaluated = [long]$aggregate.evaluated
$notEvaluated = [long]$aggregate.notEvaluated
$accepted = [long]$aggregate.accepted
$rejected = [long]$aggregate.rejected
$rejectedByReason = [long]$aggregate.rejectedInvalidTier `
    + [long]$aggregate.rejectedForbiddenTier `
    + [long]$aggregate.rejectedRtLocalLeak `
    + [long]$aggregate.rejectedExternalPinnedWithoutLifetime `
    + [long]$aggregate.rejectedInlineImmutableWithExternalResource

if ($descriptorCount -ne ($evaluated + $notEvaluated)) {
    throw "aggregateValidation invariant broken: descriptorCount != evaluated + notEvaluated"
}

if ($evaluated -ne ($accepted + $rejected)) {
    throw "aggregateValidation invariant broken: evaluated != accepted + rejected"
}

if ($rejected -ne $rejectedByReason) {
    throw "aggregateValidation invariant broken: rejected != sum(rejectedByReason)"
}

# ---- nodeTierScan ----------------------------------------------------------
$nodeScan = $data.nodeTierScan
if ($nodeScan -isnot [System.Management.Automation.PSCustomObject]) {
    throw "Field 'nodeTierScan' must be an object"
}

foreach ($field in @('nodeCount', 'rtLocalOnlyCount', 'forbiddenCount', 'invalidCount',
                     'externalPinnedCount')) {
    Assert-HasProperty -Object $nodeScan -Name $field
    Assert-NonNegativeInteger -Value $nodeScan.$field -FieldName "nodeTierScan.$field"
}

# ---- 計数式（設計 §2.3）----------------------------------------------------
$expectedRtLocalLeaks = [long]$aggregate.rejectedRtLocalLeak + [long]$nodeScan.rtLocalOnlyCount
if ([long]$data.rtLocalLeaks -ne $expectedRtLocalLeaks) {
    throw "rtLocalLeaks mismatch: expected=$expectedRtLocalLeaks actual=$($data.rtLocalLeaks)"
}

$expectedViolations = $rejected + [long]$nodeScan.forbiddenCount `
    + [long]$nodeScan.invalidCount + [long]$nodeScan.rtLocalOnlyCount

if ([long]$data.violations -ne $expectedViolations) {
    throw "violations mismatch: expected=$expectedViolations actual=$($data.violations)"
}

# ---- 実測値のゼロ要求（式の整合を確認した後で判定する）---------------------
if ([long]$data.violations -gt 0) {
    throw "Payload tier violations detected. violations=$($data.violations)"
}

if ([long]$data.rtLocalLeaks -gt 0) {
    throw "RTLocalOnly publish-boundary leak detected. rtLocalLeaks=$($data.rtLocalLeaks)"
}

# ---- family 集計 -----------------------------------------------------------
$allowedFamilies = @{
    'activeNode'     = 'InlineImmutable'
    'fadingNode'     = 'ImmutableShared'
    'transitionNext' = 'ImmutableShared'
}

Assert-IsArray -Value $data.families -FieldName "families"

$observedFamilies = @{}
$observationsTotal = [long]0

foreach ($family in $data.families) {
    if ($null -eq $family) {
        throw "Field 'families' must not contain null entries"
    }

    Assert-HasProperty -Object $family -Name "name"
    Assert-HasProperty -Object $family -Name "tier"
    Assert-HasProperty -Object $family -Name "observations"

    $name = [string]$family.name
    $tier = [string]$family.tier

    if ($name -eq 'retireSlot') {
        throw "Obsolete payload tier family is not allowed: $name"
    }

    if (-not $allowedFamilies.ContainsKey($name)) {
        throw "Unknown payload tier family: $name"
    }

    if ($tier -eq 'MutableAuthority' -or $tier -eq 'RTLocalOnly' -or $tier -eq 'Forbidden' -or $tier -eq 'Invalid') {
        throw "Forbidden payload tier value: family=$name tier=$tier"
    }

    if ($allowedFamilies[$name] -ne $tier) {
        throw "Payload tier mismatch: family=$name expected=$($allowedFamilies[$name]) actual=$tier"
    }

    if ($observedFamilies.ContainsKey($name)) {
        throw "Duplicate payload tier family: $name"
    }

    Assert-NonNegativeInteger -Value $family.observations -FieldName "$name.observations"
    $observedFamilies[$name] = [long]$family.observations
    $observationsTotal += [long]$family.observations
}

if ($observationsTotal -ne [long]$nodeScan.nodeCount) {
    throw "Family/node mismatch: sum(observations)=$observationsTotal nodeCount=$($nodeScan.nodeCount)"
}

$transitionObserved = [bool]$data.transitionObserved
$topologyPublishCount = [long]$data.topologyPublishCount

if ($topologyPublishCount -ge 1) {
    if (-not $observedFamilies.ContainsKey('activeNode') -or $observedFamilies['activeNode'] -lt 1) {
        throw "activeNode must be observed when topologyPublishCount >= 1"
    }
}

if ($transitionObserved) {
    foreach ($required in @('fadingNode', 'transitionNext')) {
        if (-not $observedFamilies.ContainsKey($required) -or $observedFamilies[$required] -lt 1) {
            throw "Missing transition family: $required (transitionObserved=true)"
        }
    }
}
else {
    foreach ($forbidden in @('fadingNode', 'transitionNext')) {
        if ($observedFamilies.ContainsKey($forbidden)) {
            throw "Unexpected transition family: $forbidden (transitionObserved=false)"
        }
    }
}

if ($observedFamilies.ContainsKey('transitionNext') -and -not $observedFamilies.ContainsKey('fadingNode')) {
    throw "transitionNext requires fadingNode"
}

Write-Host '[PASS] payload tier aggregate contract verified'
