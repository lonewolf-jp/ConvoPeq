$ErrorActionPreference = 'Stop'

# ★ 段階4: payload_tier_report.json の family / tier 契約（B-11 整合）。
#   retireSlot と MutableAuthority は現行 PayloadTier enum / closure builder に存在しない。
#   transition role は「実際に遷移を観測した run」だけで要求する。
$data = . "$PSScriptRoot\isr-verify-common.ps1" `
    -ArtifactName "payload_tier_report.json" `
    -Schema "payload_tier_report_v1" `
    -RequiredKeys @("status", "families", "violations", "topologyPublishCount", "transitionObserved")

Assert-ValueInSet -Value $data.status -Allowed @("generated", "ok") -FieldName "status"

$allowedFamilies = @{
    'activeNode'     = 'InlineImmutable'
    'fadingNode'     = 'ImmutableShared'
    'transitionNext' = 'ImmutableShared'
}

$forbiddenFamilies = @('retireSlot')
$forbiddenTiers = @('MutableAuthority', 'RTLocalOnly', 'Forbidden', 'Invalid')

Assert-IsArray -Value $data.families -FieldName "families"

$observedFamilies = @{}

foreach ($family in $data.families) {
    if ($null -eq $family) {
        throw "Field 'families' must not contain null entries"
    }

    Assert-HasProperty -Object $family -Name "name"
    Assert-HasProperty -Object $family -Name "tier"
    Assert-HasProperty -Object $family -Name "observations"

    $name = [string]$family.name
    $tier = [string]$family.tier

    if ([string]::IsNullOrWhiteSpace($name)) {
        throw "Family name must not be empty"
    }

    if ([string]::IsNullOrWhiteSpace($tier)) {
        throw "Family tier must not be empty: family=$name"
    }

    if ($forbiddenFamilies -contains $name) {
        throw "Obsolete payload tier family is not allowed: $name"
    }

    if (-not $allowedFamilies.ContainsKey($name)) {
        throw "Unknown payload tier family: $name"
    }

    if ($forbiddenTiers -contains $tier) {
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
}

Assert-NonNegativeInteger -Value $data.violations -FieldName "violations"
if ([long]$data.violations -gt 0) {
    throw "Payload tier violations detected. violations=$($data.violations)"
}

Assert-NonNegativeInteger -Value $data.topologyPublishCount -FieldName "topologyPublishCount"

if ($data.transitionObserved -isnot [bool]) {
    throw "Field 'transitionObserved' must be boolean"
}

$transitionObserved = [bool]$data.transitionObserved
$topologyPublishCount = [long]$data.topologyPublishCount

# 規則 1: トポロジ付き publish があるなら activeNode を観測している。
if ($topologyPublishCount -ge 1) {
    if (-not $observedFamilies.ContainsKey('activeNode')) {
        throw "Missing payload tier family assignment: activeNode (topologyPublishCount=$topologyPublishCount)"
    }

    if ($observedFamilies['activeNode'] -lt 1) {
        throw "activeNode.observations must be >= 1 when topologyPublishCount >= 1"
    }
}

# 規則 2 / 3: transition の観測有無と family の有無を双方向で一致させる。
if ($transitionObserved) {
    foreach ($required in @('fadingNode', 'transitionNext')) {
        if (-not $observedFamilies.ContainsKey($required)) {
            throw "Missing payload tier family assignment: $required (transitionObserved=true)"
        }

        if ($observedFamilies[$required] -lt 1) {
            throw "$required.observations must be >= 1 when transitionObserved=true"
        }
    }
}
else {
    foreach ($forbidden in @('fadingNode', 'transitionNext')) {
        if ($observedFamilies.ContainsKey($forbidden)) {
            throw "Unexpected payload tier family assignment: $forbidden (transitionObserved=false)"
        }
    }
}

# 規則 4: transitionNext があるなら fadingNode もある。
if ($observedFamilies.ContainsKey('transitionNext') -and -not $observedFamilies.ContainsKey('fadingNode')) {
    throw "transitionNext requires fadingNode (same fading runtime role)"
}

Write-Host '[PASS] payload tier family contract verified'
