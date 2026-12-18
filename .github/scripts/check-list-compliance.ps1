Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$srcDir = Join-Path $repoRoot "src"
$script:PrintedRgFallbackInfo = $false

if (-not (Test-Path $srcDir)) {
    Write-Error "Target directory not found: $srcDir"
    exit 2
}

function Invoke-RgLines {
    param(
        [Parameter(Mandatory = $true)][string]$Pattern,
        [Parameter(Mandatory = $true)][string[]]$Targets
    )

    $rgAvailable = $null -ne (Get-Command rg -ErrorAction SilentlyContinue)
    $results = @()
    foreach ($target in $Targets) {
        if (-not (Test-Path -LiteralPath $target)) {
            continue
        }

        if ($rgAvailable) {
            $out = & rg -n --hidden -e $Pattern -- $target 2>$null
            if ($LASTEXITCODE -eq 0 -and $out) {
                $results += $out
            }
            continue
        }

        $candidateFiles = @()
        if (Test-Path -LiteralPath $target -PathType Container) {
            $candidateFiles = Get-ChildItem -LiteralPath $target -Recurse -File -ErrorAction SilentlyContinue
        }
        else {
            $candidateFiles = Get-Item -LiteralPath $target -ErrorAction SilentlyContinue
        }

        foreach ($file in $candidateFiles) {
            $lineNumber = 0
            foreach ($line in Get-Content -LiteralPath $file.FullName -ErrorAction SilentlyContinue) {
                $lineNumber++
                if ([regex]::IsMatch([string]$line, $Pattern)) {
                    $results += ("{0}:{1}:{2}" -f $file.FullName, $lineNumber, $line)
                }
            }
        }
    }

    if ((-not $rgAvailable) -and (-not $script:PrintedRgFallbackInfo)) {
        Write-Host "INFO: 'rg' not found. Falling back to Select-String scan."
        $script:PrintedRgFallbackInfo = $true
    }

    return $results
}

$violations = New-Object System.Collections.Generic.List[object]
$warnings = New-Object System.Collections.Generic.List[object]

function Add-Failure {
    param([string]$RuleId, [string]$Message, [string]$Line)
    $violations.Add([PSCustomObject]@{ Rule = $RuleId; Message = $Message; Line = $Line }) | Out-Null
}

function Add-Warn {
    param([string]$RuleId, [string]$Message, [string]$Line)
    $warnings.Add([PSCustomObject]@{ Rule = $RuleId; Message = $Message; Line = $Line }) | Out-Null
}

function Get-RgLineNumber {
    param([Parameter(Mandatory = $true)][string]$MatchLine)

    $m = [regex]::Match($MatchLine, '^(\d+):')
    if ($m.Success) {
        return [int]$m.Groups[1].Value
    }

    $m = [regex]::Match($MatchLine, '^.+:(\d+):')
    if (-not $m.Success) {
        throw "Unable to parse rg line number from: $MatchLine"
    }

    return [int]$m.Groups[1].Value
}

# ------------------------------------------------------------
# list.md 15.1 危険コメント
# ------------------------------------------------------------
$dangerCommentPattern = '(//|/\*).*\b(TODO|FIXME|workaround|quick\s+fix|just\s+for\s+now|temporary)\b'
$dangerHits = Invoke-RgLines -Pattern $dangerCommentPattern -Targets @($srcDir)
foreach ($m in $dangerHits) {
    if ($m -match 'NOLINT\(danger-comment\)') { continue }
    Add-Failure -RuleId '15.1' -Message 'Danger comment token detected' -Line $m
}

# ------------------------------------------------------------
# list.md 2.x RT safety checks (主要RTファイル)
# ------------------------------------------------------------
$rtFiles = @(
    (Join-Path $srcDir 'audioengine\AudioEngine.Processing.DSPCoreDouble.cpp'),
    (Join-Path $srcDir 'audioengine\AudioEngine.Processing.DSPCoreFloat.cpp'),
    (Join-Path $srcDir 'audioengine\AudioEngine.Processing.DSPCoreIO.cpp'),
    (Join-Path $srcDir 'convolver\ConvolverProcessor.Runtime.cpp'),
    (Join-Path $srcDir 'eqprocessor\EQProcessor.Processing.cpp')
)

$rtAllocPattern = 'new\b|delete\b|malloc|calloc|realloc|free\b|_aligned_malloc|mkl_malloc|mkl_free|setSize\s*\(|resize\s*\(|reserve\s*\(|push_back\s*\(|emplace_back\s*\('
$rtAllocHits = Invoke-RgLines -Pattern $rtAllocPattern -Targets $rtFiles
foreach ($m in $rtAllocHits) {
    # コメントによる誤検知を除外（実装行のみ）
    if ($m -notmatch '://|//|/\*') {
        Add-Failure -RuleId '2.1' -Message 'Allocation-like token in RT file' -Line $m
    }
}

$rtLockPattern = 'std::mutex|std::lock_guard|std::unique_lock|std::shared_mutex|std::condition_variable|CriticalSection|ScopedLock|WaitableEvent|std::future|std::promise|std::async'
$rtLockHits = Invoke-RgLines -Pattern $rtLockPattern -Targets $rtFiles
foreach ($m in $rtLockHits) {
    Add-Failure -RuleId '2.2' -Message 'Lock/blocking token in RT file' -Line $m
}

$rtExPattern = '\bthrow\b|\btry\b|\bcatch\b|__try|__except'
$rtExHits = Invoke-RgLines -Pattern $rtExPattern -Targets $rtFiles
foreach ($m in $rtExHits) {
    Add-Failure -RuleId '2.3' -Message 'Exception token in RT file' -Line $m
}

$rtIoPattern = 'Logger::writeToLog|\bDBG\s*\(|printf\s*\(|std::cout|MessageManager|File::|std::ifstream|std::ofstream'
$rtIoHits = Invoke-RgLines -Pattern $rtIoPattern -Targets $rtFiles
foreach ($m in $rtIoHits) {
    if ($m -match 'NOLINT\(rt-logger\)') { continue }
    Add-Failure -RuleId '2.5' -Message 'Logging/I-O token in RT file' -Line $m
}

$rtRetirePattern = '\benqueueRetire\s*\('
$rtRetireHits = Invoke-RgLines -Pattern $rtRetirePattern -Targets $rtFiles
foreach ($m in $rtRetireHits) {
    Add-Failure -RuleId '2.7' -Message 'Retire enqueue direct call in RT file' -Line $m
}

# ------------------------------------------------------------
# v5.5.1 fail-stop: Rule-4 worker runtime pointer direct reference禁止
# ------------------------------------------------------------
$rule4Targets = @(
    (Join-Path $srcDir 'audioengine\AudioEngine.RebuildDispatch.cpp')
)
$rule4Pattern = 'task\.currentDSP|activeRuntimeDSPSlot|fadingRuntimeDSPSlot|shareConvolutionEngineFrom\('
$rule4Hits = Invoke-RgLines -Pattern $rule4Pattern -Targets $rule4Targets
foreach ($m in $rule4Hits) {
    # 構造体メンバ宣言は許容（利用を禁止）
    if ($m -match 'task\.currentDSP\s*=\s*nullptr\s*;') {
        continue
    }
    Add-Failure -RuleId '4.0' -Message 'Worker runtime pointer/reference token detected in rebuild path' -Line $m
}

# ------------------------------------------------------------
# list.md 3.1 dot-call atomic 禁止（既存スクリプトを再利用）
# ------------------------------------------------------------
$dotCallScript = Join-Path $PSScriptRoot 'check-src-atomic-dotcall.ps1'
& powershell -NoProfile -ExecutionPolicy Bypass -File $dotCallScript
if ($LASTEXITCODE -ne 0) {
    Add-Failure -RuleId '3.1' -Message 'Strict atomic dot-call scan failed' -Line $dotCallScript
}

# ------------------------------------------------------------
# list.md 7.1 delete/free 監査（deferred reclaim は許可）
# ------------------------------------------------------------
$ownershipPattern = '\bdelete\b|\bfree\s*\('
$ownershipHits = Invoke-RgLines -Pattern $ownershipPattern -Targets @($srcDir)
foreach ($m in $ownershipHits) {
    # '= delete;' (copy/move禁止宣言) は対象外
    if ($m -match '=\s*delete\s*;') {
        continue
    }

    # コメント行のヒットは対象外
    if ($m -match ':\d+:\s*(//|/\*)') {
        continue
    }

    $allowed = (
        $m -match 'enqueueDeferredDeleteNonRt' -or
        $m -match 'retireStereoConvolver' -or
        $m -match 'unique_ptr' -or
        $m -match '直接 delete 禁止' -or
        $m -match 'static\s+void\s+delete[A-Za-z0-9_]*\s*\(' -or
        $m -match 'EQProcessor\.Core\.cpp:\d+:\s*void\s+deleteEQStatePtr\s*\(void\*\s+p\)\s+noexcept\s*\{\s*delete\s+static_cast<EQProcessor::EQState\*>\(p\);\s*\}' -or
        $m -match 'EQProcessor\.Core\.cpp:\d+:\s*void\s+deleteBandNodePtr\s*\(void\*\s+p\)\s+noexcept\s*\{\s*delete\s+static_cast<EQProcessor::BandNode\*>\(p\);\s*\}' -or
        $m -match 'ISRRTExecution\.cpp:\d+:\s*delete\[\]\s+buf;' -or
        $m -match 'AudioEngine\.Commit\.cpp:\d+:\s*delete\s+static_cast<AudioEngine::PublicationIntent\*>\(ptr\);' -or
        $m -match 'AudioEngine\.Commit\.cpp:\d+:\s*delete\s+intent;'
    )

    if (-not $allowed) {
        Add-Warn -RuleId '7.1' -Message 'delete/free token needs manual ownership review' -Line $m
    }
}

# ------------------------------------------------------------
# list.md 1.1.5 UI staging direct setter 監査（warning）
# ------------------------------------------------------------
$audioEngineHeader = Join-Path $srcDir 'audioengine\AudioEngine.h'
$uiMutatePattern = 'uiConvolverProcessor\.set[A-Za-z0-9_]+\('
$uiMutateHits = Invoke-RgLines -Pattern $uiMutatePattern -Targets @($audioEngineHeader)
foreach ($m in $uiMutateHits) {
    $isSanctionedWrapper = (
        $m -match 'uiConvolverProcessor\.setMix\(' -or
        $m -match 'uiConvolverProcessor\.setSmoothingTime\('
    )

    if ($isSanctionedWrapper) {
        continue
    }

    Add-Warn -RuleId '1.1.5' -Message 'UI staging setter detected; ensure rebuild/snapshot path is used' -Line $m
}

# ------------------------------------------------------------
# list.md 1.1.6 Publish ownership / freeze / seal boundary
# ------------------------------------------------------------
$runtimeBuilderCpp = Join-Path $srcDir 'audioengine\RuntimeBuilder.cpp'
$runtimeBuilderHeader = Join-Path $srcDir 'audioengine\RuntimeBuilder.h'
$publishExecutorHeader = Join-Path $srcDir 'audioengine\RuntimePublishExecutor.h'

function Remove-CppComments {
    param([string]$Text)
    if ([string]::IsNullOrEmpty($Text)) {
        return ''
    }
    $withoutBlock = [regex]::Replace($Text, '/\*.*?\*/', '', [System.Text.RegularExpressions.RegexOptions]::Singleline)
    return [regex]::Replace($withoutBlock, '(?m)//.*$', '')
}

function Get-CppBraceBlock {
    param(
        [string]$Text,
        [string]$StartPattern
    )
    if ([string]::IsNullOrEmpty($Text)) {
        return $null
    }
    $m = [regex]::Match($Text, $StartPattern, [System.Text.RegularExpressions.RegexOptions]::Singleline)
    if (-not $m.Success) {
        return $null
    }
    $open = $Text.IndexOf('{', $m.Index + $m.Length - 1)
    if ($open -lt 0) {
        return $null
    }

    $depth = 0
    $inLine = $false
    $inBlock = $false
    $inString = $false
    $inChar = $false
    $escape = $false
    for ($i = $open; $i -lt $Text.Length; $i++) {
        $c = [int]$Text[$i]
        $n = 0
        if (($i + 1) -lt $Text.Length) {
            $n = [int]$Text[$i + 1]
        }
        if ($inLine) {
            if ($c -eq 10 -or $c -eq 13) { $inLine = $false }
            continue
        }
        if ($inBlock) {
            if ($c -eq 42 -and $n -eq 47) { $inBlock = $false; $i++ }
            continue
        }
        if ($inString) {
            if ($escape) { $escape = $false }
            elseif ($c -eq 92) { $escape = $true }
            elseif ($c -eq 34) { $inString = $false }
            continue
        }
        if ($inChar) {
            if ($escape) { $escape = $false }
            elseif ($c -eq 92) { $escape = $true }
            elseif ($c -eq 39) { $inChar = $false }
            continue
        }
        if ($c -eq 47 -and $n -eq 47) { $inLine = $true; $i++; continue }
        if ($c -eq 47 -and $n -eq 42) { $inBlock = $true; $i++; continue }
        if ($c -eq 34) { $inString = $true; continue }
        if ($c -eq 39) { $inChar = $true; continue }
        if ($c -eq 123) {
            $depth++
        }
        elseif ($c -eq 125) {
            $depth--
            if ($depth -eq 0) {
                return $Text.Substring($open + 1, $i - $open - 1)
            }
        }
    }
    return $null
}

$runtimeBuilderCppText = ''
if (Test-Path -LiteralPath $runtimeBuilderCpp) { $runtimeBuilderCppText = Get-Content -LiteralPath $runtimeBuilderCpp -Raw -Encoding UTF8 }
$runtimeBuilderHeaderText = ''
if (Test-Path -LiteralPath $runtimeBuilderHeader) { $runtimeBuilderHeaderText = Get-Content -LiteralPath $runtimeBuilderHeader -Raw -Encoding UTF8 }
$audioEngineHeaderText = ''
if (Test-Path -LiteralPath $audioEngineHeader) { $audioEngineHeaderText = Get-Content -LiteralPath $audioEngineHeader -Raw -Encoding UTF8 }
$publishExecutorHeaderText = ''
if (Test-Path -LiteralPath $publishExecutorHeader) { $publishExecutorHeaderText = Get-Content -LiteralPath $publishExecutorHeader -Raw -Encoding UTF8 }

if ([string]::IsNullOrEmpty($runtimeBuilderCppText)) {
    Add-Failure -RuleId '1.1.6' -Message 'B-1 RuntimeBuilder.cpp is missing or unreadable' -Line 'src/audioengine/RuntimeBuilder.cpp'
}
if ([string]::IsNullOrEmpty($runtimeBuilderHeaderText)) {
    Add-Failure -RuleId '1.1.6' -Message 'B-3 RuntimeBuilder.h is missing or unreadable' -Line 'src/audioengine/RuntimeBuilder.h'
}
if ([string]::IsNullOrEmpty($audioEngineHeaderText)) {
    Add-Failure -RuleId '1.1.6' -Message 'B-3 AudioEngine.h is missing or unreadable' -Line 'src/audioengine/AudioEngine.h'
}
if ([string]::IsNullOrEmpty($publishExecutorHeaderText)) {
    Add-Failure -RuleId '1.1.6' -Message 'B-2 RuntimePublishExecutor.h is missing or unreadable' -Line 'src/audioengine/RuntimePublishExecutor.h'
}

# B-1: Bootstrap builder freezes before returning LeasedPublishWorld with moved World and Lease state.
$leasedReturnPattern = 'return\s+AudioEngine::LeasedPublishWorld\s*\(\s*std::move\s*\(\s*worldOwner\s*\)\s*,\s*lease\.state_\s*\)\s*;'
$rawWorldReturnPattern = 'return\s+worldOwner\s*;'
if (-not [string]::IsNullOrEmpty($runtimeBuilderCppText)) {
    $bootstrapBody = Get-CppBraceBlock -Text $runtimeBuilderCppText -StartPattern 'RuntimeBuilder::createBootstrapWorld\s*\('
    if ($null -eq $bootstrapBody -or $bootstrapBody.Length -eq 0) {
        Add-Failure -RuleId '1.1.6' -Message 'B-1 Bootstrap builder body not found' -Line 'src/audioengine/RuntimeBuilder.cpp::createBootstrapWorld'
    }
    else {
        $bootstrapCode = Remove-CppComments -Text $bootstrapBody
        $bootstrapFreeze = [regex]::Matches($bootstrapCode, 'worldOwner\s*->\s*freeze\s*\(\s*\)\s*;')
        $bootstrapRuntimeVersion = [regex]::Matches($bootstrapCode, 'worldOwner\s*->\s*runtimeVersion\s*=')
        $bootstrapTransitionId = [regex]::Matches($bootstrapCode, 'worldOwner\s*->\s*transitionId\s*=')
        $bootstrapReturns = [regex]::Matches($bootstrapCode, $leasedReturnPattern)
        $bootstrapRawReturns = [regex]::Matches($bootstrapCode, $rawWorldReturnPattern)
        if ($bootstrapFreeze.Count -eq 0) {
            Add-Failure -RuleId '1.1.6' -Message 'B-1 Bootstrap builder must freeze worldOwner' -Line 'src/audioengine/RuntimeBuilder.cpp::createBootstrapWorld'
        }
        if ($bootstrapRuntimeVersion.Count -eq 0 -or $bootstrapTransitionId.Count -eq 0) {
            Add-Failure -RuleId '1.1.6' -Message 'B-1 Bootstrap builder pre-freeze runtimeVersion/transitionId assignments missing' -Line 'src/audioengine/RuntimeBuilder.cpp::createBootstrapWorld'
        }
        if ($bootstrapCode -match 'worldOwner\s*->\s*sealRecursively\s*\(') {
            Add-Failure -RuleId '1.1.6' -Message 'B-1 Bootstrap builder must use freeze() instead of sealRecursively()' -Line 'src/audioengine/RuntimeBuilder.cpp::createBootstrapWorld'
        }
        if ($bootstrapReturns.Count -eq 0) {
            Add-Failure -RuleId '1.1.6' -Message 'B-1 Bootstrap builder must return LeasedPublishWorld(std::move(worldOwner), lease.state_)' -Line 'src/audioengine/RuntimeBuilder.cpp::createBootstrapWorld'
        }
        if ($bootstrapRawReturns.Count -gt 0) {
            Add-Failure -RuleId '1.1.6' -Message 'B-1 Bootstrap builder must not return raw worldOwner' -Line 'src/audioengine/RuntimeBuilder.cpp::createBootstrapWorld'
        }
        foreach ($freezeMatch in $bootstrapFreeze) {
            $runtimeVersionBefore = $false
            $transitionIdBefore = $false
            foreach ($rvMatch in $bootstrapRuntimeVersion) {
                if ($rvMatch.Index -lt $freezeMatch.Index) { $runtimeVersionBefore = $true; break }
            }
            foreach ($tidMatch in $bootstrapTransitionId) {
                if ($tidMatch.Index -lt $freezeMatch.Index) { $transitionIdBefore = $true; break }
            }
            if (-not $runtimeVersionBefore -or -not $transitionIdBefore) {
                Add-Failure -RuleId '1.1.6' -Message 'B-1 Bootstrap freeze() must follow runtimeVersion/transitionId assignments' -Line 'src/audioengine/RuntimeBuilder.cpp::createBootstrapWorld'
                break
            }
        }
        foreach ($returnMatch in $bootstrapReturns) {
            $freezeBefore = $false
            foreach ($freezeMatch in $bootstrapFreeze) {
                if ($freezeMatch.Index -lt $returnMatch.Index) {
                    $freezeBefore = $true
                    break
                }
            }
            if (-not $freezeBefore) {
                Add-Failure -RuleId '1.1.6' -Message 'B-1 Bootstrap freeze() must precede LeasedPublishWorld return' -Line 'src/audioengine/RuntimeBuilder.cpp::createBootstrapWorld'
                break
            }
        }
    }

    # B-2: Normal builder keeps ownership transfer in LeasedPublishWorld and does not freeze/seal.
    $normalBody = Get-CppBraceBlock -Text $runtimeBuilderCppText -StartPattern 'RuntimeBuilder::buildRuntimePublishWorld\s*\('
    if ($null -eq $normalBody -or $normalBody.Length -eq 0) {
        Add-Failure -RuleId '1.1.6' -Message 'B-2 Normal publish builder body not found' -Line 'src/audioengine/RuntimeBuilder.cpp::buildRuntimePublishWorld'
    }
    else {
        $normalCode = Remove-CppComments -Text $normalBody
        $normalReturns = [regex]::Matches($normalCode, $leasedReturnPattern)
        $normalRawReturns = [regex]::Matches($normalCode, $rawWorldReturnPattern)
        if ($normalReturns.Count -eq 0) {
            Add-Failure -RuleId '1.1.6' -Message 'B-2 Normal publish builder must return LeasedPublishWorld(std::move(worldOwner), lease.state_)' -Line 'src/audioengine/RuntimeBuilder.cpp::buildRuntimePublishWorld'
        }
        if ($normalRawReturns.Count -gt 0) {
            Add-Failure -RuleId '1.1.6' -Message 'B-2 Normal publish builder must not return raw worldOwner' -Line 'src/audioengine/RuntimeBuilder.cpp::buildRuntimePublishWorld'
        }
        if ($normalCode -match 'worldOwner\s*->\s*freeze\s*\(') {
            Add-Failure -RuleId '1.1.6' -Message 'B-2 Normal publish builder must not call freeze(); seal belongs to PublishExecutor' -Line 'src/audioengine/RuntimeBuilder.cpp::buildRuntimePublishWorld'
        }
        if ($normalCode -match 'sealRecursively\s*\(') {
            Add-Failure -RuleId '1.1.6' -Message 'B-2 Normal publish builder must not call sealRecursively(); seal belongs to PublishExecutor' -Line 'src/audioengine/RuntimeBuilder.cpp::buildRuntimePublishWorld'
        }
    }

    # Preserve previous 1.1.6 guarantee: Builder / AudioEngine.h must not seal worldOwner directly.
    $builderSealHits = @()
    if ($runtimeBuilderCppText -match 'worldOwner\s*->\s*sealRecursively\s*\(') {
        $builderSealHits += 'src/audioengine/RuntimeBuilder.cpp'
    }
    if ($audioEngineHeaderText -match 'worldOwner\s*->\s*sealRecursively\s*\(') {
        $builderSealHits += 'src/audioengine/AudioEngine.h'
    }
    if ($builderSealHits.Count -gt 0) {
        Add-Failure -RuleId '1.1.6' -Message 'B-1/B-2 Builder and AudioEngine.h must not call worldOwner->sealRecursively(); freeze/seal boundary violation' -Line ($builderSealHits -join ', ')
    }
}

# B-2: PublishExecutor seals before authority.publish only on the live hasOwner / !staleIdleBasis branch.
if (-not [string]::IsNullOrEmpty($publishExecutorHeaderText)) {
    $executeBody = Get-CppBraceBlock -Text $publishExecutorHeaderText -StartPattern 'void\s+executePublish\s*\('
    if ($null -eq $executeBody -or $executeBody.Length -eq 0) {
        Add-Failure -RuleId '1.1.6' -Message 'B-2 PublishExecutor::executePublish body not found' -Line 'src/audioengine/RuntimePublishExecutor.h::executePublish'
    }
    else {
        $executeCode = Remove-CppComments -Text $executeBody
        $staleFormula = [regex]::Match($executeCode, 'const\s+bool\s+staleIdleBasis\s*=.*?;', [System.Text.RegularExpressions.RegexOptions]::Singleline)
        if (-not $staleFormula.Success) {
            Add-Failure -RuleId '1.1.6' -Message 'B-2 staleIdleBasis guard definition not found' -Line 'src/audioengine/RuntimePublishExecutor.h::executePublish'
        }
        else {
            $formulaText = $staleFormula.Value
            if (($formulaText -notmatch 'p\.decision\.idleMirror') -or
                ($formulaText -notmatch 'previousSequenceId') -or
                ($formulaText -notmatch 'getLastCommittedPublicationSequence\s*\(') -or
                ($formulaText -notmatch 'idleCurrentMismatch')) {
                Add-Failure -RuleId '1.1.6' -Message 'B-2 staleIdleBasis guard must retain idleMirror / previousSequenceId / lastCommitted / idleCurrentMismatch conditions' -Line 'src/audioengine/RuntimePublishExecutor.h::executePublish'
            }
        }

        $allPublish = [regex]::Matches($executeCode, '\bauthority\.publish\s*\(')
        $allSeal = [regex]::Matches($executeCode, 'sealRecursively\s*\(\s*\)')
        if ($allPublish.Count -eq 0) {
            Add-Failure -RuleId '1.1.6' -Message 'B-2 PublishExecutor must call authority.publish()' -Line 'src/audioengine/RuntimePublishExecutor.h::executePublish'
        }
        if ($allSeal.Count -eq 0) {
            Add-Failure -RuleId '1.1.6' -Message 'B-2 PublishExecutor must call sealRecursively() before publish' -Line 'src/audioengine/RuntimePublishExecutor.h::executePublish'
        }

        $hasOwnerBranch = Get-CppBraceBlock -Text $executeCode -StartPattern 'if\s*\(\s*hasOwner\s*\)'
        if ($null -eq $hasOwnerBranch -or $hasOwnerBranch.Length -eq 0) {
            Add-Failure -RuleId '1.1.6' -Message 'B-2 PublishExecutor publish path must be gated by if (hasOwner)' -Line 'src/audioengine/RuntimePublishExecutor.h::executePublish'
        }
        else {
            $liveBranch = Get-CppBraceBlock -Text $hasOwnerBranch -StartPattern 'if\s*\(\s*!\s*staleIdleBasis\s*\)'
            if ($null -eq $liveBranch -or $liveBranch.Length -eq 0) {
                Add-Failure -RuleId '1.1.6' -Message 'B-2 PublishExecutor publish path must be gated by if (!staleIdleBasis)' -Line 'src/audioengine/RuntimePublishExecutor.h::executePublish'
            }
            else {
                $livePublish = [regex]::Matches($liveBranch, '\bauthority\.publish\s*\(')
                $liveSeal = [regex]::Matches($liveBranch, 'sealRecursively\s*\(\s*\)')
                if ($allPublish.Count -ne $livePublish.Count -or $livePublish.Count -ne 1) {
                    Add-Failure -RuleId '1.1.6' -Message 'B-2 authority.publish() must occur exactly once inside hasOwner / !staleIdleBasis' -Line 'src/audioengine/RuntimePublishExecutor.h::executePublish'
                }
                if ($allSeal.Count -ne $liveSeal.Count -or $liveSeal.Count -ne 1) {
                    Add-Failure -RuleId '1.1.6' -Message 'B-2 sealRecursively() must occur exactly once inside hasOwner / !staleIdleBasis' -Line 'src/audioengine/RuntimePublishExecutor.h::executePublish'
                }
                if ($liveSeal.Count -gt 0 -and $livePublish.Count -gt 0 -and $liveSeal[0].Index -ge $livePublish[0].Index) {
                    Add-Failure -RuleId '1.1.6' -Message 'B-2 sealRecursively() must precede authority.publish()' -Line 'src/audioengine/RuntimePublishExecutor.h::executePublish'
                }
            }
        }
    }
}

# B-3: LeasedPublishWorld holds World ownership and matching Lease state, move-only.
$leasedClassBody = Get-CppBraceBlock -Text $audioEngineHeaderText -StartPattern 'class\s+LeasedPublishWorld\b'
if ($null -eq $leasedClassBody -or $leasedClassBody.Length -eq 0) {
    Add-Failure -RuleId '1.1.6' -Message 'B-3 LeasedPublishWorld class body not found' -Line 'src/audioengine/AudioEngine.h::LeasedPublishWorld'
}
else {
    $leasedClassCode = Remove-CppComments -Text $leasedClassBody
    if ($leasedClassCode -notmatch 'convo::aligned_unique_ptr\s*<\s*RuntimePublishWorld\s*>\s+world_\s*;') {
        Add-Failure -RuleId '1.1.6' -Message 'B-3 LeasedPublishWorld must own aligned_unique_ptr<RuntimePublishWorld> world_' -Line 'src/audioengine/AudioEngine.h::LeasedPublishWorld'
    }
    if ($leasedClassCode -notmatch 'std::shared_ptr\s*<\s*PublishProducerLeaseState\s*>\s+leaseState_\s*;') {
        Add-Failure -RuleId '1.1.6' -Message 'B-3 LeasedPublishWorld must hold shared_ptr<PublishProducerLeaseState> leaseState_' -Line 'src/audioengine/AudioEngine.h::LeasedPublishWorld'
    }
    if ($leasedClassCode -notmatch 'LeasedPublishWorld\s*\(\s*const\s+LeasedPublishWorld\s*&\s*\)\s*=\s*delete\s*;') {
        Add-Failure -RuleId '1.1.6' -Message 'B-3 LeasedPublishWorld copy constructor must be deleted' -Line 'src/audioengine/AudioEngine.h::LeasedPublishWorld'
    }
    if ($leasedClassCode -notmatch 'LeasedPublishWorld&\s*operator=\s*\(\s*const\s+LeasedPublishWorld\s*&\s*\)\s*=\s*delete\s*;') {
        Add-Failure -RuleId '1.1.6' -Message 'B-3 LeasedPublishWorld copy assignment must be deleted' -Line 'src/audioengine/AudioEngine.h::LeasedPublishWorld'
    }
    $leasedMoveCtorPattern = 'LeasedPublishWorld\s*\(\s*LeasedPublishWorld\s*&&\s*other\s*\)\s*noexcept\s*:\s*world_\s*\(\s*std::move\s*\(\s*other\.world_\s*\)\s*\)\s*,\s*leaseState_\s*\(\s*std::move\s*\(\s*other\.leaseState_\s*\)\s*\)\s*\{\s*\}'
    if ($leasedClassCode -notmatch $leasedMoveCtorPattern) {
        Add-Failure -RuleId '1.1.6' -Message 'B-3 LeasedPublishWorld move constructor must move world_ and leaseState_' -Line 'src/audioengine/AudioEngine.h::LeasedPublishWorld'
    }
    $leasedMoveAssignBody = Get-CppBraceBlock -Text $leasedClassCode -StartPattern 'LeasedPublishWorld&\s*operator=\s*\(\s*LeasedPublishWorld\s*&&\s*other\s*\)'
    if ($null -eq $leasedMoveAssignBody -or $leasedMoveAssignBody.Length -eq 0) {
        Add-Failure -RuleId '1.1.6' -Message 'B-3 LeasedPublishWorld move assignment not found' -Line 'src/audioengine/AudioEngine.h::LeasedPublishWorld'
    }
    else {
        if (($leasedMoveAssignBody -notmatch 'world_\s*=\s*std::move\s*\(\s*other\.world_\s*\)') -or
            ($leasedMoveAssignBody -notmatch 'leaseState_\s*=\s*std::move\s*\(\s*other\.leaseState_\s*\)')) {
            Add-Failure -RuleId '1.1.6' -Message 'B-3 LeasedPublishWorld move assignment must transfer world_ and leaseState_' -Line 'src/audioengine/AudioEngine.h::LeasedPublishWorld'
        }
    }
    $leasedPrivateCtorPattern = 'LeasedPublishWorld\s*\(\s*convo::aligned_unique_ptr\s*<\s*RuntimePublishWorld\s*>\s+world\s*,\s*std::shared_ptr\s*<\s*PublishProducerLeaseState\s*>\s+leaseState\s*\)\s*noexcept\s*:\s*world_\s*\(\s*std::move\s*\(\s*world\s*\)\s*\)\s*,\s*leaseState_\s*\(\s*std::move\s*\(\s*leaseState\s*\)\s*\)'
    if ($leasedClassCode -notmatch $leasedPrivateCtorPattern) {
        Add-Failure -RuleId '1.1.6' -Message 'B-3 LeasedPublishWorld constructor must take ownership of World and Lease state' -Line 'src/audioengine/AudioEngine.h::LeasedPublishWorld'
    }
    if ($leasedClassCode -match '\bsealRecursively\s*\(' -or $leasedClassCode -match '\bfreeze\s*\(') {
        Add-Failure -RuleId '1.1.6' -Message 'B-3 LeasedPublishWorld must not perform freeze()/sealRecursively(); those belong to Builder/PublishExecutor' -Line 'src/audioengine/AudioEngine.h::LeasedPublishWorld'
    }
    $boundToLeaseBody = Get-CppBraceBlock -Text $leasedClassCode -StartPattern 'bool\s+boundToLease\s*\('
    if ($null -eq $boundToLeaseBody -or $boundToLeaseBody.Length -eq 0) {
        Add-Failure -RuleId '1.1.6' -Message 'B-3 LeasedPublishWorld::boundToLease not found' -Line 'src/audioengine/AudioEngine.h::LeasedPublishWorld'
    }
    else {
        if (($boundToLeaseBody -notmatch 'world_\s*!=\s*nullptr') -or
            ($boundToLeaseBody -notmatch 'leaseState_\s*!=\s*nullptr') -or
            ($boundToLeaseBody -notmatch 'lease\.state_\s*==\s*leaseState_') -or
            ($boundToLeaseBody -notmatch 'lease\.isActiveFor\s*\(\s*engine\s*\)')) {
            Add-Failure -RuleId '1.1.6' -Message 'B-3 LeasedPublishWorld::boundToLease must verify World ownership and matching active Lease state' -Line 'src/audioengine/AudioEngine.h::LeasedPublishWorld'
        }
    }
}

# B-3: Enqueue path must consume LeasedPublishWorld with the matching active Lease.
$enqueueBody = Get-CppBraceBlock -Text $audioEngineHeaderText -StartPattern 'enqueueRuntimePublicationFireAndForget\s*\('
if ($null -eq $enqueueBody -or $enqueueBody.Length -eq 0) {
    Add-Failure -RuleId '1.1.6' -Message 'B-3 enqueueRuntimePublicationFireAndForget body not found' -Line 'src/audioengine/AudioEngine.h::enqueueRuntimePublicationFireAndForget'
}
else {
    $enqueueCode = Remove-CppComments -Text $enqueueBody
    if (($enqueueCode -notmatch 'lease\.isActiveFor\s*\(\s*\*this\s*\)') -or
        ($enqueueCode -notmatch 'leasedWorld\.boundToLease\s*\(\s*lease\s*,\s*\*this\s*\)')) {
        Add-Failure -RuleId '1.1.6' -Message 'B-3 Enqueue must validate active Lease and LeasedPublishWorld binding before consuming' -Line 'src/audioengine/AudioEngine.h::enqueueRuntimePublicationFireAndForget'
    }
}
if ($audioEngineHeaderText -notmatch '(?s)enqueueRuntimePublicationFireAndForget\s*\(\s*PublishProducerLease\s*&&\s*lease\s*,\s*LeasedPublishWorld\s*&&\s*leasedWorld\s*,') {
    Add-Failure -RuleId '1.1.6' -Message 'B-3 enqueueRuntimePublicationFireAndForget must consume PublishProducerLease&& and LeasedPublishWorld&&' -Line 'src/audioengine/AudioEngine.h::enqueueRuntimePublicationFireAndForget'
}

if (-not [string]::IsNullOrEmpty($runtimeBuilderHeaderText) -and $runtimeBuilderHeaderText -match 'aligned_unique_ptr\s*<\s*(const\s+)?RuntimePublishWorld\s*>') {
    Add-Failure -RuleId '1.1.6' -Message 'B-3 RuntimeBuilder.h must not expose raw RuntimePublishWorld ownership return' -Line 'src/audioengine/RuntimeBuilder.h'
}

# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------
Write-Host "list.md compliance summary"
Write-Host "  Failures: $($violations.Count)"
Write-Host "  Warnings: $($warnings.Count)"

if ($warnings.Count -gt 0) {
    Write-Host ""
    Write-Host "Warnings (manual review):"
    foreach ($w in $warnings) {
        Write-Host "  [$($w.Rule)] $($w.Message) :: $($w.Line)"
    }
}

if ($violations.Count -gt 0) {
    Write-Host ""
    Write-Host "Failures:"
    foreach ($v in $violations) {
        Write-Host "  [$($v.Rule)] $($v.Message) :: $($v.Line)"
    }
    exit 1
}

Write-Host "list.md compliance checks passed (with possible warnings)."
exit 0
