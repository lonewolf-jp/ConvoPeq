Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$targetDir = Join-Path $repoRoot "src"

# ★ 2026-09-08 (Practical Stable ISR): production code is the strict target.
#   src/tests/** exercises test-provider bookkeeping atomics (load/store/exchange on
#   MockSink/Provider members) that are intentionally direct std::atomic — they are
#   test scaffolding, not RT-path production code. Scanning tests would fail this
#   gate on every run with zero production value. Production files keep the strict
#   policy (convo::consumeAtomic/publishAtomic/exchangeAtomic/compareExchangeAtomic helpers).
#   The current implementation excludes src/tests/** from every rule in this script
#   (atomic-dot-call, forbidden-symbol, forbidden-seq-cst). Do not widen that scope
#   without an explicit policy decision and a separate regression run.
$strictTargets = Get-ChildItem -Path $targetDir -Recurse -File |
    Where-Object { $_.FullName -notmatch '\\tests\\' }

if (-not (Test-Path $targetDir)) {
    Write-Error "Target directory not found: $targetDir"
    exit 2
}

$pattern = "\.(load|store|exchange|compare_exchange(_weak|_strong)?|fetch_(add|sub|or|and)|test_and_set)\s*\("
$forbiddenPatterns = @(
    "\bglobalEpochDomain\s*\(",
    "\bstd::atomic_flag\b",
    "\batomic_flag\b",
    "\bstd::thread\b.*\bObservedSnapshot\b",
    "\bObservedSnapshot\b.*\bstd::thread\b",
    "\bstd::async\b.*\bObservedSnapshot\b",
    "\bObservedSnapshot\b.*\bstd::async\b"
)
$extensions = @("*.h", "*.hpp", "*.hh", "*.cpp", "*.cxx", "*.cc")

function Remove-CommentsFromLine {
    param(
        [AllowEmptyString()][string]$Line,
        [Parameter(Mandatory = $true)][ref]$InBlockComment
    )

    $result = ""
    $i = 0
    while ($i -lt $Line.Length) {
        if ($InBlockComment.Value) {
            $end = $Line.IndexOf("*/", $i)
            if ($end -lt 0) {
                return $result
            }
            $InBlockComment.Value = $false
            $i = $end + 2
            continue
        }

        if ($i + 1 -lt $Line.Length) {
            $pair = $Line.Substring($i, 2)
            if ($pair -eq "//") {
                return $result
            }
            if ($pair -eq "/*") {
                $InBlockComment.Value = $true
                $i += 2
                continue
            }
        }

        $result += $Line[$i]
        $i++
    }

    return $result
}

function Test-Nolint {
    param(
        [AllowEmptyString()][string]$CodeOnly,
        [AllowEmptyString()][string]$RawLine,
        [Parameter(Mandatory = $true)][string]$Rule
    )

    $token = "NOLINT($Rule)"
    return $CodeOnly.Contains($token) -or $RawLine.Contains($token)
}

function Add-Violation {
    param(
        [Parameter(Mandatory = $true)][string]$File,
        [Parameter(Mandatory = $true)][int]$Line,
        [Parameter(Mandatory = $true)][string]$Snippet,
        [Parameter(Mandatory = $true)][string]$Rule
    )

    $key = "$File|$Line|$Rule"
    if ($seenViolations.Add($key)) {
        $script:violations += [PSCustomObject]@{
            File    = $File
            Line    = $Line
            Snippet = $Snippet
            Rule    = $Rule
        }
    }
}

$sourceFiles = @($strictTargets | Where-Object { $_.Extension -in @('.h', '.hpp', '.hh', '.cpp', '.cxx', '.cc') })

$violations = @()
$seenViolations = [System.Collections.Generic.HashSet[string]]::new()

foreach ($file in $sourceFiles) {
    $fullPath = [System.IO.Path]::GetFullPath($file.FullName)
    $repoPath = [System.IO.Path]::GetFullPath($repoRoot)
    if ($fullPath.StartsWith($repoPath, [System.StringComparison]::OrdinalIgnoreCase)) {
        $relativePath = $fullPath.Substring($repoPath.Length).TrimStart([char[]]@('\', '/'))
    }
    else {
        $relativePath = $fullPath
    }
    $relativePath = $relativePath.Replace('\\', '/')
    $lines = Get-Content -Path $file.FullName -Encoding UTF8
    $inBlockComment = $false

    for ($index = 0; $index -lt $lines.Length; $index++) {
        $lineNumber = $index + 1
        $line = $lines[$index]
        $codeOnly = Remove-CommentsFromLine -Line $line -InBlockComment ([ref]$inBlockComment)

        if ([string]::IsNullOrWhiteSpace($codeOnly)) {
            continue
        }

        # Rule-specific NOLINT: one rule's exception must not suppress another rule.
        $dotCallAllowed = -not (Test-Nolint -CodeOnly $codeOnly -RawLine $line -Rule 'atomic-dot-call')
        if ($dotCallAllowed -and [System.Text.RegularExpressions.Regex]::IsMatch($codeOnly, $pattern)) {
            # ISR design: relaxed memory ordering is intentionally used for
            # counters, timestamps, and diagnostic fields where ordering
            # guarantees are not required. Skip relaxed calls.
            $skipDotCall = $false
            if ($codeOnly -match "memory_order_relaxed") {
                $skipDotCall = $true
            }
            elseif ($codeOnly -match "\brtLocalState_\.") {
                $skipDotCall = $true
            }
            elseif ($codeOnly -match "\brtAuxMutable_\.") {
                $skipDotCall = $true
            }
            elseif ($codeOnly -match "\b(entry|e)\.(sequence|seq)\.") {
                $skipDotCall = $true
            }

            if (-not $skipDotCall) {
                Add-Violation -File $relativePath -Line $lineNumber -Snippet $line.Trim() -Rule 'atomic-dot-call'
            }
        }

        $forbiddenAllowed = -not (Test-Nolint -CodeOnly $codeOnly -RawLine $line -Rule 'forbidden-symbol')
        if ($forbiddenAllowed) {
            $forbiddenHit = $false
            foreach ($forbiddenPattern in $forbiddenPatterns) {
                if ([System.Text.RegularExpressions.Regex]::IsMatch($codeOnly, $forbiddenPattern)) {
                    $forbiddenHit = $true
                    break
                }
            }
            if ($forbiddenHit) {
                Add-Violation -File $relativePath -Line $lineNumber -Snippet $line.Trim() -Rule 'forbidden-symbol'
            }
        }

        $seqCstAllowed = -not (Test-Nolint -CodeOnly $codeOnly -RawLine $line -Rule 'forbidden-seq-cst')
        if ($seqCstAllowed -and [System.Text.RegularExpressions.Regex]::IsMatch($codeOnly, "\bmemory_order_seq_cst\b")) {
            Add-Violation -File $relativePath -Line $lineNumber -Snippet $line.Trim() -Rule 'forbidden-seq-cst'
        }
    }
}

if ($violations.Count -gt 0) {
    Write-Host "Strict atomic dot-call violations detected: $($violations.Count)"
    Write-Host "file|line|rule|snippet"

    foreach ($item in ($violations | Sort-Object File, Line, Rule)) {
        Write-Host "$($item.File)|$($item.Line)|$($item.Rule)|$($item.Snippet)"
    }

    Write-Host "Policy: use convo::consumeAtomic / publishAtomic / exchangeAtomic / compareExchangeAtomic helpers instead of direct atomic dot-calls, do not reintroduce globalEpochDomain(), do not use atomic_flag without a documented exception, and do not hand off ObservedSnapshot across thread boundaries."
    exit 1
}

Write-Host "Strict atomic dot-call scan passed (src/**/*.h,*.hpp,*.cpp,*.cxx,*.cc)."
exit 0
