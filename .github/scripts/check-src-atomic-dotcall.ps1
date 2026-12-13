# Strict scan: direct std::atomic dot-calls and forbidden symbols in production code.
#
# PR #310 P2 (2026-12-11) — scanner hardening:
#   1. Scope is decided by the path RELATIVE to the repository, so a checkout whose
#      absolute path contains a "tests" segment no longer excludes every file.
#      A run that scans zero files fails closed (exit 2) instead of printing PASS.
#   2. String literals, character literals, raw string literals and comments are
#      parsed separately. A "/*" inside a literal no longer hides later lines.
#   3. NOLINT(<rule>) is not an unconditional exemption. Each exemption must be
#      listed in atomic-dotcall-allowlist.json with a reason and an expiry date;
#      an unlisted or expired NOLINT is a violation (rule "unreviewed-nolint").
#
# Usage:
#   powershell -File check-src-atomic-dotcall.ps1
#   powershell -File check-src-atomic-dotcall.ps1 -RepoRoot <path> -TargetDir <path> `
#              -AllowlistPath <path>
#
# Exit codes: 0 = pass, 1 = violations, 2 = usage / scan error.

param(
    [string]$RepoRoot = "",
    [string]$TargetDir = "",
    [string]$AllowlistPath = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
} else {
    $RepoRoot = [System.IO.Path]::GetFullPath($RepoRoot)
}

if ([string]::IsNullOrWhiteSpace($TargetDir)) {
    $TargetDir = Join-Path $RepoRoot "src"
} else {
    $TargetDir = [System.IO.Path]::GetFullPath($TargetDir)
}

if ([string]::IsNullOrWhiteSpace($AllowlistPath)) {
    $AllowlistPath = Join-Path $PSScriptRoot "atomic-dotcall-allowlist.json"
}

if (-not (Test-Path $TargetDir)) {
    Write-Host "Target directory not found: $TargetDir"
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

function Get-RelativePath {
    param(
        [Parameter(Mandatory = $true)][string]$FullPath,
        [Parameter(Mandatory = $true)][string]$Root
    )

    $rootFull = [System.IO.Path]::GetFullPath($Root)
    if (-not $rootFull.EndsWith([string][System.IO.Path]::DirectorySeparatorChar)) {
        $rootFull += [System.IO.Path]::DirectorySeparatorChar
    }
    $full = [System.IO.Path]::GetFullPath($FullPath)
    if ($full.StartsWith($rootFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        return $full.Substring($rootFull.Length).Replace('\', '/')
    }
    return $full.Replace('\', '/')
}

# Parses one line and returns the code with comments and literal contents removed,
# plus the comment text (for NOLINT detection). State carries block comments and
# raw strings across lines.
function Get-CodeAndComments {
    param(
        [AllowEmptyString()][string]$Line,
        [Parameter(Mandatory = $true)][hashtable]$State
    )

    $code = [System.Text.StringBuilder]::new()
    $comments = [System.Text.StringBuilder]::new()
    $i = 0

    while ($i -lt $Line.Length) {
        if ($State.BlockComment) {
            $end = $Line.IndexOf("*/", $i, [System.StringComparison]::Ordinal)
            if ($end -lt 0) {
                [void]$comments.Append($Line.Substring($i))
                return [PSCustomObject]@{ Code = $code.ToString(); Comments = $comments.ToString() }
            }
            [void]$comments.Append($Line.Substring($i, $end - $i))
            $State.BlockComment = $false
            $i = $end + 2
            continue
        }

        if ($null -ne $State.RawEnd) {
            $end = $Line.IndexOf($State.RawEnd, $i, [System.StringComparison]::Ordinal)
            if ($end -lt 0) {
                return [PSCustomObject]@{ Code = $code.ToString(); Comments = $comments.ToString() }
            }
            $i = $end + $State.RawEnd.Length
            $State.RawEnd = $null
            continue
        }

        $c = $Line[$i]

        # Raw string literal: R"delim( ... )delim"
        if ($c -eq [char]'R' -and ($i + 1) -lt $Line.Length -and $Line[$i + 1] -eq [char]'"') {
            $open = $Line.IndexOf([char]'(', $i + 2)
            if ($open -gt 0 -and ($open - ($i + 2)) -le 16) {
                $delim = $Line.Substring($i + 2, $open - ($i + 2))
                $State.RawEnd = ")" + $delim + '"'
                $i = $open + 1
                continue
            }
        }

        # Normal string / character literal: skip the contents (and escapes).
        if ($c -eq [char]'"' -or $c -eq [char]39) {
            $quote = $c
            $i++
            while ($i -lt $Line.Length) {
                if ($Line[$i] -eq [char]92) {         # backslash
                    $i += 2
                    continue
                }
                if ($Line[$i] -eq $quote) { $i++; break }
                $i++
            }
            continue
        }

        if ($c -eq [char]'/' -and ($i + 1) -lt $Line.Length) {
            $pair = $Line.Substring($i, 2)
            if ($pair -eq '//') {
                [void]$comments.Append($Line.Substring($i + 2))
                break
            }
            if ($pair -eq '/*') {
                $State.BlockComment = $true
                $i += 2
                continue
            }
        }

        [void]$code.Append($c)
        $i++
    }

    return [PSCustomObject]@{ Code = $code.ToString(); Comments = $comments.ToString() }
}

function Get-Allowlist {
    param([string]$Path)

    $table = @{}
    if (-not (Test-Path $Path)) { return $table }

    $json = Get-Content -Raw -Path $Path -Encoding UTF8 | ConvertFrom-Json
    if ($null -eq $json.entries) { return $table }

    foreach ($entry in $json.entries) {
        $key = "$($entry.file)|$($entry.rule)"
        $table[$key] = $entry
    }
    return $table
}

function Test-NolintListed {
    param(
        [Parameter(Mandatory = $true)][hashtable]$Allowlist,
        [Parameter(Mandatory = $true)][string]$RelativePath,
        [Parameter(Mandatory = $true)][string]$Rule,
        [AllowEmptyString()][Parameter(Mandatory = $true)][string]$Comments,
        [Parameter(Mandatory = $true)][hashtable]$Occurrences
    )

    $token = "NOLINT($Rule)"
    if (-not $Comments.Contains($token)) {
        return @{ HasToken = $false; Allowed = $false; Reason = "" }
    }

    # The N-th NOLINT of this file/rule may only use the allowance when the
    # allowlist entry counts at least N occurrences (scope = file + rule + count).
    $key = "$RelativePath|$Rule"
    if (-not $Occurrences.ContainsKey($key)) { $Occurrences[$key] = 0 }
    $Occurrences[$key] = $Occurrences[$key] + 1
    $occurrence = $Occurrences[$key]

    if (-not $Allowlist.ContainsKey($key)) {
        return @{ HasToken = $true; Allowed = $false; Reason = "no allowlist entry" }
    }

    $entry = $Allowlist[$key]
    $expires = [string]$entry.expires
    $reason = [string]$entry.reason
    $today = (Get-Date).ToString("yyyy-MM-dd")
    if ([string]::IsNullOrWhiteSpace($reason)) {
        return @{ HasToken = $true; Allowed = $false; Reason = "allowlist entry has no reason" }
    }
    if ([string]::IsNullOrWhiteSpace($expires) -or $expires -lt $today) {
        return @{ HasToken = $true; Allowed = $false; Reason = "allowlist entry expired or has no expiry" }
    }
    $allowedCount = 0
    if ($null -ne $entry.count) { $allowedCount = [int]$entry.count }
    if ($occurrence -gt $allowedCount) {
        return @{ HasToken = $true; Allowed = $false; Reason = "occurrence beyond the allowlisted count" }
    }
    return @{ HasToken = $true; Allowed = $true; Reason = $reason }
}

$sourceFiles = @(Get-ChildItem -Path $TargetDir -Recurse -File |
    Where-Object { $_.Extension -in @('.h', '.hpp', '.hh', '.cpp', '.cxx', '.cc') } |
    Where-Object {
        $relative = Get-RelativePath -FullPath $_.FullName -Root $RepoRoot
        # Production scope only: the repository's own src/tests/ tree is excluded.
        # The match is on the path relative to the repository, never on the
        # absolute checkout path (a checkout under "...\tests\..." must still scan).
        -not ($relative -match '^src/tests/')
    })

if ($sourceFiles.Count -eq 0) {
    Write-Host "No source files were scanned under $TargetDir (fail closed)."
    exit 2
}

$allowlist = Get-Allowlist -Path $AllowlistPath
$violations = @()
$seenViolations = [System.Collections.Generic.HashSet[string]]::new()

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

foreach ($file in $sourceFiles) {
    $relativePath = Get-RelativePath -FullPath $file.FullName -Root $RepoRoot
    $lines = Get-Content -Path $file.FullName -Encoding UTF8
    $state = @{ BlockComment = $false; RawEnd = $null }
    $occurrences = @{}

    for ($index = 0; $index -lt $lines.Length; $index++) {
        $lineNumber = $index + 1
        $line = $lines[$index]
        $parsed = Get-CodeAndComments -Line $line -State $state
        $codeOnly = $parsed.Code
        $comments = $parsed.Comments

        if ([string]::IsNullOrWhiteSpace($codeOnly)) {
            # Still check for an unreviewed NOLINT in a pure comment line.
            foreach ($rule in @('atomic-dot-call', 'forbidden-symbol', 'forbidden-seq-cst')) {
                $nolint = Test-NolintListed -Allowlist $allowlist -RelativePath $relativePath `
                                            -Rule $rule -Comments $comments -Occurrences $occurrences
                if ($nolint.HasToken -and -not $nolint.Allowed) {
                    Add-Violation -File $relativePath -Line $lineNumber -Snippet $line.Trim() `
                                  -Rule 'unreviewed-nolint'
                }
            }
            continue
        }

        # Rule-specific NOLINT: an exemption is valid only when the allowlist lists it.
        $dotNolint = Test-NolintListed -Allowlist $allowlist -RelativePath $relativePath `
                                       -Rule 'atomic-dot-call' -Comments $comments -Occurrences $occurrences
        if ($dotNolint.HasToken -and -not $dotNolint.Allowed) {
            Add-Violation -File $relativePath -Line $lineNumber -Snippet $line.Trim() `
                          -Rule 'unreviewed-nolint'
            continue
        }

        if (-not $dotNolint.HasToken) {
            if ([System.Text.RegularExpressions.Regex]::IsMatch($codeOnly, $pattern)) {
                # ISR design: relaxed memory ordering is intentionally used for
                # counters, timestamps and diagnostic fields.
                $skipDotCall = $false
                if ($codeOnly -match "memory_order_relaxed") {
                    $skipDotCall = $true
                } elseif ($codeOnly -match "\brtLocalState_\.") {
                    $skipDotCall = $true
                } elseif ($codeOnly -match "\brtAuxMutable_\.") {
                    $skipDotCall = $true
                } elseif ($codeOnly -match "\b(entry|e)\.(sequence|seq)\.") {
                    $skipDotCall = $true
                }

                if (-not $skipDotCall) {
                    Add-Violation -File $relativePath -Line $lineNumber -Snippet $line.Trim() `
                                  -Rule 'atomic-dot-call'
                }
            }
        }

        $forbiddenNolint = Test-NolintListed -Allowlist $allowlist -RelativePath $relativePath `
                                             -Rule 'forbidden-symbol' -Comments $comments -Occurrences $occurrences
        if ($forbiddenNolint.HasToken -and -not $forbiddenNolint.Allowed) {
            Add-Violation -File $relativePath -Line $lineNumber -Snippet $line.Trim() `
                          -Rule 'unreviewed-nolint'
            continue
        }
        if (-not $forbiddenNolint.HasToken) {
            foreach ($forbiddenPattern in $forbiddenPatterns) {
                if ([System.Text.RegularExpressions.Regex]::IsMatch($codeOnly, $forbiddenPattern)) {
                    Add-Violation -File $relativePath -Line $lineNumber -Snippet $line.Trim() `
                                  -Rule 'forbidden-symbol'
                    break
                }
            }
        }

        $seqCstNolint = Test-NolintListed -Allowlist $allowlist -RelativePath $relativePath `
                                           -Rule 'forbidden-seq-cst' -Comments $comments -Occurrences $occurrences
        if ($seqCstNolint.HasToken -and -not $seqCstNolint.Allowed) {
            Add-Violation -File $relativePath -Line $lineNumber -Snippet $line.Trim() `
                          -Rule 'unreviewed-nolint'
            continue
        }
        if (-not $seqCstNolint.HasToken) {
            if ([System.Text.RegularExpressions.Regex]::IsMatch($codeOnly, "\bmemory_order_seq_cst\b")) {
                Add-Violation -File $relativePath -Line $lineNumber -Snippet $line.Trim() `
                              -Rule 'forbidden-seq-cst'
            }
        }
    }
}

if ($violations.Count -gt 0) {
    Write-Host "Strict atomic dot-call violations detected: $($violations.Count)"
    Write-Host "file|line|rule|snippet"

    foreach ($item in ($violations | Sort-Object File, Line, Rule)) {
        Write-Host "$($item.File)|$($item.Line)|$($item.Rule)|$($item.Snippet)"
    }

    Write-Host "Policy: use convo::consumeAtomic / publishAtomic / exchangeAtomic / compareExchangeAtomic helpers instead of direct atomic dot-calls, do not reintroduce forbidden symbols, and do not use NOLINT without a listed reason and expiry in atomic-dotcall-allowlist.json."
    exit 1
}

Write-Host ("Strict atomic dot-call scan passed ({0} files scanned)." -f $sourceFiles.Count)
exit 0
