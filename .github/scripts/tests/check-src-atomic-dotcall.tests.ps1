# Regression tests for check-src-atomic-dotcall.ps1 (PR #310 P2).
#
# Reproduces the three reported weaknesses:
#   A1  checkout path containing "tests" used to exclude every file (0 scanned -> PASS)
#   A3  a "/*" inside a string literal used to hide every later line
#   A2  NOLINT(<rule>) used to be an unconditional exemption
# and the new fail-closed / allowlist / literal behaviour.
#
# Run: powershell -NoProfile -ExecutionPolicy Bypass -File .github/scripts/tests/check-src-atomic-dotcall.tests.ps1

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scanner = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\check-src-atomic-dotcall.ps1"))
$failures = 0
$checks = 0

function Check-True {
    param([bool]$Condition, [string]$What)
    $script:checks++
    if ($Condition) {
        Write-Host ("  [PASS] {0}" -f $What)
        return
    }
    Write-Host ("  [FAIL] {0}" -f $What)
    $script:failures++
}

function New-FixtureRoot {
    # The path deliberately contains a "\tests\" segment to reproduce A1.
    $root = Join-Path ([System.IO.Path]::GetTempPath()) ("tests\atomic-dotcall-fixture-{0}" -f ([guid]::NewGuid().ToString("N")))
    New-Item -ItemType Directory -Path (Join-Path $root "src") -Force | Out-Null
    return $root
}

function Invoke-Scanner {
    param([string]$Root, [string]$Allowlist = "")

    $scanArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $scanner,
                  "-RepoRoot", $Root, "-TargetDir", (Join-Path $Root "src"))
    if (-not [string]::IsNullOrWhiteSpace($Allowlist)) {
        $scanArgs += @("-AllowlistPath", $Allowlist)
    }
    $output = & powershell @scanArgs 2>&1 | Out-String
    return [PSCustomObject]@{ ExitCode = $LASTEXITCODE; Output = $output }
}

function Write-Allowlist {
    param([string]$Path, [string]$File, [string]$Rule, [int]$Count, [string]$Expires)

    $json = @{
        schema = 1
        entries = @(@{
            file = $File
            rule = $Rule
            count = $Count
            reason = "regression fixture"
            expires = $Expires
        })
    } | ConvertTo-Json -Depth 5
    Set-Content -Path $Path -Value $json -Encoding UTF8
}

#──────────────────────────────────────────────────────────────────────────────
Write-Host "1. a violation is detected even when the checkout path contains 'tests'"
$root = New-FixtureRoot
Set-Content -Path (Join-Path $root "src\bad.cpp") -Encoding UTF8 -Value @(
    "void f() {",
    "    std::atomic<int> a{0};",
    "    (void) a.load();",
    "}"
)
$result = Invoke-Scanner -Root $root
Check-True ($result.ExitCode -eq 1) "the scan fails (exit 1) instead of passing with 0 files"
Check-True ($result.Output -match "src/bad.cpp") "the violating file is named"
Check-True ($result.Output -match "atomic-dot-call") "the rule is named"
Remove-Item -Recurse -Force $root

#──────────────────────────────────────────────────────────────────────────────
Write-Host "2. a '/*' inside a string literal does not hide later lines"
$root = New-FixtureRoot
Set-Content -Path (Join-Path $root "src\literal.cpp") -Encoding UTF8 -Value @(
    "const char* s = ""/*"";",
    "void f() {",
    "    std::atomic<int> a{0};",
    "    (void) a.fetch_add(1);",
    "}"
)
$result = Invoke-Scanner -Root $root
Check-True ($result.ExitCode -eq 1) "the scan fails"
Check-True ($result.Output -match "src/literal.cpp") "the line after the literal is scanned"
Remove-Item -Recurse -Force $root

#──────────────────────────────────────────────────────────────────────────────
Write-Host "3. a raw string literal containing '/*' does not hide later lines"
$root = New-FixtureRoot
Set-Content -Path (Join-Path $root "src\raw.cpp") -Encoding UTF8 -Value @(
    "const char* s = R""(/*)"";",
    "void f() {",
    "    std::atomic<int> a{0};",
    "    (void) a.store(1);",
    "}"
)
$result = Invoke-Scanner -Root $root
Check-True ($result.ExitCode -eq 1) "the scan fails"
Check-True ($result.Output -match "src/raw.cpp") "the line after the raw string is scanned"
Remove-Item -Recurse -Force $root

#──────────────────────────────────────────────────────────────────────────────
Write-Host "4. NOLINT without an allowlist entry is a violation"
$root = New-FixtureRoot
Set-Content -Path (Join-Path $root "src\nolint.cpp") -Encoding UTF8 -Value @(
    "void f() {",
    "    std::atomic<int> a{0};",
    "    (void) a.load(); // NOLINT(atomic-dot-call)",
    "}"
)
$result = Invoke-Scanner -Root $root
Check-True ($result.ExitCode -eq 1) "an unlisted NOLINT fails the scan"
Check-True ($result.Output -match "unreviewed-nolint") "the unreviewed-nolint rule is named"
Remove-Item -Recurse -Force $root

#──────────────────────────────────────────────────────────────────────────────
Write-Host "5. a listed NOLINT with a future expiry is accepted"
$root = New-FixtureRoot
$allow = Join-Path $root "allowlist.json"
Write-Allowlist -Path $allow -File "src/nolint.cpp" -Rule "atomic-dot-call" `
                -Count 1 -Expires "2099-12-31"
Set-Content -Path (Join-Path $root "src\nolint.cpp") -Encoding UTF8 -Value @(
    "void f() {",
    "    std::atomic<int> a{0};",
    "    (void) a.load(); // NOLINT(atomic-dot-call)",
    "}"
)
$result = Invoke-Scanner -Root $root -Allowlist $allow
Check-True ($result.ExitCode -eq 0) "a listed NOLINT passes"
Remove-Item -Recurse -Force $root

#──────────────────────────────────────────────────────────────────────────────
Write-Host "6. an expired allowlist entry fails the scan"
$root = New-FixtureRoot
$allow = Join-Path $root "allowlist.json"
Write-Allowlist -Path $allow -File "src/nolint.cpp" -Rule "atomic-dot-call" `
                -Count 1 -Expires "2000-01-01"
Set-Content -Path (Join-Path $root "src\nolint.cpp") -Encoding UTF8 -Value @(
    "void f() {",
    "    std::atomic<int> a{0};",
    "    (void) a.load(); // NOLINT(atomic-dot-call)",
    "}"
)
$result = Invoke-Scanner -Root $root -Allowlist $allow
Check-True ($result.ExitCode -eq 1) "an expired entry fails the scan"
Check-True ($result.Output -match "unreviewed-nolint") "the expired entry is reported"
Remove-Item -Recurse -Force $root

#──────────────────────────────────────────────────────────────────────────────
Write-Host "7. a second NOLINT beyond the allowlisted count fails the scan"
$root = New-FixtureRoot
$allow = Join-Path $root "allowlist.json"
Write-Allowlist -Path $allow -File "src/two.cpp" -Rule "atomic-dot-call" `
                -Count 1 -Expires "2099-12-31"
Set-Content -Path (Join-Path $root "src\two.cpp") -Encoding UTF8 -Value @(
    "void f() {",
    "    std::atomic<int> a{0};",
    "    (void) a.load(); // NOLINT(atomic-dot-call)",
    "    (void) a.store(1); // NOLINT(atomic-dot-call)",
    "}"
)
$result = Invoke-Scanner -Root $root -Allowlist $allow
Check-True ($result.ExitCode -eq 1) "a NOLINT beyond the count fails the scan"
Remove-Item -Recurse -Force $root

#──────────────────────────────────────────────────────────────────────────────
Write-Host "8. an empty target fails closed"
$root = New-FixtureRoot
$result = Invoke-Scanner -Root $root
Check-True ($result.ExitCode -eq 2) "zero scanned files exits 2, not 0"
Remove-Item -Recurse -Force $root

#──────────────────────────────────────────────────────────────────────────────
Write-Host "9. the character literal '/' does not start a comment"
$root = New-FixtureRoot
Set-Content -Path (Join-Path $root "src\char.cpp") -Encoding UTF8 -Value @(
    "const char c = '/';",
    "void f() {",
    "    std::atomic<int> a{0};",
    "    (void) a.load();",
    "}"
)
$result = Invoke-Scanner -Root $root
Check-True ($result.ExitCode -eq 1) "the scan fails"
Check-True ($result.Output -match "src/char.cpp") "the line after the char literal is scanned"
Remove-Item -Recurse -Force $root

#──────────────────────────────────────────────────────────────────────────────
Write-Host ""
if ($failures -ne 0) {
    Write-Host ("check-src-atomic-dotcall tests: {0}/{1} failure(s)" -f $failures, $checks)
    exit 1
}
Write-Host ("check-src-atomic-dotcall tests: PASS ({0} checks)" -f $checks)
exit 0
