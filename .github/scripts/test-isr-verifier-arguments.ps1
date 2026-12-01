# test-isr-verifier-arguments.ps1
#
# isr-verification.yml の引数渡しの回帰テスト。
#
# 目的は 2 つ:
#   1) 分割規則（'script|a b c' -> 配列）を固定する。
#   2) 「1 個の引数として渡してしまう」という元の欠陥を検出できることを示す。
#      T3 は実際に python に配列を渡し、argparse で受けるところまで確認する。

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
. (Join-Path $here 'isr-verifier-arguments.ps1')

$script:failures = 0
$script:cases    = 0

function Check {
    param([string]$Name, [bool]$Condition, [string]$Detail = '')
    $script:cases++
    if ($Condition) {
        Write-Host "  [PASS] $Name"
    }
    else {
        $script:failures++
        $suffix = if ($Detail) { " ($Detail)" } else { '' }
        Write-Host "  [FAIL] $Name$suffix"
    }
}

function Join-Args {
    param([string[]]$Items)
    return ($Items -join '\u{1F}')
}

Write-Host '[T1] script のみ（引数なし）'
$t1 = Split-IsrVerifierSpec -Spec 'tools\coverage_verifier.py'
Check 'T1 script name'           ($t1.Script -eq 'tools\coverage_verifier.py') $t1.Script
Check 'T1 zero arguments'        ($t1.Arguments.Count -eq 0) "count=$($t1.Arguments.Count)"

Write-Host '[T2] 複数引数が個別に分割される'
$t2 = Split-IsrVerifierSpec -Spec 'tools\generate_publication_manifest.py|--verify --repo-root .'
Check 'T2 script name'           ($t2.Script -eq 'tools\generate_publication_manifest.py') $t2.Script
Check 'T2 three arguments'       ($t2.Arguments.Count -eq 3) "count=$($t2.Arguments.Count)"
Check 'T2 arg[0]'               ($t2.Arguments[0] -eq '--verify') $t2.Arguments[0]
Check 'T2 arg[1]'               ($t2.Arguments[1] -eq '--repo-root') $t2.Arguments[1]
Check 'T2 arg[2]'               ($t2.Arguments[2] -eq '.') $t2.Arguments[2]

Write-Host '[T3] 1 個の引数として渡す旧形式は argparse で失敗する（欠陥の検出）'
$probe = Join-Path ([System.IO.Path]::GetTempPath()) ('isr-argv-probe-' + [guid]::NewGuid().ToString('N') + '.py')
Set-Content -LiteralPath $probe -Encoding UTF8 -Value @'
import argparse, sys
p = argparse.ArgumentParser()
p.add_argument("--verify", action="store_true")
p.add_argument("--repo-root", default=".")
p.parse_args(sys.argv[1:])
'@
try {
    # 旧形式: 引数文字列をそのまま 1 個渡す
    & python $probe '--verify --repo-root .' 2>$null
    $legacyRc = $LASTEXITCODE
    Check 'T3 legacy single-string form fails'  ($legacyRc -ne 0) "exit=$legacyRc"

    # 新形式: 配列を splat で渡す
    $spec = Split-IsrVerifierSpec -Spec "x|--verify --repo-root ."
    $argv = $spec.Arguments
    & python $probe @argv 2>$null
    $newRc = $LASTEXITCODE
    Check 'T3 split array form succeeds'        ($newRc -eq 0) "exit=$newRc"
}
finally {
    Remove-Item -LiteralPath $probe -ErrorAction SilentlyContinue
}

Write-Host '[T4] 空の引数指定は 0 引数'
$t4 = Split-IsrVerifierSpec -Spec 'tools\diagnostic_field_verifier.py|'
Check 'T4 trailing pipe gives zero arguments' ($t4.Arguments.Count -eq 0) "count=$($t4.Arguments.Count)"
$t4b = Split-IsrVerifierSpec -Spec 'tools\a.py|   '
Check 'T4 whitespace-only gives zero arguments' ($t4b.Arguments.Count -eq 0) "count=$($t4b.Arguments.Count)"

Write-Host '[T5] 引用符の中の空白では分割しない'
$t5 = Split-IsrVerifierSpec -Spec 'tools\a.py|--label "hello world"'
Check 'T5 two arguments'        ($t5.Arguments.Count -eq 2) "count=$($t5.Arguments.Count)"
Check 'T5 quoted value kept'    ($t5.Arguments[1] -eq 'hello world') $t5.Arguments[1]

Write-Host '[T6] 単一引用符も同様'
$t6 = Split-IsrVerifierSpec -Spec "tools/a.py|--label 'x y'"
Check 'T6 two arguments'        ($t6.Arguments.Count -eq 2) "count=$($t6.Arguments.Count)"
Check 'T6 quoted value kept'    ($t6.Arguments[1] -eq 'x y') $t6.Arguments[1]

Write-Host '[T7] 閉じない引用符は例外'
$threw = $false
try { (Split-IsrVerifierSpec -Spec 'tools/a.py|--label "unterminated') | Out-Null }
catch { $threw = $true }
Check 'T7 unterminated quote throws' $threw

Write-Host '[T8] workflow が実際に配列形式を使っている（静的検査）'
$workflow = Join-Path $here '..\workflows\isr-verification.yml'
$yaml = Get-Content -LiteralPath $workflow -Raw -Encoding UTF8
Check 'T8 workflow uses Split-IsrVerifierSpec' ($yaml -match 'Split-IsrVerifierSpec') 'not found'
# コメント（旧コードの説明）は対象外にする。実行行だけを見る。
$execLines = ($yaml -split "`r?`n") | Where-Object { $_ -match '^\s*python\s' }
$legacyLines = @($execLines | Where-Object { $_ -match '\$argsStr' })
Check 'T8 workflow no longer passes $argsStr' ($legacyLines.Count -eq 0) ("legacy lines: " + ($legacyLines -join ' / '))

Write-Host ''
if ($script:failures -gt 0) {
    Write-Host "FAILED: $($script:failures) of $($script:cases) checks failed"
    exit 1
}
Write-Host "ALL CASES PASSED ($($script:cases) checks)"
exit 0
