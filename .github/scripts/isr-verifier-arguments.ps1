# isr-verifier-arguments.ps1
#
# 引数指定の解決（.github/workflows/isr-verification.yml から dot-source して使う）。
#
# 背景: workflow は各 verifier を 'script|arg1 arg2' の形で持っている。以前は
#   python $script $argsStr
# と書いていた。PowerShell は $argsStr を「1 個の引数」として渡すため、
# argparse には "--verify --repo-root ." という単一文字列が届き、
#   error: unrecognized arguments: --verify --repo-root .
# で exit 2 になっていた。workflow 側は失敗を warning にして exit 0 する設計
# （Practical Stable ISR）なので、この誤りは「失敗していない」ように見えていた。
#
# main e5d06dc9 での実測（旧形式）:
#   tools\generate_publication_manifest.py exit=2
#   tools\runtime_graph_authority_verifier.py exit=2
#   いずれも "error: unrecognized arguments: ..."
# 新しい形式では両方 rc=0 で本来の検証が走る。
#
# ここでは分割規則を 1 箇所に閉じ込め、テストから直接呼べるようにする。

Set-StrictMode -Version Latest

# 'script|arg1  --arg2=x "quoted value"' を @{ Script = ...; Arguments = @(...) } に分解する。
# Arguments は必ず文字列の配列で返す（呼出し側は @splat で渡す）。
function Split-IsrVerifierSpec {
    param(
        [Parameter(Mandatory = $true)][AllowEmptyString()][string]$Spec
    )

    $parts = $Spec -split '\|', 2
    $script = $parts[0].Trim()
    $raw = if ($parts.Length -gt 1) { $parts[1] } else { '' }

    return [pscustomobject]@{
        Script    = $script
        Arguments = @(ConvertTo-IsrArgumentArray -ArgumentsText $raw)
    }
}

# 引数文字列を配列へ分割する。引用符（"..." / '...'）の中の空白では分割しない。
# 空文字列は「引数なし」を意味する（PowerShell が空文字列を 1 個の引数として
# 渡してしまう事故を防ぐ）。
function ConvertTo-IsrArgumentArray {
    param(
        [Parameter(Mandatory = $true)][AllowEmptyString()][string]$ArgumentsText
    )

    $result = [System.Collections.Generic.List[string]]::new()
    if ([string]::IsNullOrWhiteSpace($ArgumentsText)) {
        return $result.ToArray()
    }

    $current = [System.Text.StringBuilder]::new()
    $quote = [char]0

    foreach ($ch in $ArgumentsText.ToCharArray()) {
        if ($quote -ne [char]0) {
            if ($ch -eq $quote) {
                $quote = [char]0
            }
            else {
                [void]$current.Append($ch)
            }
            continue
        }

        if ($ch -eq [char]34 -or $ch -eq [char]39) {
            $quote = $ch
            continue
        }

        if ([char]::IsWhiteSpace($ch)) {
            if ($current.Length -gt 0) {
                $result.Add($current.ToString())
                [void]$current.Clear()
            }
            continue
        }

        [void]$current.Append($ch)
    }

    if ($quote -ne [char]0) {
        throw "Unterminated quote in verifier arguments: $ArgumentsText"
    }

    if ($current.Length -gt 0) {
        $result.Add($current.ToString())
    }

    return $result.ToArray()
}
