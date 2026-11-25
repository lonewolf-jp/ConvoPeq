$ErrorActionPreference = 'Stop'

# shutdown_trace は 2 つの schema が正規である。
#   v1: exporter の placeholder と seed / 合成経路（ISREvidenceExporter.cpp, isr-seed-evidence.ps1）
#   v4: 実測 emitter（ISRShutdown.cpp）。v1 に無い transitionViolations を持つ。
# v4 の verified は (transitionViolations == 0 && sh1..sh6 == 0) として書かれるため、
# 成功判定は v1 / v4 で同じ式を使い、v4 だけ transitionViolations を明示的に検査する。
$data = . "$PSScriptRoot\isr-verify-common.ps1" -ArtifactName "shutdown_trace.json" -Schema @("shutdown_trace_v1", "shutdown_trace_v4") -RequiredKeys @("phase", "verified", "sh1_callbackCount", "sh2_activeCrossfade", "sh3_pendingRetire", "sh4_observerCount", "sh5_lateCallbackCount", "sh6_postStopEnqueueCount")

Assert-NonNegativeInteger -Value $data.phase -FieldName "phase"
Assert-NonNegativeInteger -Value $data.sh1_callbackCount -FieldName "sh1_callbackCount"
Assert-NonNegativeInteger -Value $data.sh2_activeCrossfade -FieldName "sh2_activeCrossfade"
Assert-NonNegativeInteger -Value $data.sh3_pendingRetire -FieldName "sh3_pendingRetire"
Assert-NonNegativeInteger -Value $data.sh4_observerCount -FieldName "sh4_observerCount"
Assert-NonNegativeInteger -Value $data.sh5_lateCallbackCount -FieldName "sh5_lateCallbackCount"
Assert-NonNegativeInteger -Value $data.sh6_postStopEnqueueCount -FieldName "sh6_postStopEnqueueCount"

if ([long]$data.sh5_lateCallbackCount -gt 0) {
	throw "Late callbacks detected after audio stop. count=$($data.sh5_lateCallbackCount)"
}

if ([long]$data.sh6_postStopEnqueueCount -gt 0) {
	throw "Post-stop retire enqueue detected. count=$($data.sh6_postStopEnqueueCount)"
}

if ($data.verified -isnot [bool]) {
	throw "Field 'verified' must be boolean"
}

if (-not $data.verified) {
	throw "Shutdown FSM verification failed"
}

# v4 のみ: 遷移違反を schema で必須にする（プロパティの有無で分岐しない）。
# v4 からキーが落ちた場合は「検査しない」ではなく「必須フィールド欠落」で落とす。
# healthState は verified の代替にしない（別の観測情報であり、片方が他方を含意しない）。
if ([string]$data.schema -eq 'shutdown_trace_v4') {
	Assert-HasProperty -Object $data -Name "transitionViolations"
	Assert-NonNegativeInteger -Value $data.transitionViolations -FieldName "transitionViolations"

	if ([long]$data.transitionViolations -gt 0) {
		throw "Shutdown transition violations detected. count=$($data.transitionViolations)"
	}
}
