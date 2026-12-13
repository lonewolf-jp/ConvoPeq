#pragma once

#include "ISRRuntimeWorldAuthority.h"   // ★ A3 Step 5-2: RuntimeWorldAuthority + PublishAuthority + commit() + registry()
#include "ISRIntentDispatcher.h"        // IntentHandlerContext
#include "DSPTransition.h"              // ctx.transition (publish-completion facade, ADR-D2)
#include "DSPLifetimeManager.h"         // ISR lifetime mgr
#include "ISRDSPHandle.h"               // DSPHandleRuntime::resolve -> ResolvedDSP (.instance / .valid)
#include "CrossfadeAuthority.h"         // reconstruct typed Decision from PublishDecisionSnapshot
#include "AudioEngine.h"                // AudioEngine::DSPCore*, dspHandleRuntime(), advanceRetireEpoch(), runtimeOrchestrator_
#include "RuntimePublicationOrchestrator.h"  // onPublishCommitted (Completion layer, Step 5-3)

namespace convo::isr {

// ★ A3 Step 5-3: sole Execution gateway to RuntimeWorldAuthority::commit() on the Publish path.
//   HANDLER-1 boundary: PublishIntentHandler calls this — never the Coordinator directly.
//   Reads ONLY the publish payload fixed at enqueue (Decision Snapshot + handles); never re-decides.
//   Execution tail (commit → unregister → onPublishCompleted → advanceRetireEpoch →
//   completion-notify) now lives here (ISR), moved off the audio-thread trySubmit.
struct PublishExecutor {
    void executePublish(RuntimeWorldAuthority& authority,
                        const Intent& intent,
                        IntentHandlerContext& ctx) const noexcept
    {
        const auto& p = intent.payload.publish;


        // ★ B3/A1: acquire SOLE ownership from OwnerChannel. The Non-RT producer already
        //   transferred the immutable world into ownerChannel_ keyed by {seq, epoch, mappedGen}.
        //   INVARIANT: RuntimeStateOwner is moved exactly once below (into
        //   RuntimeWorldAuthority::publish — sole physical store-swap, INV-X4-3).
        auto owner = authority.ownerChannel().take(
            OwnerChannelKey{ intent.sequenceId,
                             static_cast<std::uint32_t>(intent.payload.publish.epoch),
                             intent.payload.publish.mappedGeneration });
        const bool hasOwner = static_cast<bool>(owner);

        // ★ D3 / C09S-7 段階10 (設計 §3.8.3): newWorld は owner だけから取る。
        //   r2 以前の 2 段 fallback（registry().lookup → p.newWorld）を削除した。
        //   削除の理由:
        //     1. fallback で得た参照を読む診断 consumer が存在しない（設計 §3.8.2 で確認）
        //     2. hasOwner == false では publish() を呼ばないため動作に寄与しない
        //     3. registry().lookup は 64 entry の全走査であり、見返りが無い
        //     4. p.newWorld を残すと「owner が無くても world はある」という誤読を招く
        //   ★ X4-B: didPublish で *newWorld を deref するため typed（const RuntimeState*）にする。
        const RuntimeState* newWorld = owner ? owner.get() : nullptr;

        // ★ work88 (X4-B §6.4 / X4-B-5): 一時生成 coordinator（makeRuntimePublishAuthority()）を廃止し、
        //   RuntimeWorldAuthority が sole physical publish gateway（INV-X4-2）。publish() 内部で
        //   commit metadata（publication bake）+ publishAndSwap（physical store swap）を束ねる
        //   （commit-before-swap ordering — Test 7）。PublishExecutor 側の authority.commit() は
        //   publish() が内包するため削除（commit 二重化防止・二十二次レビュー必須修正1）。
        //   ★ seal はここで実行（RuntimeState 完全型 — AudioEngine.h include 済み）。
        //   ★ didPublish / willRetire / retire は publish() の外（Execution tail）で Bridge 経由で
        //     実行する（X4-B の publish() 責務限定 — validate/commit/swap/return oldWorld・二十次 §20）。
        RuntimeState* oldWorld = nullptr;
        // ★ C09S-7 段階10 (設計 §3.1): commit の成否を if の外へ持ち出す。
        //   S1（hasOwner == false）は committed == false であり、Execution tail の
        //   失敗分岐へ入る。Published も Healthy も出ない。
        bool committed = false;
        // ★ WORK113 (D167 freeze): idle mirror の basis 検証。
        //   idle mirror は build 時点の published world の current/fading を再掲するだけであり、
        //   build 後に in-flight structural rebuild 等が commit され得る。その場合、world が指す
        //   DSP は既に retire/reclaim 済みで、swap すると retired DSP を再び current に据える
        //   UAF になる（D167: CoordinatorLoop の activeDsp->eqRt()）。次のいずれかなら swap しない:
        //     (1) basis（build 時の last committed）が現在の last committed と不一致
        //         = build 後に commit が成立した（retire は commit の tail でのみ起きる）。
        //     (2) world の current が現在の published world の current と不一致
        //         = producer が pointer を読んだ後に commit が成立した（basis 取り直しの窓）。
        //   破棄しても後続の rebuild が正しい world を publish する（idle mirror は liveness のみ）。
        const RuntimePublishWorld* publishedForIdleGuard =
            hasOwner ? ctx.engine.observePublishedWorld() : nullptr;
        const bool idleCurrentMismatch =
            hasOwner && p.decision.idleMirror && newWorld->engine.current != nullptr
            && (publishedForIdleGuard == nullptr
                || publishedForIdleGuard->engine.current != newWorld->engine.current);
        const bool staleIdleBasis =
            hasOwner && p.decision.idleMirror
            && (newWorld->publication.previousSequenceId
                    != ctx.engine.getLastCommittedPublicationSequence()
                || idleCurrentMismatch);
#if CONVOPEQ_ENABLE_TEST_HOOKS
        // ★ Issue #314: Reject 理由を test から識別する。production の分岐は変更しない。
        if (hasOwner && p.decision.idleMirror)
        {
            if (idleCurrentMismatch)
                ctx.engine.noteIdleCurrentMismatchRejectForTest();
            else if (staleIdleBasis)
                ctx.engine.noteStaleIdleBasisRejectForTest();
        }
#endif
        if (hasOwner)
        {
            if (!staleIdleBasis)
            {
                const_cast<RuntimeState*>(owner.get())->sealRecursively();   // PR-5: publish 前 immutable 化
                oldWorld = authority.publish(std::move(owner),
                                             RuntimeWorldAuthority::PublishMetadata{
                                                 p.boundary, p.version, intent.sequenceId,
                                                 p.epoch, p.mappedGeneration },
                                             &committed);
                // ★ work88（監査軽微指摘2）: publish() は seqId==0 / commit Faulted のみ失敗
                //   （producer 保証 + FIFO で到達不能）。失敗時は world が publish() 内で破棄されるため
                //   *newWorld を deref しない（dangling deref 防止）。committed==true のみ bridge 実行。
                AudioEngine::RuntimePublicationBridge bridge{ ctx.engine, ctx.engine.runtimePublicationValidator_ };
                if (committed)
                {
                    // ★ X4-B: 従来は core publishWorld が内部で実行していた didPublish/willRetire/retire。
                    //   Bridge は残る（十八次別視点8調査）— X4-B 後も didPublish/willRetire/retire を
                    //   PublishExecutor の Execution tail から呼ぶ。
                    bridge.didPublishRuntimeNonRt(*newWorld);
                    bridge.willRetireRuntimeNonRt(oldWorld);
                    bridge.retirePublishedRuntimeWorldNonRt(oldWorld, false);
                }
            }
        }
        // ★ D2: commit succeeded ⇒ drop the pending registry entry
        authority.registry().unregister(intent.sequenceId);

        // ═══════════════════════════════════════════════════════════════════════
        // ★ C09S-7 段階10 (設計 §3.1): commit の成否で Execution tail を排他分岐する。
        //   commit は「authority.publish() が committed == true を返したこと」だけを指す。
        //   enqueue の成功（facade の戻り値）は commit の成立ではない（設計 §3.4.1）。
        //   分岐は 2 つで排他であり、境界はこの if 1 か所だけである。
        // ═══════════════════════════════════════════════════════════════════════
        if (committed)
        {
            // ★ A3 Step 5-3 Execution tail (moved from audio-thread trySubmit).
            //   Decision Snapshot (p.decision) is fixed at enqueue (HANDLER-1 read-only).
            //   DSPHandle -> DSPCore* resolved here from the stable handle table (lifetime
            //   guaranteed: retire-after-commit ordering; table holds the DSPCore until this ISR call).
            DSPLifetimeManager lifetimeMgr(ctx.engine);
            const auto newResolved = ctx.engine.dspHandleRuntime().resolve(p.decision.newHandle);
            const auto oldResolved = ctx.engine.dspHandleRuntime().resolve(p.decision.oldHandle);
            CrossfadeAuthority::Decision decision{
                p.decision.needsCrossfade,
                p.decision.oldHasIR,
                p.decision.newHasIR,
                p.decision.fadeTimeSec
            };
#if CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS
            // ★ D127-NOGO diagnostic: tail 到達と oldDSP 配送の観測（observation-only）
            juce::Logger::writeToLog(juce::String::formatted(
                "[D127_TAIL] seq=%llu oldHandleNull=%d oldResolvedValid=%d needsCrossfade=%d",
                (unsigned long long) intent.sequenceId,
                p.decision.oldHandle.isNull() ? 1 : 0,
                oldResolved.valid ? 1 : 0,
                decision.needsCrossfade ? 1 : 0));
#endif
            ctx.transition.onPublishCompleted(
                newResolved.valid ? static_cast<AudioEngine::DSPCore*>(newResolved.instance) : nullptr,
                oldResolved.valid ? static_cast<AudioEngine::DSPCore*>(oldResolved.instance) : nullptr,
                p.decision.oldHandle,
                decision,
                lifetimeMgr);
            ctx.engine.advanceRetireEpoch();

            // ★ (a): Completion-notify — ISR post-commit. Routed through the orchestrator
            //   (Completion layer), NOT via IntentHandlerContext (Handler stays pure / HANDLER-1).
            //   Published の解決と Healthy 通知の要求はこの関数の中だけで起こる。
            ctx.engine.runtimeOrchestrator_->onPublishCommitted(intent.sequenceId, intent.payload.publish.recoveryObligationId);
        }
        else
        {
            // ★ 設計 §3.4.4: commit が成立しなかったときに行わないこと。
            //   - DSP 遷移（onPublishCompleted）を呼ばない（公開されていない DSP を activate しない）
            //   - advanceRetireEpoch を呼ばない（公開されていない world の retire を進めない）
            //   - Published として obligation を解決しない
            //   - Healthy 通知を出さない（commit していない publish を Healthy にしない）
            //   - commit 進捗を更新しない
            //   行うことは postRecoveryFailureSignal の 1 つだけである（orchestrator の中）。
            const auto cause = hasOwner ? convo::isr::PublishCompletionCause::CommitRejected
                                        : convo::isr::PublishCompletionCause::OwnerUnavailable;
            ctx.engine.runtimeOrchestrator_->onPublishCommitFailed(
                intent.sequenceId, intent.payload.publish.recoveryObligationId, cause);
        }

        // ★ 設計 §3.4.3 (K1〜K3): 排他分岐のそれぞれが Receipt を 1 回だけ送る。
        //   分岐の外に置かない。K4（admission 拒否 = publish に到達しない）はここに来ない。
        ctx.engine.runtimeOrchestrator_->onPublishProcessed(intent.sequenceId);
    }
};

} // namespace convo::isr
