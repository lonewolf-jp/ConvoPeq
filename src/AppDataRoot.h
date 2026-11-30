/*
    AppDataRoot.h
    ---------------------------------------------------------------------------
    ★ Phase 4E (2026-11-28): 設定・学習状態・キャッシュのルートを 1 か所で解決する。

    Windows 版 JUCE の userApplicationDataDirectory は CSIDL_APPDATA を使うため、
    環境変数 APPDATA を差し替えても保存先は変わらない（実測: Phase 4 Step 5）。
    測定時に実 %APPDATA% を触らないようにするため、次の規則で解決する。

      CONVOPEQ_APPDATA_DIR が非空  → そのパスを ConvoPeq のアプリケーションデータルートにする
      未設定 / 空                  → <userApplicationDataDirectory>/ConvoPeq（従来どおり）

    非 RT 専用。RT 経路から呼ばないこと（getenv・ファイルシステムに触れる）。
*/

#pragma once

#include <JuceHeader.h>

#include <cstdlib>

namespace convo
{

// ルートの解決だけを行う（ディレクトリは作らない）。
inline juce::File computeAppDataRoot()
{
    if (const char* overrideDir = std::getenv ("CONVOPEQ_APPDATA_DIR");
        overrideDir != nullptr && overrideDir[0] != '\0')
    {
        return juce::File (juce::String::fromUTF8 (overrideDir));
    }

    return juce::File::getSpecialLocation (juce::File::userApplicationDataDirectory)
               .getChildFile ("ConvoPeq");
}

// 解決のみ。--print-appdata-root のように副作用を出したくない経路で使う。
inline juce::File appDataRootWithoutCreate()
{
    return computeAppDataRoot();
}

// ルートを返し、無ければ作る（従来の各 getSettingsFile 等と同じ挙動）。
inline juce::File appDataRoot()
{
    const auto dir = computeAppDataRoot();

    if (! dir.isDirectory())
    {
        const auto result = dir.createDirectory();

        if (! result.wasOk())
            juce::Logger::writeToLog ("Warning: Could not create ConvoPeq application data directory: "
                                      + dir.getFullPathName());
    }

    return dir;
}

} // namespace convo
