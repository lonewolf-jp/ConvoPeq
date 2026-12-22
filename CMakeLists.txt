#============================================================================
# CMakeLists.txt  ── v0.6.12 (JUCE 8.0.12 / VS Code + MSVC + icx + Windows 11)
#
# ビルド環境:
#   - JUCE: 8.0.12
#   - Intel oneAPI (MKL/IPP)
#   - コンパイラ: MSVC 19.44+ (VS2022 17.11+) または Intel icx (oneAPI 2026.0)
#   - IDE: Visual Studio Code
#   - プラットフォーム: Windows 11 x64
#   - C++標準: C++20
#
# ビルド方法:
#   build.bat [Debug|Release]          # MSVC (デフォルト)
#   build.bat [Debug|Release] icx      # Intel icx
#   build.bat [Debug|Release] clean icx
#============================================================================

cmake_minimum_required(VERSION 3.22)

# CMP0091: MSVC_RUNTIME_LIBRARY プロパティを有効化
# CMake 3.9+ で導入。cmake_minimum_required(VERSION 3.22) により暗黙的に NEW だが、
# 明示指定により可読性・メンテナンス性を向上させる。
if(POLICY CMP0091)
  cmake_policy(SET CMP0091 NEW)
endif()

# Load project metadata from dedicated file
include(ProjectMetadata.cmake)

project(${APP_NAME}
    VERSION ${APP_VERSION_MAJOR}.${APP_VERSION_MINOR}.${APP_VERSION_PATCH}
    LANGUAGES CXX C)

# Tell CMake to generate the compile_commands.json file for clang-tidy.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

#------------------------------------------------------------
# Clang-Tidy Integration (Build-time analysis)
#------------------------------------------------------------
option(CONVOPEQ_ENABLE_CLANG_TIDY "Run clang-tidy during build" OFF)
find_program(CLANG_TIDY_EXECUTABLE clang-tidy)

# グローバル適用を明示的に無効化（JUCEモジュール巻き込み防止）
set(CMAKE_CXX_CLANG_TIDY "")

if(CONVOPEQ_ENABLE_CLANG_TIDY AND CLANG_TIDY_EXECUTABLE)
    message(STATUS "clang-tidy enabled: ${CLANG_TIDY_EXECUTABLE}")
else()
    message(STATUS "clang-tidy build-time integration disabled.")
endif()

# CONVO_CI_BUILD 定義時は NUC_DEBUG_GUARDS も有効化（デバッグガードの CI 対応）
if(DEFINED ENV{CONVO_CI_BUILD})
    add_compile_definitions(NUC_DEBUG_GUARDS)
    message(STATUS "CI build detected: NUC_DEBUG_GUARDS enabled")
    # ★ [P2-2] CI ビルド時は clang-tidy を強制 ON（ローカルは OFF 維持）
    set(CONVOPEQ_ENABLE_CLANG_TIDY ON CACHE BOOL "Run clang-tidy during build" FORCE)
endif()

#------------------------------------------------------------
# Intel MKL / IPP Detection (must run BEFORE test target link logic)
# ★ Fix: CONVOPEQ_HAS_MKL / IPP_FOUND must be set before any target_link_libraries
#   references MKL::MKL / IPP::ippcore, because CMake evaluates if() immediately.
#   ConvoPeq target doesn't exist yet at this point, so linking is deferred
#   to the post-target section below.
#------------------------------------------------------------
set(MKL_LINK static)
set(MKL_THREADING sequential)
set(MKL_INTERFACE_FULL intel_lp64)

option(CONVOPEQ_REQUIRE_MKL "Require Intel MKL for MSVC builds (uses system aligned allocator when OFF)" ON)
set(CONVOPEQ_HAS_MKL OFF)

if(DEFINED ENV{MKLROOT})
    list(APPEND CMAKE_PREFIX_PATH "$ENV{MKLROOT}")
    list(APPEND CMAKE_PREFIX_PATH "$ENV{MKLROOT}/lib/cmake/mkl")
endif()

if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    if(CONVOPEQ_REQUIRE_MKL)
        find_package(MKL REQUIRED CONFIG COMPONENTS intel_lp64 sequential)
        set(CONVOPEQ_HAS_MKL ON)
        message(STATUS "MKL: found via CMake Config, will link MKL::MKL (CONVOPEQ_REQUIRE_MKL=ON)")
    else()
        find_package(MKL CONFIG QUIET COMPONENTS intel_lp64 sequential)
        if(MKL_FOUND)
            set(CONVOPEQ_HAS_MKL ON)
            message(STATUS "MKL: found (CONVOPEQ_REQUIRE_MKL=OFF but MKL present)")
        else()
            message(STATUS "MKL: not found, CONVOPEQ_REQUIRE_MKL=OFF → system aligned allocator (work72)")
        endif()
    endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    # icx: /Qmkl:sequential でコンパイラがMKLを自動リンク
    set(CONVOPEQ_HAS_MKL ON)
    # icx: Intel コンパイラランタイム (libircmt.lib / libmmd.lib) のパスを明示
    set(_INTEL_COMPILER_ROOT "")
    if(DEFINED ENV{ONEAPI_ROOT})
        set(_INTEL_COMPILER_ROOT "$ENV{ONEAPI_ROOT}/compiler/latest/lib")
    endif()
    if(NOT _INTEL_COMPILER_ROOT OR NOT EXISTS "${_INTEL_COMPILER_ROOT}")
        set(_INTEL_COMPILER_ROOT "C:/Program Files (x86)/Intel/oneAPI/compiler/latest/lib")
    endif()
    # ★ Defer ConvoPeq link directories + /Qmkl to after target creation
    set(CONVOPEQ_INTEL_RT_LIB_DIR "${_INTEL_COMPILER_ROOT}")
    unset(_INTEL_COMPILER_ROOT)
endif()

#------------------------------------------------------------
# Intel IPP Detection (also moved before test targets)
#------------------------------------------------------------
set(IPP_LINK static)
set(IPP_THREADING sequential)
if(DEFINED ENV{IPPROOT})
    list(APPEND CMAKE_PREFIX_PATH "$ENV{IPPROOT}")
    list(APPEND CMAKE_PREFIX_PATH "$ENV{IPPROOT}/lib/cmake/ipp")
endif()
find_package(IPP QUIET CONFIG COMPONENTS ippcore ipps)
if(IPP_FOUND)
    message(STATUS "Intel IPP found.")
else()
    message(STATUS "Intel IPP not found - skipping (CI build or no IPP SDK).")
endif()

#------------------------------------------------------------
# ISR Runtime Regression Tests (minimal CTest)
#------------------------------------------------------------
option(CONVOPEQ_ENABLE_ISR_TESTS "Enable minimal ISR runtime regression tests" ON)
option(CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS "Enable runtime diagnostic logging (XRUN/MEM/VERIFY/WORLD/etc.)" OFF)
# IR ロード経路の診断出力（stderr）。既定 OFF。
# stderr が未ドレインのパイプの場合、LoaderThread の書き込みが止まり IR ロードが失敗するため、
# 通常ビルドでは出力しない。調査時のみ ON にする（既定ビルドで stderr 出力ゼロを保証する）。
option(CONVOPEQ_ENABLE_LOAD_CHAIN_DIAGNOSTICS "Enable IR load-chain diagnostics on stderr (investigation builds only)" OFF)
option(CONVOPEQ_ENABLE_TEST_HOOKS "Compile the audio-block test hook (verification builds only; default OFF)" OFF)
# ★ WORK113 (2026-11-18 Owner 承認): shutdown 基盤の TSan ハーネス（Linux clang 専用）。
#   ON にすると src/tests/tsan-substrate を登録する。
#   JUCE / MKL / IPP を要求しないため、Linux で単独 configure / build できる。
#   sanitize フラグは -DCMAKE_CXX_FLAGS で渡す（この option はフラグを設定しない）。
option(CONVOPEQ_ENABLE_TSAN_SUBSTRATE "Register the substrate ThreadSanitizer harness targets (Linux clang only; default OFF)" OFF)

# work113 P1-1（B-1 / 案E）: polyphase gain convention の補正。既定 ON（Part 8 E）。
# 旧挙動（2×/4×/8× で 0.75 / 0.5625 / 0.421875 = −2.50 / −5.00 / −7.50 dB）は
# -DCONVOPEQ_CORRECT_POLYPHASE_GAIN=OFF で再現できる。
option(CONVOPEQ_CORRECT_POLYPHASE_GAIN "Correct polyphase gain convention (B-1)" ON)

if(CONVOPEQ_ENABLE_ISR_TESTS)
    enable_testing()

    file(WRITE "${CMAKE_BINARY_DIR}/DartConfiguration.tcl"
        "SET(CTEST_PROJECT_NAME \"${PROJECT_NAME}\")\n"
        "SET(CTEST_SOURCE_DIRECTORY \"${CMAKE_SOURCE_DIR}\")\n"
        "SET(CTEST_BINARY_DIRECTORY \"${CMAKE_BINARY_DIR}\")\n")

    # ★ WORK113 (2026-11-18 Owner 承認): shutdown 基盤の ThreadSanitizer ハーネス。
    #   src/tests/tsan-substrate は単独 configure 可能な独立プロジェクトで、
    #   ルートの ConvoPeq フルビルドに依存しない（Linux clang 専用）。
    #   Windows (MSVC) には TSan が無いため、CONVOPEQ_ENABLE_TSAN_SUBSTRATE=ON を
    #   付けた configure でのみ登録する（既定 OFF。通常の Windows ビルドに影響しない）。
    if(CONVOPEQ_ENABLE_TSAN_SUBSTRATE)
        add_subdirectory(src/tests/tsan-substrate)
    endif()

    add_executable(ISRRuntimeIdentityTests
        src/tests/ISRRuntimeIdentityGeneratorsTests.cpp
    )

    add_executable(RuntimePublicationCoordinatorTests
        src/tests/RuntimePublicationCoordinatorTests.cpp
    )

    # ★ Phase-2: Admission Policy unit test (pure Policy — evaluateDeferred() only)。
    #   PublicationAdmission.cpp → AudioEngine.h → JuceHeader.h は CONVOPEQ_HAS_MKL を
    #   継承するため、ISRSemanticValidationTests と同一パターンで mkl インクルードパスを
    #   追加 + MKL::MKL をリンク（DiagnosticsConfig.h の mkl.h 解決 + mkl_malloc シンボル）。
    add_executable(PublicationAdmissionTests
        src/tests/PublicationAdmissionTests.cpp
        src/audioengine/PublicationAdmission.cpp
        src/tests/PublicationAdmissionTestRuntimeStubs.cpp
    )
    target_include_directories(PublicationAdmissionTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/convolver
        ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_include_directories(PublicationAdmissionTests SYSTEM PRIVATE
        "$ENV{MKLROOT}/include"
        "$ENV{IPPROOT}/include"
        ${CMAKE_CURRENT_SOURCE_DIR}/r8brain-free-src
    )
    target_link_libraries(PublicationAdmissionTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    target_compile_definitions(PublicationAdmissionTests PRIVATE _UNICODE UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    target_compile_features(PublicationAdmissionTests PRIVATE cxx_std_20)
    target_compile_options(PublicationAdmissionTests PRIVATE /utf-8)
    add_dependencies(PublicationAdmissionTests ConvoPeq)
    add_test(NAME PublicationAdmissionTests COMMAND PublicationAdmissionTests)

    # ISRSemanticValidationTests は ISR セマンティクス検証用。
    # RuntimePublicationCoordinator を直接使用するため .cpp を含める。
    # JUCE/MKL/r8brain の include path が必要（AudioEngine.h 経由の依存）。
    add_executable(ISRSemanticValidationTests
        src/tests/ISRSemanticValidationTests.cpp
        src/audioengine/ISRClosure.cpp
        src/audioengine/ISRPayloadTier.cpp
        src/audioengine/ISRRetireRouter.cpp
        src/audioengine/ISRRetire.cpp
        src/audioengine/ISRRetireRuntimeEx.cpp     # ★ A2: EpochControl (ctor referenced via LifetimeState)
        src/audioengine/ISRRuntimePublicationCoordinator.cpp
        src/audioengine/ISRDSPHandle.cpp
        src/audioengine/ISRDSPQuarantine.cpp
    )
    target_include_directories(ISRSemanticValidationTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/convolver
        ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_include_directories(ISRSemanticValidationTests SYSTEM PRIVATE
        "$ENV{MKLROOT}/include"
        "$ENV{IPPROOT}/include"
        ${CMAKE_CURRENT_SOURCE_DIR}/r8brain-free-src
    )
    if(NOT MSVC)
        # TSan test-only Windows/MKL/IPP compatibility layer.
        target_include_directories(ISRSemanticValidationTests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src/tests/tsan/stubs
            ${CMAKE_CURRENT_SOURCE_DIR}/src/tests/tsan
        )
    endif()
    if(MSVC)
        target_link_libraries(ISRSemanticValidationTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    else()
        # TSan portability: juce_gui_extra pulls gtk/gtk.h on Linux. The test only
        # needs juce_gui_basics (for juce::Colour) and curl (for juce_core).
        target_link_libraries(ISRSemanticValidationTests PRIVATE juce::juce_core juce::juce_gui_basics r8brain)
        if(TARGET CURL::libcurl)
            target_link_libraries(ISRSemanticValidationTests PRIVATE CURL::libcurl)
        else()
            target_link_libraries(ISRSemanticValidationTests PRIVATE curl)
        endif()
    endif()
    # JuceHeader.h の生成を ISRSemanticValidationTests より先に行う。
    # TSan/Linux ではアプリ本体ではなく ConvoPeqJuceHeader に依存させる（後で定義）。
    if(MSVC)
        add_dependencies(ISRSemanticValidationTests ConvoPeq)
    endif()

    # ★ work88 (P2-2): INV-3 / INV-5 不変条件テスト（RuntimePublicationCoordinator 直接使用）
    #   ISRSemanticValidationTests と同一パターンで ISR*.cpp を同一ターゲットに同梱する。
    add_executable(invariant_INV3_INV5Tests
        src/tests/invariant_INV3_INV5.cpp
        src/audioengine/ISRClosure.cpp
        src/audioengine/ISRPayloadTier.cpp
        src/audioengine/ISRRetireRouter.cpp
        src/audioengine/ISRRetire.cpp
        src/audioengine/ISRRetireRuntimeEx.cpp     # ★ A2: EpochControl (ctor referenced via LifetimeState)
        src/audioengine/ISRRuntimePublicationCoordinator.cpp
        src/audioengine/ISRDSPHandle.cpp
        src/audioengine/ISRDSPQuarantine.cpp
        src/audioengine/ISRShutdown.cpp            # ★ dash2 §2.2 (A2-G): ShutdownRuntime の Proof/Permit 生成
    )
    target_include_directories(invariant_INV3_INV5Tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/convolver
        ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_include_directories(invariant_INV3_INV5Tests SYSTEM PRIVATE
        "$ENV{MKLROOT}/include"
        "$ENV{IPPROOT}/include"
        ${CMAKE_CURRENT_SOURCE_DIR}/r8brain-free-src
    )
    target_link_libraries(invariant_INV3_INV5Tests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    # JuceHeader.h の生成を invariant_INV3_INV5Tests より先に行う
    add_dependencies(invariant_INV3_INV5Tests ConvoPeq)

    # ★ D101-31-B B-13: AdmissionPackedState unit tests
    add_executable(AdmissionPackedStateTests
        src/tests/AdmissionPackedStateTests.cpp
        src/audioengine/ISRShutdown.cpp
        src/audioengine/ISRClosure.cpp
        src/audioengine/ISRPayloadTier.cpp
        src/audioengine/ISRRetireRouter.cpp
        src/audioengine/ISRRetire.cpp
        src/audioengine/ISRRetireRuntimeEx.cpp
        src/audioengine/ISRRuntimePublicationCoordinator.cpp
        src/audioengine/ISRDSPHandle.cpp
        src/audioengine/ISRDSPQuarantine.cpp
    )
    target_include_directories(AdmissionPackedStateTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/convolver
        ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_include_directories(AdmissionPackedStateTests SYSTEM PRIVATE
        "$ENV{MKLROOT}/include"
        "$ENV{IPPROOT}/include"
        ${CMAKE_CURRENT_SOURCE_DIR}/r8brain-free-src
    )
    target_link_libraries(AdmissionPackedStateTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    target_compile_features(AdmissionPackedStateTests PRIVATE cxx_std_20)
    # ★ D101-31-D-3: AdmissionPackedStateTestAccess seam を有効化（テストビルドのみ）。
    #   ISRShutdown.h の friend 宣言は本define下でのみコンパイルされ、Production バイナリ無変更。
    target_compile_definitions(AdmissionPackedStateTests PRIVATE CONVOPEQ_UNIT_TESTS=1)
    add_dependencies(AdmissionPackedStateTests ConvoPeq)

    add_executable(RetireGraceSemanticsTests
        src/tests/RetireGraceSemanticsTests.cpp
        src/audioengine/ISRRetireRouter.cpp
    )

    # ★ D8-1 Wrapper+Cache Test-First
    add_executable(D8_1_WrapperCacheTests
        src/tests/D8_1_WrapperCacheTests.cpp
    )
    target_include_directories(D8_1_WrapperCacheTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_compile_features(D8_1_WrapperCacheTests PRIVATE cxx_std_20)
    add_test(NAME D8_1_WrapperCacheTests COMMAND D8_1_WrapperCacheTests)
    # V-09: structural checks must inspect THIS worktree, explicitly.
    set_tests_properties(D8_1_WrapperCacheTests PROPERTIES ENVIRONMENT "CONVOPEQ_SOURCE_ROOT=${CMAKE_CURRENT_SOURCE_DIR}")

    # ★ RES2-02 (O-20): scalar and AVX2 corruption guards must share one limit.
    add_executable(CorruptSampleGuardTests
        src/tests/CorruptSampleGuardTests.cpp
    )
    target_include_directories(CorruptSampleGuardTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_features(CorruptSampleGuardTests PRIVATE cxx_std_20)
    target_compile_options(CorruptSampleGuardTests PRIVATE /utf-8)
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(CorruptSampleGuardTests PRIVATE /arch:AVX2)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(CorruptSampleGuardTests PRIVATE /QxCORE-AVX2)
    endif()
    add_test(NAME CorruptSampleGuardTests COMMAND CorruptSampleGuardTests)

    # ★ #238: SimplePeakLimiter soft-knee static curve (expected values are
    #   literals derived outside the implementation; see the test header).
    add_executable(SimplePeakLimiterKneeTests
        src/tests/SimplePeakLimiterKneeTests.cpp
    )
    target_include_directories(SimplePeakLimiterKneeTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_link_libraries(SimplePeakLimiterKneeTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics)
    target_compile_features(SimplePeakLimiterKneeTests PRIVATE cxx_std_20)
    target_compile_options(SimplePeakLimiterKneeTests PRIVATE /utf-8)
    add_dependencies(SimplePeakLimiterKneeTests ConvoPeq)
    add_test(NAME SimplePeakLimiterKneeTests COMMAND SimplePeakLimiterKneeTests)

    # ★ D8-2-B-2: Test Infrastructure — Configurable Epoch Provider + T1/T2/T3/T4/T7/T8
    add_executable(D8_2_B_2_Tests
        src/tests/D8_2_B_2_Tests.cpp
        src/core/SnapshotCoordinator.cpp
        src/core/SnapshotFactory.cpp
        src/core/GlobalSnapshot.cpp
        src/audioengine/ISRRetireRouter.cpp
    )
    target_include_directories(D8_2_B_2_Tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_include_directories(D8_2_B_2_Tests SYSTEM PRIVATE
        "$ENV{MKLROOT}/include"
        "$ENV{IPPROOT}/include"
        ${CMAKE_CURRENT_SOURCE_DIR}/r8brain-free-src
    )
    target_link_libraries(D8_2_B_2_Tests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    add_dependencies(D8_2_B_2_Tests ConvoPeq)
    target_compile_definitions(D8_2_B_2_Tests PRIVATE JUCE_DSP_USE_INTEL_MKL=1)
    target_compile_features(D8_2_B_2_Tests PRIVATE cxx_std_20)
    target_compile_options(D8_2_B_2_Tests PRIVATE /EHsc /utf-8)
    add_test(NAME D8_2_B_2_Tests COMMAND D8_2_B_2_Tests)

    # ★ Phase 9-B Step 5-I: Terminal Telemetry Instrumentation Contract Tests (T-5.1-T-5.6)
    add_executable(TerminalTelemetryContractTests
        src/tests/TerminalTelemetryContractTests.cpp
        src/audioengine/ISRRetireRouter.cpp
    )
    target_link_libraries(TerminalTelemetryContractTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    add_dependencies(TerminalTelemetryContractTests ConvoPeq)
    target_include_directories(TerminalTelemetryContractTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_compile_features(TerminalTelemetryContractTests PRIVATE cxx_std_20)
    target_compile_definitions(TerminalTelemetryContractTests PRIVATE JUCE_DSP_USE_INTEL_MKL=1)
    target_include_directories(TerminalTelemetryContractTests SYSTEM PRIVATE "$ENV{MKLROOT}/include")
    add_test(NAME TerminalTelemetryContract COMMAND TerminalTelemetryContractTests)

    # ★ D101-9 Step 5-VI-D: HealthMonitor threshold contract tests (Tier 2-5 semantics).
    #   NOTE: intentionally NO add_dependencies(<Test> ConvoPeq) — that chain breaks with
    #   the pre-existing ConvoPeq.exe icx Debug link failure and skips these exes.
    add_executable(RuntimeHealthMonitorTierTests
        src/tests/RuntimeHealthMonitorTierTests.cpp
        src/audioengine/RuntimeHealthMonitor.cpp
        src/audioengine/ISRRetireRouter.cpp
    )
    target_link_libraries(RuntimeHealthMonitorTierTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    target_include_directories(RuntimeHealthMonitorTierTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    # Phase 1 build-environment repair (owner approved 2026-10-07): add the
    # MKL/IPP include propagation that the sibling test targets already BOOST:
    target_include_directories(RuntimeHealthMonitorTierTests SYSTEM PRIVATE
        "$ENV{MKLROOT}/include"
        "$ENV{IPPROOT}/include"
        ${CMAKE_CURRENT_SOURCE_DIR}/r8brain-free-src
    )
    # この build tree は MKLROOT/IPPROOT 未設定で構成済みのため、$ENV{} の
    # include が空になる。実ターゲットから include を伝播させる（環境修復のみ）。
    if(TARGET MKL::MKL)
        target_link_libraries(RuntimeHealthMonitorTierTests PRIVATE MKL::MKL)
    endif()
    if(TARGET IPP::ippcore)
        target_link_libraries(RuntimeHealthMonitorTierTests PRIVATE IPP::ippcore IPP::ipps)
    endif()
    target_compile_features(RuntimeHealthMonitorTierTests PRIVATE cxx_std_20)
    target_compile_options(RuntimeHealthMonitorTierTests PRIVATE /EHsc /utf-8)
    # ★ min/max macro collision guard: ISRRetireRouter.cpp pulls EpochDomain.h etc. whose
    #   numeric_limits<T>::max() calls break if windows.h leaks min/max without NOMINMAX.
    target_compile_definitions(RuntimeHealthMonitorTierTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    add_test(NAME RuntimeHealthMonitorTierTests COMMAND RuntimeHealthMonitorTierTests)

    # ★ BUG-12 (2026-12-04): CPU 機能検出の条件分離テスト（T12-1..T12-13）。
    #   純粋関数と取得経路を同じヘッダから使い、判定の二重実装を避ける。
    add_executable(CpuFeatureCheckTests
        src/tests/CpuFeatureCheckTests.cpp
        src/CpuFeatureCheck.cpp
    )
    target_include_directories(CpuFeatureCheckTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_features(CpuFeatureCheckTests PRIVATE cxx_std_20)
    target_compile_options(CpuFeatureCheckTests PRIVATE /EHsc /utf-8)
    target_compile_definitions(CpuFeatureCheckTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    add_test(NAME CpuFeatureCheck COMMAND CpuFeatureCheckTests)

    add_executable(CpuFeatureCheckStructuralTests
        src/tests/CpuFeatureCheckStructuralTests.cpp
    )
    target_compile_features(CpuFeatureCheckStructuralTests PRIVATE cxx_std_20)
    target_compile_options(CpuFeatureCheckStructuralTests PRIVATE /EHsc /utf-8)
    target_compile_definitions(CpuFeatureCheckStructuralTests PRIVATE
        NOMINMAX WIN32_LEAN_AND_MEAN
        CONVOPEQ_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    add_test(NAME CpuFeatureCheckStructural COMMAND CpuFeatureCheckStructuralTests)

    # ★ BUG-3 (2026-12-04): Overflow Rate 状態機械。
    #   OverflowRateStateTests は純粋関数だけを通す（product TU をリンクしない）。
    add_executable(OverflowRateStateTests
        src/tests/OverflowRateStateTests.cpp
    )
    target_include_directories(OverflowRateStateTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_features(OverflowRateStateTests PRIVATE cxx_std_20)
    target_compile_options(OverflowRateStateTests PRIVATE /EHsc /utf-8)
    add_test(NAME OverflowRateState COMMAND OverflowRateStateTests)

    #   OverflowRateIntegrationTests は実製品の checkOverflowRate() を通す。
    add_executable(OverflowRateIntegrationTests
        src/tests/OverflowRateIntegrationTests.cpp
        src/audioengine/RuntimeHealthMonitor.cpp
        src/audioengine/ISRRetireRouter.cpp
    )
    target_link_libraries(OverflowRateIntegrationTests PRIVATE
        juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    target_include_directories(OverflowRateIntegrationTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_include_directories(OverflowRateIntegrationTests SYSTEM PRIVATE
        "$ENV{MKLROOT}/include"
        "$ENV{IPPROOT}/include"
        ${CMAKE_CURRENT_SOURCE_DIR}/r8brain-free-src
    )
    target_compile_features(OverflowRateIntegrationTests PRIVATE cxx_std_20)
    target_compile_options(OverflowRateIntegrationTests PRIVATE /EHsc /utf-8)
    target_compile_definitions(OverflowRateIntegrationTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    # MKL include は環境変数ではなく実ターゲットから取る（この build tree は
    # MKLROOT 未設定で構成済みのため $ENV{MKLROOT} は空になる）。
    if(TARGET MKL::MKL)
        target_link_libraries(OverflowRateIntegrationTests PRIVATE MKL::MKL)
    endif()
    if(TARGET IPP::ippcore)
        target_link_libraries(OverflowRateIntegrationTests PRIVATE IPP::ippcore IPP::ipps)
    endif()
    add_test(NAME OverflowRateIntegration COMMAND OverflowRateIntegrationTests)

    # ★ C-09 (2026-12-04): 保存処理改善の構造テスト（N-1 / N-10 / N-12 / N-13）。
    add_executable(C09SaveStructuralTests
        src/tests/C09SaveStructuralTests.cpp
    )
    target_compile_features(C09SaveStructuralTests PRIVATE cxx_std_20)
    target_compile_options(C09SaveStructuralTests PRIVATE /EHsc /utf-8)
    target_compile_definitions(C09SaveStructuralTests PRIVATE
        CONVOPEQ_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    add_test(NAME C09SaveStructural COMMAND C09SaveStructuralTests)

    # ★ C09S-7 (2026-12-06): 追加レビューで指摘された 2 件の不具合の回帰テスト。
    #   不具合1: 初回 Unstable 時の retryInput 欠落（resume / nowMs / engineRateHz、
    #            未取得 candidate の failedKey 化）。
    #   不具合2: advanceRetryAfterFailure() の reason 上書き順序により、
    #            条件2 / 条件4 で許可された試行の失敗時にバックオフが戻らない。
    #   純粋ヘッダだけで完結する（JUCE 非依存）。RB-24〜RB-43 全体の登録ではない。
    add_executable(C09S7RetryPathRegressionTests
        src/tests/C09S7RetryPathRegressionTests.cpp
    )
    target_include_directories(C09S7RetryPathRegressionTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_features(C09S7RetryPathRegressionTests PRIVATE cxx_std_20)
    target_compile_options(C09S7RetryPathRegressionTests PRIVATE /EHsc /utf-8)
    add_test(NAME C09S7RetryPathRegression COMMAND C09S7RetryPathRegressionTests)

    # ★ C09S-7 段階5 (2026-12-06): 観測ログの整形・系列管理・Unstable 集約の検証。
    #   製品の学習ワーカーが実際に呼ぶ純粋ヘッダ（SessionInitDiagnosticLog.h）を
    #   直接呼ぶため、段階0〜4 の回帰テストのように呼び出し関係を写さない。
    #   JUCE 非依存。E0〜E9 のログ出力そのものではなく、その入力を作る関数を見る。
    add_executable(C09S7DiagnosticLogTests
        src/tests/C09S7DiagnosticLogTests.cpp
    )
    target_include_directories(C09S7DiagnosticLogTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_features(C09S7DiagnosticLogTests PRIVATE cxx_std_20)
    target_compile_options(C09S7DiagnosticLogTests PRIVATE /EHsc /utf-8)
    add_test(NAME C09S7DiagnosticLog COMMAND C09S7DiagnosticLogTests)

    # ★ C09S-7 段階6 (2026-12-06): RB-10〜RB-12 / RB-15〜RB-21 / RB-33 / RB-34 /
    #   RB-36〜RB-40 / RB-42 / RB-43 の pure テスト。Learner もエンジンも
    #   スレッドも起動せず、製品と同じ純粋ヘッダだけを直接呼ぶ。
    add_executable(C09S7PurePolicyTests
        src/tests/C09S7PurePolicyTests.cpp
    )
    target_include_directories(C09S7PurePolicyTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_features(C09S7PurePolicyTests PRIVATE cxx_std_20)
    target_compile_options(C09S7PurePolicyTests PRIVATE /EHsc /utf-8)
    add_test(NAME C09S7PurePolicy COMMAND C09S7PurePolicyTests)

    # ★ C09S-7 段階6 (2026-12-06): RB-9 / RB-13 / RB-23 / RB-31 / RB-32 と
    #   RB-38 / RB-40 / RB-42 の構造部。ソース走査のみで軽いので既定スイートに含める。
    add_executable(C09S7StructuralTests
        src/tests/C09S7StructuralTests.cpp
    )
    target_compile_features(C09S7StructuralTests PRIVATE cxx_std_20)
    target_compile_options(C09S7StructuralTests PRIVATE /EHsc /utf-8)
    target_compile_definitions(C09S7StructuralTests PRIVATE
        CONVOPEQ_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    add_test(NAME C09S7Structural COMMAND C09S7StructuralTests)

    # ★ C09S-7 段階10 (2026-12-08): Healthy Snapshot Producer 接続の契約テスト。
    #   RB-44 / RB-45 / RB-46 / RB-49 / RB-53 / RB-54 / RB-55 / RB-58 のうち
    #   エンジンを起動しない範囲（pure スロット + ソース構造）を担当する。
    #   エンジンを起動する RB-47 / RB-48 / RB-50 / RB-51 / RB-52 / RB-56 / RB-57 は
    #   AudioEngineHarness 側が担当する。
    add_executable(C09S7ProducerContractTests
        src/tests/C09S7ProducerContractTests.cpp
    )
    target_include_directories(C09S7ProducerContractTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_features(C09S7ProducerContractTests PRIVATE cxx_std_20)
    target_compile_options(C09S7ProducerContractTests PRIVATE /EHsc /utf-8)
    target_compile_definitions(C09S7ProducerContractTests PRIVATE
        CONVOPEQ_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    add_test(NAME C09S7ProducerContract COMMAND C09S7ProducerContractTests)

    # ★ 15-P-4-5-FIX: Tests for drainPendingRetireIntentsForShutdown()
    add_executable(ShutdownRetireIntentDrainTests
        src/tests/ShutdownRetireIntentDrainTests.cpp
        src/audioengine/ISRRetire.cpp
        src/audioengine/ISRRetireRuntimeEx.cpp
    )
    target_link_libraries(ShutdownRetireIntentDrainTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    add_dependencies(ShutdownRetireIntentDrainTests ConvoPeq)

    # ★ 15-P-7: Stuck-reader fallback regression tests (drainAllQuarantineStore)
    add_executable(StuckReaderFallbackDrainTests
        src/tests/StuckReaderFallbackDrainTests.cpp
        src/audioengine/ISRRetireRouter.cpp
        src/audioengine/ISRRetire.cpp
        src/audioengine/ISRRetireRuntimeEx.cpp
    )
    target_include_directories(StuckReaderFallbackDrainTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_link_libraries(StuckReaderFallbackDrainTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    add_dependencies(StuckReaderFallbackDrainTests ConvoPeq)
    target_compile_features(StuckReaderFallbackDrainTests PRIVATE cxx_std_20)
    target_compile_options(StuckReaderFallbackDrainTests PRIVATE /EHsc /utf-8)

    # ★ STG-10-D1 (RC-1): reader quarantine の決定論的 regression test。
    #   EpochDomain は header-only（AtomicAccess.h / ThreadHash.h も header-only）のため
    #   追加 .cpp は不要。公開 API のみを使用し test hook / production 変更は 0。
    add_executable(STG10ReaderQuarantineTests
        src/tests/STG10ReaderQuarantineTests.cpp
    )
    target_include_directories(STG10ReaderQuarantineTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_link_libraries(STG10ReaderQuarantineTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    add_dependencies(STG10ReaderQuarantineTests ConvoPeq)
    target_compile_features(STG10ReaderQuarantineTests PRIVATE cxx_std_20)
    target_compile_options(STG10ReaderQuarantineTests PRIVATE /EHsc /utf-8)

    # ★ A-closure (reader safety): ScopedEpochReader の決定論的 regression test。
    #   EpochDomain / ScopedEpochReader は header-only。公開 API のみ使用。
    add_executable(ScopedEpochReaderTests
        src/tests/ScopedEpochReaderTests.cpp
    )
    target_include_directories(ScopedEpochReaderTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_link_libraries(ScopedEpochReaderTests PRIVATE juce::juce_core)
    if(NOT MSVC)
        # Linux/TSan: juce_core's WebInputStream needs libcurl at link time.
        if(TARGET CURL::libcurl)
            target_link_libraries(ScopedEpochReaderTests PRIVATE CURL::libcurl)
        else()
            target_link_libraries(ScopedEpochReaderTests PRIVATE curl)
        endif()
    endif()
    target_compile_features(ScopedEpochReaderTests PRIVATE cxx_std_20)
    target_compile_options(ScopedEpochReaderTests PRIVATE /EHsc /utf-8)

    # ★ R-22: A-closure reader-safety 契約の構造的強制テスト。
    #   非 RT reader が guard 無しで追加された場合に CI を失敗させる。
    #   ソースを読むだけなので JUCE へはリンクしない。
    add_executable(ScopedEpochReaderStructuralTests
        src/tests/ScopedEpochReaderStructuralTests.cpp
    )
    target_compile_definitions(ScopedEpochReaderStructuralTests PRIVATE
        CONVOPEQ_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_compile_features(ScopedEpochReaderStructuralTests PRIVATE cxx_std_17)
    target_compile_options(ScopedEpochReaderStructuralTests PRIVATE /EHsc /utf-8)

    # ★ C-09 (2026-12-04): owner lease の排他契約テスト（JUCE 非依存）。
    add_executable(OwnerLeaseTests
        src/tests/OwnerLeaseTests.cpp
    )
    target_include_directories(OwnerLeaseTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_compile_features(OwnerLeaseTests PRIVATE cxx_std_17)
    target_compile_options(OwnerLeaseTests PRIVATE /EHsc /utf-8)
    add_test(NAME OwnerLease COMMAND OwnerLeaseTests)

    # ★ P0 残課題 (SafeStateSwapper): Epoch-based RCU コアの公開 API 単体テスト。
    #   S-1〜S-11（初期状態 / swap / reader 保護 / 回収 / fallback / 並行 reader）。
    #   SafeStateSwapper と ConvolverState は header + 単一 TU で完結する。
    add_executable(SafeStateSwapperTests
        src/tests/SafeStateSwapperTests.cpp
        src/ConvolverState.cpp
    )
    target_include_directories(SafeStateSwapperTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_link_libraries(SafeStateSwapperTests PRIVATE juce::juce_core juce::juce_graphics)
    target_compile_features(SafeStateSwapperTests PRIVATE cxx_std_20)
    target_compile_options(SafeStateSwapperTests PRIVATE /EHsc /utf-8)
    add_test(NAME SafeStateSwapper COMMAND SafeStateSwapperTests)

    # ★ WORK113: Queue/Gate/Drain の契約テスト（テスト専用 factory を有効化した単一 TU）。
    add_executable(DrainContractTests
        src/tests/DrainContractTests.cpp
    )
    target_include_directories(DrainContractTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_compile_definitions(DrainContractTests PRIVATE
        CONVOPEQ_ENABLE_DRAIN_TEST_FACTORY=1
    )
    target_link_libraries(DrainContractTests PRIVATE juce::juce_core)
    target_compile_features(DrainContractTests PRIVATE cxx_std_20)
    target_compile_options(DrainContractTests PRIVATE /EHsc /utf-8)
    add_test(NAME DrainContract COMMAND DrainContractTests)

    # ★ STG-11-D1 (Candidate B): EQ-owned router lifetime の決定論的 regression test。
    #   EQProcessor 本体（eqprocessor/*.cpp）をリンクし、public setter で D→Q→E→T
    #   まで駆動する。standalone target とすることで AudioEngineHarness の深い
    #   コールチェイン外で実行する（EQProcessor 約 281KB / RuntimeIntentCoordinator
    #   約 4.1MB のため stack 確保はしない。production も DSPCore ごと heap 生成）。
    #   harness 側にも runSTG11EQRetireTests() として配線する（二重実行で回帰を固定）。
    add_executable(STG11EQRetireTests
        src/tests/AudioEngineHarness/STG11EQRetireTests.cpp
        src/eqprocessor/BandHelper.cpp
        src/eqprocessor/EQProcessor.Coefficients.cpp
        src/eqprocessor/EQProcessor.Core.cpp
        src/eqprocessor/EQProcessor.Parameters.cpp
        src/eqprocessor/EQProcessor.Processing.cpp
        src/eqprocessor/EQProcessor.ProcessingCache.cpp
        src/eqprocessor/EQResponseSampler.cpp
        src/eqprocessor/PeakEstimator.cpp
        src/eqprocessor/UpperBoundEstimator.cpp
        src/audioengine/ISRRetireRouter.cpp
        src/audioengine/ISRRetire.cpp
        src/audioengine/ISRRetireRuntimeEx.cpp
        src/audioengine/ISRClosure.cpp
        src/audioengine/ISRPayloadTier.cpp
        src/audioengine/ISRRuntimePublicationCoordinator.cpp
        src/audioengine/ISRDSPHandle.cpp
        src/audioengine/ISRDSPQuarantine.cpp
    )
    target_include_directories(STG11EQRetireTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/convolver
        ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_include_directories(STG11EQRetireTests SYSTEM PRIVATE
        "$ENV{MKLROOT}/include"
        "$ENV{IPPROOT}/include"
        ${CMAKE_CURRENT_SOURCE_DIR}/r8brain-free-src
    )
    target_link_libraries(STG11EQRetireTests PRIVATE juce::juce_core juce::juce_dsp juce::juce_gui_extra juce::juce_gui_basics r8brain)
    # ★ icx guard: MKL::MKL exists only when find_package(MKL) ran, i.e. MSVC
    #   non-IntelLLVM (the IntelLLVM branch links MKL via /Qmkl:sequential by design).
    #   Same condition structure as the other MKL::MKL links in this file.
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        if(CONVOPEQ_HAS_MKL)
            target_link_libraries(STG11EQRetireTests PRIVATE MKL::MKL)
        endif()
    endif()
    add_dependencies(STG11EQRetireTests ConvoPeq)
    target_compile_features(STG11EQRetireTests PRIVATE cxx_std_20)
    target_compile_options(STG11EQRetireTests PRIVATE /EHsc /utf-8)
    # ★ AudioEngineHarness と同一の前提（NOMINMAX / JUCE defines / AVX2）。
    #   EQProcessor.Processing.cpp の fastTanhV256 / immintrin および
    #   windows.h の min/max マクロ衝突回避に必要。
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(STG11EQRetireTests PRIVATE /arch:AVX2)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(STG11EQRetireTests PRIVATE /QxCORE-AVX2)
    endif()
    target_compile_definitions(STG11EQRetireTests PRIVATE
        STG11_STANDALONE_MAIN=1
        JUCE_DSP_USE_INTEL_MKL=1
        CONVOPEQ_STANDALONE_ONLY=1
        CONVOPEQ_UNIT_TESTS=1
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        CONVOPEQ_ENABLE_CONVOLVER_SPLIT_LIFECYCLE=1
        CONVOPEQ_ENABLE_CONVOLVER_SPLIT_REBUILD=1
        CONVOPEQ_ENABLE_CONVOLVER_SPLIT_LOADER_THREAD=1
        CONVOPEQ_ENABLE_CONVOLVER_SPLIT_MIXED_PHASE=1
        CONVOPEQ_ENABLE_CONVOLVER_SPLIT_RESAMPLE=1
        CONVOPEQ_ENABLE_CONVOLVER_SPLIT_LOAD_PIPELINE=1
        CONVOPEQ_ENABLE_CONVOLVER_SPLIT_RUNTIME=1
        CONVOPEQ_ENABLE_CONVOLVER_SPLIT_STATE_UI=1
        JUCE_DONT_DEFINE_MIN_MAX_MACROS=1
        JUCE_USE_SSE_INTRINSICS=1
        JUCE_USE_SIMD=1
        $<$<PLATFORM_ID:Windows>:
            _UNICODE
            UNICODE
            NOMINMAX
            JUCE_ASIO=1
            _CRT_SECURE_NO_WARNINGS
        >
    )

    # ★ STG-11-D2 (R-A): SnapshotCoordinator Q-full 終端解決の決定論的 regression test。
    #   D8_2_B_2_Tests と同一の最小リンク集合（SnapshotCoordinator / SnapshotFactory /
    #   GlobalSnapshot / ISRRetireRouter）。standalone target とすることで
    #   AudioEngineHarness の深いコールチェイン外で実行する。
    #   harness 側にも runSTG11D2SnapshotRetireTests() として配線する。
    add_executable(STG11D2SnapshotRetireTests
        src/tests/STG11D2SnapshotRetireTests.cpp
        src/core/SnapshotCoordinator.cpp
        src/core/SnapshotFactory.cpp
        src/core/GlobalSnapshot.cpp
        src/audioengine/ISRRetireRouter.cpp
    )
    target_include_directories(STG11D2SnapshotRetireTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_include_directories(STG11D2SnapshotRetireTests SYSTEM PRIVATE
        "$ENV{MKLROOT}/include"
        "$ENV{IPPROOT}/include"
        ${CMAKE_CURRENT_SOURCE_DIR}/r8brain-free-src
    )
    target_link_libraries(STG11D2SnapshotRetireTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    add_dependencies(STG11D2SnapshotRetireTests ConvoPeq)
    target_compile_features(STG11D2SnapshotRetireTests PRIVATE cxx_std_20)
    target_compile_options(STG11D2SnapshotRetireTests PRIVATE /EHsc /utf-8)
    target_compile_definitions(STG11D2SnapshotRetireTests PRIVATE
        STG11D2_STANDALONE_MAIN=1
        JUCE_DSP_USE_INTEL_MKL=1
        CONVOPEQ_STANDALONE_ONLY=1
        CONVOPEQ_UNIT_TESTS=1
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        $<$<PLATFORM_ID:Windows>:
            _UNICODE
            UNICODE
            NOMINMAX
            JUCE_ASIO=1
            _CRT_SECURE_NO_WARNINGS
        >
    )
    # ★ Work91: ISRSoakTests — ヘッドレスデータ構造耐久（publish を含まない）。
    #   publish 系は AudioEngineHarness 側に配置する原則（doc/work91/soak-test-design.md §2.2）。
    #   ISRSemanticValidationTests と同じ include/link パターン（RuntimePublicationCoordinator
    #   を直接使用するため .cpp を含める）。
    add_executable(ISRSoakTests
        src/tests/ISRSoakTests.cpp
        src/audioengine/ISRClosure.cpp
        src/audioengine/ISRPayloadTier.cpp
        src/audioengine/ISRRetireRouter.cpp
        src/audioengine/ISRRetire.cpp
        src/audioengine/ISRRetireRuntimeEx.cpp     # ★ A2: EpochControl (ctor referenced via LifetimeState)
        src/audioengine/ISRRuntimePublicationCoordinator.cpp
        src/audioengine/ISRDSPHandle.cpp
        src/audioengine/ISRDSPQuarantine.cpp
    )
    target_include_directories(ISRSoakTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/convolver
        ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_include_directories(ISRSoakTests SYSTEM PRIVATE
        "$ENV{MKLROOT}/include"
        "$ENV{IPPROOT}/include"
        ${CMAKE_CURRENT_SOURCE_DIR}/r8brain-free-src
    )
    target_link_libraries(ISRSoakTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    add_dependencies(ISRSoakTests ConvoPeq)
    target_compile_features(ISRSoakTests PRIVATE cxx_std_20)
    target_compile_options(ISRSoakTests PRIVATE /EHsc /utf-8)

    add_test(NAME ISRSoakTests COMMAND ISRSoakTests)

    # ★ B2: OwnerChannel unit tests (OwnerChannel.h is JUCE-independent; tests sole-
    #   ownership transfer, single-take, key isolation, no-overwrite, no-leak under SPSC).
    add_executable(OwnerChannelTests
        src/tests/OwnerChannelTests.cpp
    )
    target_compile_features(OwnerChannelTests PRIVATE cxx_std_20)
    target_compile_options(OwnerChannelTests PRIVATE /EHsc /utf-8)
    target_include_directories(OwnerChannelTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    add_test(NAME OwnerChannel COMMAND OwnerChannelTests)

    # P0-2b: PublishReceipt DSPCore*削除 — DSPHandle 比較の検証
    # DSPHandleRuntime::getFadingRuntimeDSPHandle() の動作検証のため
    # ISRDSPHandle.cpp を同一ターゲットでコンパイルする。
    add_executable(NormalRetireDSPHandleCompareTests
        src/tests/NormalRetireDSPHandleCompareTests.cpp
        src/audioengine/ISRDSPHandle.cpp
    )

    add_executable(RuntimeSemanticSchemaValidationTests
        src/tests/RuntimeSemanticSchemaValidationTests.cpp
    )

    add_executable(ObservePathSingleSourceTests
        src/tests/ObservePathSingleSourceTests.cpp
    )

    add_executable(OverlapAuthoritySingularTests
        src/tests/OverlapAuthoritySingularTests.cpp
    )

    add_executable(ShadowCompareContractTests
        src/tests/ShadowCompareContractTests.cpp
    )

    add_executable(CrossfadeExecutorLocalContractTests
        src/tests/CrossfadeExecutorLocalContractTests.cpp
    )

    add_executable(RuntimeWorldAuthorityProjectionTests
        src/tests/RuntimeWorldAuthorityProjectionTests.cpp
    )

    add_executable(PartialPublicationRejectTests
        src/tests/PartialPublicationRejectTests.cpp
    )

    add_executable(RebuildAdmissionRegressionTests
        src/tests/RebuildAdmissionRegressionTests.cpp
    )

    add_executable(BuildInputSemanticContractTests
        src/tests/BuildInputSemanticContractTests.cpp
    )

    # ★ D101-13 Phase D-3: BuildError Retry Policy Contract Tests
    #   classifyBuildError() → BuildOutcome 8-value default policy を executable contract として固定
    #   小さな独立 target（BuildErrorPolicy.h のみ、JUCE非依存ヘッダオンリー）
    add_executable(BuildErrorClassificationTests
        src/tests/BuildErrorClassificationTests.cpp
    )
    target_compile_features(BuildErrorClassificationTests PRIVATE cxx_std_20)
    target_compile_options(BuildErrorClassificationTests PRIVATE /EHsc /utf-8)
    target_include_directories(BuildErrorClassificationTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    add_test(NAME BuildErrorClassificationTests COMMAND BuildErrorClassificationTests)

    # ★ D-5-2 Step 4-A: RetryScheduler single tests (delay executor)
    add_executable(RetrySchedulerTests
        src/tests/RetrySchedulerTests.cpp
        src/audioengine/RetryScheduler.cpp
    )
    target_compile_features(RetrySchedulerTests PRIVATE cxx_std_20)
    target_compile_options(RetrySchedulerTests PRIVATE /EHsc /utf-8)
    target_include_directories(RetrySchedulerTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_include_directories(RetrySchedulerTests SYSTEM PRIVATE "$ENV{MKLROOT}/include")
    target_link_libraries(RetrySchedulerTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    add_dependencies(RetrySchedulerTests ConvoPeq)
    target_compile_definitions(RetrySchedulerTests PRIVATE JUCE_DSP_USE_INTEL_MKL=1)
    add_test(NAME RetrySchedulerTests COMMAND RetrySchedulerTests)

    # ★ Phase3/5: Priority Integration Tests
    # ★ Bug#5: DeferredDeletionQueue reclaim 自動実測テスト
    #   MPMC epoch逆転測定・同時実行ストレステスト・基本機能検証
    add_executable(DeferredDeletionQueueReclaimTests
        src/tests/DeferredDeletionQueueReclaimTests.cpp
    )
    add_test(NAME DeferredDeletionQueueReclaimTests
        COMMAND DeferredDeletionQueueReclaimTests)

    # ★ domain tag (v2.9): §7.2 のレコーダ／型の契約を固定する単体テスト（JUCE 非依存）。
    #   #15-a/b/c、#6/#8/#13、#9/#10 を実行する。15-c-2 は --assert-probe を
    #   デバッガ接続で起動して確認する（通常の ctest では 15-c-1 相当＝ブレークしない）。
    add_executable(DomainTagTests
        src/tests/DomainTagTests.cpp
    )
    target_compile_features(DomainTagTests PRIVATE cxx_std_20)
    target_include_directories(DomainTagTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    add_test(NAME DomainTagTests
        COMMAND DomainTagTests)

    # ★ Phase 3A (P0-A): CoordinatorLoop の retire epoch 前進ゲート（JUCE 非依存）。
    #   同一 head への前進 1 回・tuple 変化での再前進・失敗時の再試行可能性を固定する。
    add_executable(CoordinatorRetireAdvanceGateTests
        src/tests/CoordinatorRetireAdvanceGateTests.cpp
    )
    target_compile_features(CoordinatorRetireAdvanceGateTests PRIVATE cxx_std_20)
    target_include_directories(CoordinatorRetireAdvanceGateTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    add_test(NAME CoordinatorRetireAdvanceGateTests
        COMMAND CoordinatorRetireAdvanceGateTests)

    # ★ Phase 3A (P0-A): Coordinator 専用 RCUReader の契約（reader grace / idle / join 競合）。
    add_executable(CoordinatorReaderContractTests
        src/tests/CoordinatorReaderContractTests.cpp
    )
    target_compile_features(CoordinatorReaderContractTests PRIVATE cxx_std_20)
    target_include_directories(CoordinatorReaderContractTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    add_test(NAME CoordinatorReaderContractTests
        COMMAND CoordinatorReaderContractTests)

    # ★ work88 (FUTURE-10 前提 0): MpscBoundedRing 単体テスト（Vyukov bounded MPSC）
    #   1/N producers・queue full・FIFO・producer hole・cross-type FIFO を検証
    add_executable(MpscBoundedRingTests
        src/tests/MpscBoundedRingTests.cpp
    )
    # ★ work88 (P2-3): producer-hole 再現テスト（CONVO_TESTING フック）を有効化。
    #   本番ターゲットには定義しない（ヘッダのフックは CONVO_TESTING 時のみコンパイルされる）。
    target_compile_definitions(MpscBoundedRingTests PRIVATE CONVO_TESTING=1)
    add_test(NAME MpscBoundedRingTests
        COMMAND MpscBoundedRingTests)

    # ★ dash2 §1.6.1 (Phase H): SequenceArithmetic 単体テスト（modular sequence arithmetic）
    #   isBefore/isAfter/isCompleted の正常系・out-of-order・duplicate・wraparound・antipode
    add_executable(SequenceArithmeticTests
        src/tests/SequenceArithmeticTests.cpp
    )
    add_test(NAME SequenceArithmeticTests
        COMMAND SequenceArithmeticTests)

    # ★ work88 (FUTURE-6 監査): DSPHandleTable 単体テスト（open addressing + tombstone）
    #   erase 後のクラスタ断絶リグレッション防止（find が後続エントリを探し続けること）
    add_executable(DSPHandleTableTests
        src/tests/DSPHandleTableTests.cpp
    )
    add_test(NAME DSPHandleTableTests
        COMMAND DSPHandleTableTests)

    add_executable(PriorityIntegrationTests
        src/tests/PriorityIntegrationTests.cpp
        src/audioengine/ISRRetire.cpp              # RetireRuntime
        src/audioengine/ISRRetireRuntimeEx.cpp     # A2: EpochControl (ctor referenced via LifetimeState)
    )
    target_compile_options(PriorityIntegrationTests PRIVATE /EHsc)
    # ★ A2: ISRRetireRuntimeEx.cpp pulls JuceHeader.h (via DspNumericPolicy.h) → add the JUCE include
    #   path + juce module link, mirroring ISRSemanticValidationTests (L95-110).
    target_include_directories(PriorityIntegrationTests PRIVATE
        "${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode"
        "${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules"
    )
    target_link_libraries(PriorityIntegrationTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    # ★ A2: ISRRetireRuntimeEx.cpp pulls JuceHeader.h (via DspNumericPolicy.h) → needs the JUCE include
    #   path + juce module link, mirroring ISRSemanticValidationTests. ConvoPeq dependency generates JuceHeader.h.
    target_include_directories(PriorityIntegrationTests PRIVATE
        "${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode"
        "${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules"
    )
    add_dependencies(PriorityIntegrationTests ConvoPeq)
    target_link_libraries(PriorityIntegrationTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)

    # ★ v14.0 Phase 8: Auto Gain Staging 契約テスト
    #   AutoGainPlanner::plan() の4パターン × Auto On/Off を検証（リファレンス実装）。
    #   JUCE/MKL に依存しない純粋関数テスト。
    add_executable(GainStagingContractTests
        src/tests/GainStagingContractTests.cpp
    )
    target_include_directories(GainStagingContractTests PRIVATE ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
    add_test(NAME GainStagingContractTests COMMAND GainStagingContractTests)

    # ★ WORK105: IR／ランタイム形状契約 negative tests
    #   rate/block mismatch → 拒否、一致／不明 → 許可。JUCE/MKL に依存しない純粋関数テスト。
    add_executable(IRRuntimeContractTests
        src/tests/IRRuntimeContractTests.cpp
    )
    target_include_directories(IRRuntimeContractTests PRIVATE
        ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_features(IRRuntimeContractTests PRIVATE cxx_std_20)
    add_test(NAME IRRuntimeContractTests COMMAND IRRuntimeContractTests)

    # ★ v14.0 Phase 8: EQ 応答計算の数学的契約テスト
    #   getMagnitudeSquared + svfToDisplayBiquad の数学的正当性を検証。
    #   JUCE/MKL に依存しない純粋数学テスト。
    add_executable(EQProcessorMaxGainTests
        src/tests/EQProcessorMaxGainTests.cpp
    )
    target_include_directories(EQProcessorMaxGainTests PRIVATE ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
    add_test(NAME EQProcessorMaxGainTests COMMAND EQProcessorMaxGainTests)

    # ★ v14.47: 3層リファクタリング 単体テスト
    #   PeakEstimator / UpperBoundEstimator / AnalysisMerge / EQResponseSampler
    #   JUCE/MKL に依存しない純粋数学テスト。
    add_executable(EQAnalysisUnitTests
        src/tests/EQAnalysisUnitTests.cpp
    )
    target_include_directories(EQAnalysisUnitTests PRIVATE ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
    add_test(NAME EQAnalysisUnitTests COMMAND EQAnalysisUnitTests)

    # ★ P1-1 Phase5: FFT Backend Concept + ProductionFft + TestFft テスト
    add_executable(FFTBackendTests
        src/tests/FFTBackendTests.cpp
        src/FFTBackend.cpp
        src/FFTExecutionContext.cpp
    )
    target_include_directories(FFTBackendTests PRIVATE ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES} ${CMAKE_SOURCE_DIR}/src)
    # ★ Guard IPP link: IPP::ippcore/IPP::ipps only exist if find_package(IPP) succeeded.
    #   CI runners without Intel oneAPI will have IPP_FOUND=FALSE → skip linking gracefully.
    if(IPP_FOUND)
        target_link_libraries(FFTBackendTests PRIVATE IPP::ippcore IPP::ipps)
    endif()
    target_compile_features(FFTBackendTests PRIVATE cxx_std_20)
    target_compile_options(FFTBackendTests PRIVATE /EHsc)
    add_test(NAME FFTBackendTests COMMAND FFTBackendTests)

    # ★ BUG-013: tailL1L2Multiplier の 2 冪制約（ヘッダ単体・外部依存なし）
    #   L2 の FFT 長 = 2 * l1Part * 倍率 が 2 の冪であることを固定する。
    add_executable(TailLayerMultiplierTests
        src/tests/TailLayerMultiplierTests.cpp
    )
    target_include_directories(TailLayerMultiplierTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_compile_features(TailLayerMultiplierTests PRIVATE cxx_std_20)
    target_compile_options(TailLayerMultiplierTests PRIVATE /EHsc /utf-8)
    add_test(NAME TailLayerMultiplierTests COMMAND TailLayerMultiplierTests)

    # ★ C-55 改修: C-ID 登録簿のうち外部依存なしで決定的に検証できる契約
    #   （C-20 / C-29 / C-36 / C-37）。JUCE も MKL も要らない。
    add_executable(Fix55ContractTests
        src/tests/Fix55ContractTests.cpp
    )
    target_include_directories(Fix55ContractTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_compile_features(Fix55ContractTests PRIVATE cxx_std_20)
    target_compile_options(Fix55ContractTests PRIVATE /EHsc /utf-8)
    add_test(NAME Fix55ContractTests COMMAND Fix55ContractTests)

    # ★ Phase 4A (2026-11-28 Owner 承認: Phase 4 設計 v3.2.2 §16.10)
    #   Reader 識別タグの不変テーブル契約（T61〜T65 / T73 / T74 / T87）。JUCE 非依存。
    add_executable(ReaderTagTableTests
        src/tests/ReaderTagTableTests.cpp
    )
    target_include_directories(ReaderTagTableTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_compile_features(ReaderTagTableTests PRIVATE cxx_std_20)
    target_compile_options(ReaderTagTableTests PRIVATE /EHsc /utf-8)
    add_test(NAME ReaderTagTableTests COMMAND ReaderTagTableTests)

    # ★ Phase 4A (2026-11-28 Owner 承認: Phase 4 設計 v3.2.2 §16.10)
    #   計測レジストリ／witness の契約（T52〜T56 / T66〜T69 / T72）。JUCE 非依存。
    add_executable(ReaderMeasureRegistryTests
        src/tests/ReaderMeasureRegistryTests.cpp
    )
    target_include_directories(ReaderMeasureRegistryTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_compile_features(ReaderMeasureRegistryTests PRIVATE cxx_std_20)
    target_compile_options(ReaderMeasureRegistryTests PRIVATE /EHsc /utf-8)
    # ★ 監査修正 2 (2026-11-28): readWitness の 2 巡目を決定的に作るテスト専用 seam。
    #   製品ビルドには seam の変数も関数も存在しない。
    target_compile_definitions(ReaderMeasureRegistryTests PRIVATE CONVOPEQ_READER_MEASURE_TEST_SEAMS=1)
    add_test(NAME ReaderMeasureRegistryTests COMMAND ReaderMeasureRegistryTests)

    # ★ Phase 4A (2026-11-28 Owner 承認: Phase 4 設計 v3.2.2 §16.10)
    #   T70（Router の Fake Provider 委譲）/ T71（ScopedEpochReader のキャッシュ契約）/
    #   T75（RCUReader の ID 入口）と、監査修正 5（キャッシュ全杯時の depth 1）。
    #   ISRRetireRouter.cpp をコンパイルするため RetireGraceSemanticsTests と同じ最小リンク集合。
    add_executable(ReaderTagEntryTests
        src/tests/ReaderTagEntryTests.cpp
        src/audioengine/ISRRetireRouter.cpp
    )
    target_include_directories(ReaderTagEntryTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_link_libraries(ReaderTagEntryTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    add_dependencies(ReaderTagEntryTests ConvoPeq)
    target_compile_definitions(ReaderTagEntryTests PRIVATE
        JUCE_DSP_USE_INTEL_MKL=1
        CONVOPEQ_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
        NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS
        _UNICODE UNICODE
    )
    target_include_directories(ReaderTagEntryTests SYSTEM PRIVATE "$ENV{MKLROOT}/include")
    target_compile_features(ReaderTagEntryTests PRIVATE cxx_std_20)
    target_compile_options(ReaderTagEntryTests PRIVATE /EHsc /utf-8)
    add_test(NAME ReaderTagEntryTests COMMAND ReaderTagEntryTests)

    # ★ Phase 5 Gate 2B (2026-11-28 Owner 承認): Pending Publish Pin の所有権・寿命契約。
    #   Receipt timeout を解放条件にしないこと、Shutdown の join 成功だけが全件回収点であることを、
    #   実物の PendingPublishPinRegistry / PublishReceiptWaiter とソース契約で固定する。
    add_executable(PendingPublishPinRegistryTests
        src/tests/PendingPublishPinRegistryTests.cpp
        src/audioengine/ISRDSPHandle.cpp
    )
    target_include_directories(PendingPublishPinRegistryTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
        ${CMAKE_CURRENT_SOURCE_DIR}/r8brain-free-src
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_link_libraries(PendingPublishPinRegistryTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    add_dependencies(PendingPublishPinRegistryTests ConvoPeq)
    target_compile_definitions(PendingPublishPinRegistryTests PRIVATE
        JUCE_DSP_USE_INTEL_MKL=1
        CONVOPEQ_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
        CONVOPEQ_PENDING_PUBLISH_PIN_REGISTRY_TEST_ACCESS=1
        NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS
        _UNICODE UNICODE
    )
    target_include_directories(PendingPublishPinRegistryTests SYSTEM PRIVATE "$ENV{MKLROOT}/include")
    if(DEFINED ENV{IPPROOT})
        target_include_directories(PendingPublishPinRegistryTests SYSTEM PRIVATE "$ENV{IPPROOT}/include")
    endif()
    if(TARGET IPP::ippcore)
        target_link_libraries(PendingPublishPinRegistryTests PRIVATE IPP::ippcore IPP::ipps)
    endif()
    target_compile_features(PendingPublishPinRegistryTests PRIVATE cxx_std_20)
    target_compile_options(PendingPublishPinRegistryTests PRIVATE /EHsc /utf-8)
    add_test(NAME PendingPublishPinRegistryTests COMMAND PendingPublishPinRegistryTests)

    # ★ PR-2: IdlePublishAttemptTable 単体契約（hook 非依存）。
    add_executable(IdlePublishAttemptTests
        src/tests/IdlePublishAttemptTests.cpp
    )
    target_include_directories(IdlePublishAttemptTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
        ${CMAKE_CURRENT_SOURCE_DIR}/r8brain-free-src
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_link_libraries(IdlePublishAttemptTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    add_dependencies(IdlePublishAttemptTests ConvoPeq)
    target_compile_definitions(IdlePublishAttemptTests PRIVATE
        JUCE_DSP_USE_INTEL_MKL=1
        CONVOPEQ_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
        NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS
        _UNICODE UNICODE
    )
    target_include_directories(IdlePublishAttemptTests SYSTEM PRIVATE "$ENV{MKLROOT}/include")
    if(DEFINED ENV{IPPROOT})
        target_include_directories(IdlePublishAttemptTests SYSTEM PRIVATE "$ENV{IPPROOT}/include")
    endif()
    if(TARGET IPP::ippcore)
        target_link_libraries(IdlePublishAttemptTests PRIVATE IPP::ippcore IPP::ipps)
    endif()
    target_compile_features(IdlePublishAttemptTests PRIVATE cxx_std_20)
    target_compile_options(IdlePublishAttemptTests PRIVATE /EHsc /utf-8)
    add_test(NAME IdlePublishAttemptTests COMMAND IdlePublishAttemptTests)

    # ★ Week2: boundExcessDb 分布測定ベンチマーク
    #   JUCE/MKL に依存しない純粋数学ベンチマーク。
    add_executable(EQBoundExcessBenchmark
        src/tests/EQBoundExcessBenchmark.cpp
    )
    target_include_directories(EQBoundExcessBenchmark PRIVATE ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
    add_test(NAME EQBoundExcessBenchmark COMMAND EQBoundExcessBenchmark --quick)

    if(CONVOPEQ_HAS_MKL AND MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_link_libraries(RuntimePublicationCoordinatorTests PRIVATE MKL::MKL)
        target_link_libraries(ISRSemanticValidationTests PRIVATE MKL::MKL)
        target_link_libraries(invariant_INV3_INV5Tests PRIVATE MKL::MKL)
        target_link_libraries(PartialPublicationRejectTests PRIVATE MKL::MKL)
        # ★ ASan-CMAKE-4 修正（2026-07-31）: FFTBackend.cpp が AlignedAllocation.h
        #   (mkl_malloc/mkl_free) を使用するため MKL::MKL をリンク（include も propagate される）
        target_link_libraries(FFTBackendTests PRIVATE MKL::MKL)
        # ★ Work91: ISRSoakTests も AlignedAllocation.h (mkl_malloc/mkl_free) を使用するため
        #   MKL::MKL をリンク（RuntimeState::createForBuilder が aligned_make_unique を呼ぶ）。
        target_link_libraries(ISRSoakTests PRIVATE MKL::MKL)
        # ★ Phase-2: PublicationAdmission.cpp → AudioEngine.h → JuceHeader.h に
        #   CONVOPEQ_HAS_MKL 定義を継承するため、mkl.h + mkl シンボルを解決する。
        #   ISRSemanticValidationTests と同一パターン。
        target_link_libraries(PublicationAdmissionTests PRIVATE MKL::MKL)
        # ★ DiagnosticsConfig.h は JUCE_DSP_USE_INTEL_MKL 定義에 따라 mkl.h 를 include する。
        #   ConvoPeq の PRIVATE 정의は 테스트 타깃에 상속되지 않으므로、
        #   여기서 직접 정의 + MKLROOT/include를 명시적으로 추가して mkl.h 解決을 보장する。
        target_compile_definitions(ISRSemanticValidationTests PRIVATE JUCE_DSP_USE_INTEL_MKL=1)
        target_compile_definitions(invariant_INV3_INV5Tests PRIVATE JUCE_DSP_USE_INTEL_MKL=1)
        target_compile_definitions(ISRSoakTests PRIVATE JUCE_DSP_USE_INTEL_MKL=1)
        target_compile_definitions(PublicationAdmissionTests PRIVATE JUCE_DSP_USE_INTEL_MKL=1)
        target_include_directories(ISRSemanticValidationTests SYSTEM PRIVATE "$ENV{MKLROOT}/include")
        target_include_directories(invariant_INV3_INV5Tests SYSTEM PRIVATE "$ENV{MKLROOT}/include")
        target_include_directories(ISRSoakTests SYSTEM PRIVATE "$ENV{MKLROOT}/include")
        target_include_directories(PublicationAdmissionTests SYSTEM PRIVATE "$ENV{MKLROOT}/include")
    endif()

    target_compile_features(ISRRuntimeIdentityTests PRIVATE cxx_std_20)
    target_compile_features(RuntimePublicationCoordinatorTests PRIVATE cxx_std_20)
    target_compile_features(ISRSemanticValidationTests PRIVATE cxx_std_20)
    target_compile_features(invariant_INV3_INV5Tests PRIVATE cxx_std_20)
    target_compile_features(RetireGraceSemanticsTests PRIVATE cxx_std_20)
    target_compile_features(ShutdownRetireIntentDrainTests PRIVATE cxx_std_20)
    target_compile_features(NormalRetireDSPHandleCompareTests PRIVATE cxx_std_20)
    target_compile_features(RuntimeSemanticSchemaValidationTests PRIVATE cxx_std_20)
    target_compile_features(ObservePathSingleSourceTests PRIVATE cxx_std_20)
    target_compile_features(OverlapAuthoritySingularTests PRIVATE cxx_std_20)
    target_compile_features(ShadowCompareContractTests PRIVATE cxx_std_20)
    target_compile_features(CrossfadeExecutorLocalContractTests PRIVATE cxx_std_20)
    target_compile_features(RuntimeWorldAuthorityProjectionTests PRIVATE cxx_std_20)
    target_compile_features(PartialPublicationRejectTests PRIVATE cxx_std_20)
    target_compile_features(GainStagingContractTests PRIVATE cxx_std_20)
    target_compile_features(EQProcessorMaxGainTests PRIVATE cxx_std_20)
    target_compile_features(EQAnalysisUnitTests PRIVATE cxx_std_20)
    target_compile_features(EQBoundExcessBenchmark PRIVATE cxx_std_20)
    target_compile_features(RebuildAdmissionRegressionTests PRIVATE cxx_std_20)
    target_compile_features(BuildInputSemanticContractTests PRIVATE cxx_std_20)
    target_compile_features(DeferredDeletionQueueReclaimTests PRIVATE cxx_std_20)
    target_compile_features(PriorityIntegrationTests PRIVATE cxx_std_20)
    target_include_directories(ISRRuntimeIdentityTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
    )
    target_include_directories(RuntimePublicationCoordinatorTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_include_directories(ISRSemanticValidationTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_include_directories(RetireGraceSemanticsTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_link_libraries(RetireGraceSemanticsTests PRIVATE juce::juce_core juce::juce_gui_extra juce::juce_gui_basics r8brain)
    add_dependencies(RetireGraceSemanticsTests ConvoPeq)
    # ★ E-1.9-A: ISRRetireRouter.cpp をコンパイルするため JUCE_DSP_USE_INTEL_MKL 定義と MKLROOT/include を追加
    target_compile_definitions(RetireGraceSemanticsTests PRIVATE JUCE_DSP_USE_INTEL_MKL=1)
    target_include_directories(RetireGraceSemanticsTests SYSTEM PRIVATE "$ENV{MKLROOT}/include")
    target_include_directories(ShutdownRetireIntentDrainTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_include_directories(NormalRetireDSPHandleCompareTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_include_directories(RuntimeSemanticSchemaValidationTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_include_directories(ObservePathSingleSourceTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_include_directories(OverlapAuthoritySingularTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_include_directories(ShadowCompareContractTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_include_directories(CrossfadeExecutorLocalContractTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_include_directories(RuntimeWorldAuthorityProjectionTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_include_directories(PartialPublicationRejectTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_include_directories(RebuildAdmissionRegressionTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_include_directories(BuildInputSemanticContractTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_include_directories(DeferredDeletionQueueReclaimTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_compile_features(MpscBoundedRingTests PRIVATE cxx_std_20)
    target_compile_options(MpscBoundedRingTests PRIVATE /EHsc /utf-8)
    target_include_directories(MpscBoundedRingTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_compile_features(SequenceArithmeticTests PRIVATE cxx_std_20)
    target_compile_options(SequenceArithmeticTests PRIVATE /EHsc /utf-8)
    target_include_directories(SequenceArithmeticTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_compile_features(DSPHandleTableTests PRIVATE cxx_std_20)
    target_compile_options(DSPHandleTableTests PRIVATE /EHsc /utf-8)
    target_include_directories(DSPHandleTableTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_include_directories(PriorityIntegrationTests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/core"
    )
    add_test(NAME ISRRuntimeIdentityGenerators COMMAND ISRRuntimeIdentityTests)
    add_test(NAME RuntimePublicationCoordinatorRejects COMMAND RuntimePublicationCoordinatorTests)
    add_test(NAME ISRSemanticValidationRejects COMMAND ISRSemanticValidationTests)
    add_test(NAME InvariantINV3INV5 COMMAND invariant_INV3_INV5Tests)
    # ★ 2026-11-08: ローダー世代契約（stale 拒否）の固定。ConvolverProcessor の
    #   loaderGeneration_ 削除に伴い、実効機構である GenerationManager のセマンティクスを
    #   engine 非依存のテストで固定する。
    add_executable(LoaderCurrencyContractTests src/tests/LoaderCurrencyContractTests.cpp)
    target_include_directories(LoaderCurrencyContractTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_features(LoaderCurrencyContractTests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(LoaderCurrencyContractTests PRIVATE /EHsc /utf-8)
    endif()
    add_test(NAME LoaderCurrencyContract COMMAND LoaderCurrencyContractTests)
    add_test(NAME AdmissionPackedState COMMAND AdmissionPackedStateTests)
    add_test(NAME RetireGraceSemantics COMMAND RetireGraceSemanticsTests)
    add_test(NAME ShutdownRetireIntentDrain COMMAND ShutdownRetireIntentDrainTests)
    add_test(NAME StuckReaderFallbackDrain COMMAND StuckReaderFallbackDrainTests)
    add_test(NAME STG10ReaderQuarantine COMMAND STG10ReaderQuarantineTests)
    add_test(NAME ScopedEpochReader COMMAND ScopedEpochReaderTests)
    add_test(NAME ScopedEpochReaderStructural COMMAND ScopedEpochReaderStructuralTests)
    add_test(NAME STG11EQRetire COMMAND STG11EQRetireTests)
    add_test(NAME STG11D2SnapshotRetire COMMAND STG11D2SnapshotRetireTests)
    add_test(NAME NormalRetireDSPHandleCompare COMMAND NormalRetireDSPHandleCompareTests)
    add_test(NAME RuntimeSemanticSchemaValidation COMMAND RuntimeSemanticSchemaValidationTests)
    add_test(NAME ObservePathSingleSource COMMAND ObservePathSingleSourceTests)
    add_test(NAME OverlapAuthoritySingular COMMAND OverlapAuthoritySingularTests)
    add_test(NAME ShadowCompareContract COMMAND ShadowCompareContractTests)
    add_test(NAME CrossfadeExecutorLocalContract COMMAND CrossfadeExecutorLocalContractTests)
    add_test(NAME RuntimeWorldAuthorityProjectionContract COMMAND RuntimeWorldAuthorityProjectionTests)
    add_test(NAME PartialPublicationReject COMMAND PartialPublicationRejectTests)
    add_test(NAME RebuildAdmissionRegression COMMAND RebuildAdmissionRegressionTests)
    # CI環境（CONVO_CI_BUILD定義時）は音声デバイスがないためスキップ
    if(NOT DEFINED ENV{CONVO_CI_BUILD})
        # V-07: launch the executable built in THIS build tree; the script must
        # not auto-detect (and launch) a binary from another working tree.
        add_test(NAME HeadlessAudioPathVerification COMMAND powershell -NoProfile -ExecutionPolicy Bypass -File ${CMAKE_CURRENT_SOURCE_DIR}/.github/scripts/cli-smoke-test.ps1 -ExePath "$<TARGET_FILE:ConvoPeq>" -KillExisting -RequireAudioCallbacks)
    endif()
    add_test(NAME BuildInputSemanticContract COMMAND BuildInputSemanticContractTests)
    add_test(NAME PriorityIntegration COMMAND PriorityIntegrationTests)

if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(TerminalTelemetryContractTests PRIVATE /utf-8)
        target_compile_options(ISRRuntimeIdentityTests PRIVATE /utf-8)
        target_compile_options(RuntimePublicationCoordinatorTests PRIVATE /utf-8)
        target_compile_options(ISRSemanticValidationTests PRIVATE /utf-8)
        target_compile_options(invariant_INV3_INV5Tests PRIVATE /utf-8)
        target_compile_options(AdmissionPackedStateTests PRIVATE /utf-8)
        target_compile_options(AdmissionPackedStateTests PRIVATE /utf-8)
        target_compile_options(RetireGraceSemanticsTests PRIVATE /utf-8)
        target_compile_options(ShutdownRetireIntentDrainTests PRIVATE /utf-8)
        target_compile_options(NormalRetireDSPHandleCompareTests PRIVATE /utf-8)
        target_compile_options(RuntimeSemanticSchemaValidationTests PRIVATE /utf-8)
        target_compile_options(ObservePathSingleSourceTests PRIVATE /utf-8)
        target_compile_options(OverlapAuthoritySingularTests PRIVATE /utf-8)
        target_compile_options(ShadowCompareContractTests PRIVATE /utf-8)
        target_compile_options(CrossfadeExecutorLocalContractTests PRIVATE /utf-8)
        target_compile_options(RuntimeWorldAuthorityProjectionTests PRIVATE /utf-8)
        target_compile_options(PartialPublicationRejectTests PRIVATE /utf-8)
        target_compile_options(RebuildAdmissionRegressionTests PRIVATE /utf-8)
        target_compile_options(BuildInputSemanticContractTests PRIVATE /utf-8)
        target_compile_options(PriorityIntegrationTests PRIVATE /utf-8)
        target_compile_options(ISRSoakTests PRIVATE /utf-8)
    endif()

    # テストターゲットに Windows プラットフォーム定義を追加（Debug ビルドでも標準ヘッダーが正しく include されるよう確保）
    if(WIN32)
        foreach(tgt IN ITEMS ISRRuntimeIdentityTests RuntimePublicationCoordinatorTests
                     ISRSemanticValidationTests invariant_INV3_INV5Tests
                     AdmissionPackedStateTests
                     RetireGraceSemanticsTests
                     ShutdownRetireIntentDrainTests
                     NormalRetireDSPHandleCompareTests
                     RuntimeSemanticSchemaValidationTests ObservePathSingleSourceTests
                     OverlapAuthoritySingularTests ShadowCompareContractTests
                     CrossfadeExecutorLocalContractTests RuntimeWorldAuthorityProjectionTests
                     PartialPublicationRejectTests RebuildAdmissionRegressionTests
                     BuildInputSemanticContractTests PriorityIntegrationTests ISRSoakTests
                     TerminalTelemetryContractTests
                     D8_2_B_2_Tests)
            target_compile_definitions(${tgt} PRIVATE
                _UNICODE UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS
            )
        endforeach()
    endif()

    # icx: テスト実行ファイルで LTCG(/Qipo) を無効化
    # icx(clang-cl) が LTCG 有効時に生成する .obj は lld-link が認識できない形式になり、
    # LNK1107 "ファイルが無効" エラーが発生する。テストはコンパイルのみ正常でリンク時に失敗する。
    if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        set_target_properties(ISRRuntimeIdentityTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(RuntimePublicationCoordinatorTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(ISRSemanticValidationTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(invariant_INV3_INV5Tests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(AdmissionPackedStateTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(RetireGraceSemanticsTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(ShutdownRetireIntentDrainTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(TerminalTelemetryContractTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(StuckReaderFallbackDrainTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(STG10ReaderQuarantineTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(ScopedEpochReaderTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(ScopedEpochReaderStructuralTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(STG11EQRetireTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(STG11D2SnapshotRetireTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(NormalRetireDSPHandleCompareTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(RuntimeSemanticSchemaValidationTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(ObservePathSingleSourceTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(OverlapAuthoritySingularTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(ShadowCompareContractTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(CrossfadeExecutorLocalContractTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(RuntimeWorldAuthorityProjectionTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(PartialPublicationRejectTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(RebuildAdmissionRegressionTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(BuildInputSemanticContractTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(D8_2_B_2_Tests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
        set_target_properties(ReaderTagEntryTests PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
    endif()

    # テストターゲットに /EHsc を追加（例外処理を有効化）
    # AlignedAllocation.h の throw/try-catch 使用箇所、および MSVC <chrono> の
    # 例外パスで C4530 (アンワインド未有効) が発生するため全コンパイラに適用
    target_compile_options(ISRRuntimeIdentityTests PRIVATE /EHsc)
    target_compile_options(RuntimePublicationCoordinatorTests PRIVATE /EHsc)
    target_compile_options(ISRSemanticValidationTests PRIVATE /EHsc)
    target_compile_options(invariant_INV3_INV5Tests PRIVATE /EHsc)
    target_compile_options(AdmissionPackedStateTests PRIVATE /EHsc)
    # ISRSemanticValidationTests は juce_core.cpp をコンパイルするため、
    # コマンドライン NOMINMAX=1 と JUCE の #define NOMINMAX（空）の衝突警告を抑制する。
    # （ConvoPeq 本体と同様の対応。CMakeLists.txt 参照）
    # ★ ASan-CMAKE-4 修正（2026-07-31）: これらの -Wno-* は Clang 系（icx）専用であり、
    #   MSVC cl では D8021（無効なコマンドライン引数）になる。Clang/icx 系のみに限定する。
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|IntelLLVM")
        target_compile_options(ISRSemanticValidationTests PRIVATE
            -Wno-unused-command-line-argument
            -Wno-macro-redefined
        )
    endif()
    target_compile_options(RetireGraceSemanticsTests PRIVATE /EHsc)
        target_compile_options(ShutdownRetireIntentDrainTests PRIVATE /EHsc)
        target_compile_options(TerminalTelemetryContractTests PRIVATE /EHsc)
    target_compile_options(NormalRetireDSPHandleCompareTests PRIVATE /EHsc)
    target_compile_options(RuntimeSemanticSchemaValidationTests PRIVATE /EHsc)
    target_compile_options(ObservePathSingleSourceTests PRIVATE /EHsc)
    target_compile_options(OverlapAuthoritySingularTests PRIVATE /EHsc)
    target_compile_options(ShadowCompareContractTests PRIVATE /EHsc)
    target_compile_options(CrossfadeExecutorLocalContractTests PRIVATE /EHsc)
    target_compile_options(RuntimeWorldAuthorityProjectionTests PRIVATE /EHsc)
    target_compile_options(PartialPublicationRejectTests PRIVATE /EHsc)
    target_compile_options(RebuildAdmissionRegressionTests PRIVATE /EHsc)
    target_compile_options(BuildInputSemanticContractTests PRIVATE /EHsc)
    # BuildInputSemanticContractTests: 大規模ソース読み取りでスタックオーバーフローを防ぐため8MBに拡大
    # B5: MSVC と IntelLLVM の両方で適用（clang-cl 互換）
    if(MSVC OR CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(BuildInputSemanticContractTests PRIVATE /GS-)
        target_link_options(BuildInputSemanticContractTests PRIVATE "/STACK:8388608")
    endif()

    # icx: MKL を使用するテストターゲットに /Qmkl:sequential を追加
    # （MSVC は target_link_libraries で MKL::MKL をリンク、icx はコンパイルオプションで
    #  リンク指示を .obj に埋め込む。ConvoPeq 本体は post-target MKL config セクションで設定済み）
    if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(RuntimePublicationCoordinatorTests PRIVATE /Qmkl:sequential)
        target_compile_options(PartialPublicationRejectTests PRIVATE /Qmkl:sequential)
        target_compile_options(AdmissionPackedStateTests PRIVATE /Qmkl:sequential)
        target_compile_options(STG11EQRetireTests PRIVATE /Qmkl:sequential)
    endif()
endif()

# バージョン文字列の分解 (必要に応じて使用)
# string(REPLACE "." ";" ConvoPeq_VERSION_LIST "${PROJECT_VERSION}")
# list(GET ConvoPeq_VERSION_LIST 0 ConvoPeq_VERSION_MAJOR)
# list(GET ConvoPeq_VERSION_LIST 1 ConvoPeq_VERSION_MINOR)
# list(GET ConvoPeq_VERSION_LIST 2 ConvoPeq_VERSION_PATCH)

#------------------------------------------------------------
# C++標準設定
#------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

#------------------------------------------------------------
# x64 固定（Visual Studio / Ninja Multi-Config）
#------------------------------------------------------------
if(WIN32)
    if(CMAKE_SIZEOF_VOID_P EQUAL 4)
        message(FATAL_ERROR "ConvoPeq must be configured as x64. Current target is x86.")
    endif()
endif()

#------------------------------------------------------------
# Windows RC Compiler Fix for Ninja
#------------------------------------------------------------
if(WIN32 AND CMAKE_GENERATOR MATCHES "Ninja")
    # MSVC環境が未初期化だと windows.h / C++標準ヘッダーが見つからない
    if(MSVC AND (NOT DEFINED ENV{VCToolsInstallDir} OR NOT DEFINED ENV{WindowsSdkDir}))
        message(FATAL_ERROR
            "MSVC/Windows SDK environment is not initialized.\n"
            "Please build via build.bat or run vcvarsall.bat x64 before CMake."
        )
    endif()

    if(DEFINED ENV{INCLUDE})
        # rc.exe 向けに INCLUDE を /I へ展開
        string(REPLACE ";" "|" _include_raw "$ENV{INCLUDE}")
        string(REPLACE "|" ";" INCLUDE_LIST "${_include_raw}")
        foreach(p IN LISTS INCLUDE_LIST)
            if(NOT p STREQUAL "")
                string(APPEND CMAKE_RC_FLAGS " /I\"${p}\"")
            endif()
        endforeach()
    endif()
endif()

#------------------------------------------------------------
# icx(Clang-cl) 전역 경고 억제
# NOMINMAX 재정의(-Wmacro-redefined) 및 UNUSED-COMMAND-LINE-ARGUMENT
# 경고는 JUCE 모듈(native header)과 충돌하므로 전역적으로 억제
#------------------------------------------------------------
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|IntelLLVM")
    add_compile_options(
        -Wno-macro-redefined
        -Wno-unused-command-line-argument
    )
endif()

#------------------------------------------------------------
# JUCEを追加（JUCE 8.0以降はextras/Build/CMake/JUCEModuleSupport.cmake不要）
# プロジェクトルートに JUCE/ ディレクトリが必要
#------------------------------------------------------------
add_subdirectory(JUCE)

#------------------------------------------------------------
# r8brain-free-src ライブラリの追加
#------------------------------------------------------------
add_library(r8brain INTERFACE)

# Mark r8brain includes as SYSTEM to suppress clang-tidy warnings.
target_include_directories(r8brain SYSTEM INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/r8brain-free-src")

target_compile_features(r8brain INTERFACE cxx_std_17)
target_compile_definitions(r8brain INTERFACE
    R8B_FASTTIMING=1          # 高速モード（推奨）
    R8B_EXTFILTERS=0
)

#------------------------------------------------------------
# GUIアプリケーション定義
#------------------------------------------------------------
juce_add_gui_app(ConvoPeq
    PRODUCT_NAME "${APP_NAME}"
    VERSION ${PROJECT_VERSION}
    COMPANY_NAME "${APP_COMPANY}"
    BUNDLE_ID "${APP_BUNDLE_ID}"
    ICON_BIG "resources/icon.png"
)

# ★ B13: MT-NUPC Measurement (Phase 1 — コンソールアプリ)
if(CONVOPEQ_ENABLE_ISR_TESTS)
    juce_add_console_app(MTNUPCMeasurement)
    target_sources(MTNUPCMeasurement PRIVATE
        src/tests/MT-NUPC-Measurement.cpp
        src/MKLNonUniformConvolver.cpp
        # P1-1: FFT Backend Concept + ProductionFft + FFTExecutionContext
        src/FFTBackend.cpp
        src/FFTExecutionContext.cpp
    )
    target_include_directories(MTNUPCMeasurement PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/convolver
        ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
    )
    target_include_directories(MTNUPCMeasurement SYSTEM PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/r8brain-free-src
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_compile_definitions(MTNUPCMeasurement PRIVATE
        JUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1
        $<$<BOOL:${CONVOPEQ_HAS_MKL}>:JUCE_DSP_USE_INTEL_MKL=1>
        JUCE_USE_SIMD=1
    )
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        if(CONVOPEQ_HAS_MKL)
            target_link_libraries(MTNUPCMeasurement PRIVATE MKL::MKL)
        else()
            message(STATUS "MTNUPCMeasurement: CONVOPEQ_HAS_MKL=OFF → skipping MKL link (system aligned allocator)")
        endif()
        target_compile_options(MTNUPCMeasurement PRIVATE /arch:AVX2)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(MTNUPCMeasurement PRIVATE /QxCORE-AVX2 /Qmkl:sequential
            -Wno-macro-redefined
            -Wno-unused-command-line-argument
        )
    endif()
    target_link_libraries(MTNUPCMeasurement PRIVATE r8brain)
    if(MSVC)
        target_compile_options(MTNUPCMeasurement PRIVATE /utf-8 /EHsc)
    endif()
    target_compile_definitions(MTNUPCMeasurement PRIVATE
        _UNICODE UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS
    )
    add_test(NAME MTNUPCMeasurement COMMAND MTNUPCMeasurement)
    juce_generate_juce_header(MTNUPCMeasurement)
    # ★ JUCE モジュールをリンク
    target_link_libraries(MTNUPCMeasurement PRIVATE
        juce::juce_core juce::juce_dsp juce::juce_audio_basics
        juce::juce_audio_utils juce::juce_events
    )
    # ★ IPP include (リンクは IPP 設定セクションで追加)
    if(DEFINED ENV{IPPROOT})
        target_include_directories(MTNUPCMeasurement SYSTEM PRIVATE "$ENV{IPPROOT}/include")
    endif()

    #------------------------------------------------------------
    # ★ Part 8 F/H/I: テール層の完全再構成・テール保持・先頭パーティション欠落の回帰
    #   受入 ID: F-1〜F-5 / H-1〜H-4 / I-1〜I-2（実装準備仕様 §3.2）
    #------------------------------------------------------------
    juce_add_console_app(TailLayerIntegrityTests)
    target_sources(TailLayerIntegrityTests PRIVATE
        src/tests/TailLayerIntegrityTests.cpp
        src/MKLNonUniformConvolver.cpp
        src/FFTBackend.cpp
        src/FFTExecutionContext.cpp
    )
    target_include_directories(TailLayerIntegrityTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/convolver
        ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
        ${CMAKE_CURRENT_SOURCE_DIR}/src/tests
    )
    target_include_directories(TailLayerIntegrityTests SYSTEM PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/r8brain-free-src
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_compile_definitions(TailLayerIntegrityTests PRIVATE
        JUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1
        $<$<BOOL:${CONVOPEQ_HAS_MKL}>:JUCE_DSP_USE_INTEL_MKL=1>
        JUCE_USE_SIMD=1
        _UNICODE UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS
    )
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(TailLayerIntegrityTests PRIVATE /arch:AVX2 /utf-8 /EHsc)
        if(CONVOPEQ_HAS_MKL)
            target_link_libraries(TailLayerIntegrityTests PRIVATE MKL::MKL)
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(TailLayerIntegrityTests PRIVATE
            /QxCORE-AVX2 /Qmkl:sequential
            -Wno-macro-redefined
            -Wno-unused-command-line-argument
        )
    endif()
    if(TARGET IPP::ippcore)
        target_link_libraries(TailLayerIntegrityTests PRIVATE IPP::ippcore IPP::ipps)
    endif()
    target_link_libraries(TailLayerIntegrityTests PRIVATE r8brain Psapi)
    add_test(NAME TailLayerIntegrityTests COMMAND TailLayerIntegrityTests)
    juce_generate_juce_header(TailLayerIntegrityTests)
    target_link_libraries(TailLayerIntegrityTests PRIVATE
        juce::juce_core juce::juce_dsp juce::juce_audio_basics
        juce::juce_audio_utils juce::juce_events
    )
    if(DEFINED ENV{IPPROOT})
        target_include_directories(TailLayerIntegrityTests SYSTEM PRIVATE "$ENV{IPPROOT}/include")
    endif()

    #------------------------------------------------------------
    # ★ B-1: AudioSegmentBuffer::create() の例外安全（RAII）
    #   確保関数が例外を投げたときに確保済みバッファが解放されることを固定する。
    #------------------------------------------------------------
    #------------------------------------------------------------
    # ★ B-11 A-1: evidence_manifest の measured 判定（provenance / status）
    #------------------------------------------------------------
    juce_add_console_app(ISREvidenceExporterTests)
    target_sources(ISREvidenceExporterTests PRIVATE
        src/tests/ISREvidenceExporterTests.cpp
        src/audioengine/ISREvidenceExporter.cpp
        src/audioengine/ISRClosureArtifactStore.cpp
        src/audioengine/ISREvidenceRunIdentity.cpp
    )
    target_include_directories(ISREvidenceExporterTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_include_directories(ISREvidenceExporterTests SYSTEM PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_compile_definitions(ISREvidenceExporterTests PRIVATE
        JUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1
        JUCE_USE_SIMD=1
        _UNICODE UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS
        # ★ 段階2: Store のテスト専用 seam（slotForPathForTest / failNextRegisterPathForTest）
        CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS=1
    )
    target_compile_options(ISREvidenceExporterTests PRIVATE /utf-8 /EHsc)
    add_test(NAME ISREvidenceExporterTests COMMAND ISREvidenceExporterTests)
    juce_generate_juce_header(ISREvidenceExporterTests)
    target_link_libraries(ISREvidenceExporterTests PRIVATE
        juce::juce_core juce::juce_events
    )

    juce_add_console_app(AudioSegmentBufferTests)
    target_sources(AudioSegmentBufferTests PRIVATE
        src/tests/AudioSegmentBufferTests.cpp
    )
    target_include_directories(AudioSegmentBufferTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/convolver
        ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
        ${CMAKE_CURRENT_SOURCE_DIR}/src/tests
    )
    target_include_directories(AudioSegmentBufferTests SYSTEM PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_compile_definitions(AudioSegmentBufferTests PRIVATE
        JUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1
        $<$<BOOL:${CONVOPEQ_HAS_MKL}>:JUCE_DSP_USE_INTEL_MKL=1>
        JUCE_USE_SIMD=1
        _UNICODE UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS
    )
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(AudioSegmentBufferTests PRIVATE /arch:AVX2 /utf-8 /EHsc)
        if(CONVOPEQ_HAS_MKL)
            target_link_libraries(AudioSegmentBufferTests PRIVATE MKL::MKL)
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(AudioSegmentBufferTests PRIVATE
            /QxCORE-AVX2 /Qmkl:sequential
            -Wno-macro-redefined
            -Wno-unused-command-line-argument
        )
    endif()
    target_link_libraries(AudioSegmentBufferTests PRIVATE Psapi)
    add_test(NAME AudioSegmentBufferTests COMMAND AudioSegmentBufferTests)
    juce_generate_juce_header(AudioSegmentBufferTests)
    target_link_libraries(AudioSegmentBufferTests PRIVATE
        juce::juce_core juce::juce_dsp juce::juce_audio_basics
        juce::juce_audio_utils juce::juce_events
    )

    #------------------------------------------------------------
    # ★ B-2: CMA-ES の早期終了条件（sigma 下限到達）の回帰
    #   設計結果を [SIG] 行で出力し、早期終了の有効化前後で比較できるようにする。
    #------------------------------------------------------------
    juce_add_console_app(AllpassDesignerCmaesTests)
    target_sources(AllpassDesignerCmaesTests PRIVATE
        src/tests/AllpassDesignerCmaesTests.cpp
        src/AllpassDesigner.cpp
        src/CmaEsOptimizerDynamic.cpp
    )
    target_include_directories(AllpassDesignerCmaesTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/convolver
        ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
        ${CMAKE_CURRENT_SOURCE_DIR}/src/tests
    )
    target_include_directories(AllpassDesignerCmaesTests SYSTEM PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_compile_definitions(AllpassDesignerCmaesTests PRIVATE
        JUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1
        $<$<BOOL:${CONVOPEQ_HAS_MKL}>:JUCE_DSP_USE_INTEL_MKL=1>
        JUCE_USE_SIMD=1
        _UNICODE UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS
    )
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(AllpassDesignerCmaesTests PRIVATE /arch:AVX2 /utf-8 /EHsc)
        if(CONVOPEQ_HAS_MKL)
            target_link_libraries(AllpassDesignerCmaesTests PRIVATE MKL::MKL)
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(AllpassDesignerCmaesTests PRIVATE
            /QxCORE-AVX2 /Qmkl:sequential
            -Wno-macro-redefined
            -Wno-unused-command-line-argument
        )
    endif()
    add_test(NAME AllpassDesignerCmaesTests COMMAND AllpassDesignerCmaesTests)
    juce_generate_juce_header(AllpassDesignerCmaesTests)
    target_link_libraries(AllpassDesignerCmaesTests PRIVATE
        juce::juce_core juce::juce_dsp juce::juce_audio_basics
        juce::juce_audio_utils juce::juce_events
    )

    #------------------------------------------------------------
    # ★ RES-F: CPU 性能予算の Release 専用テスト（実装準備仕様 §3.3）
    #   基準構成が MSVC Release x64 のため、CTest には Release 構成でのみ登録する。
    #   Debug では登録されない（＝評価していないことが ctest 一覧から判別できる）。
    #   1 サンプルあたり最低 5 音声秒、ウォームアップ 1 回を除外した 5 回の中央値、
    #   外乱検出（壁時計 / プロセス CPU 時間比）付き。閾値は 10 ms/s・32 MB で変更しない。
    #------------------------------------------------------------
    juce_add_console_app(TailLayerPerfTests)
    target_sources(TailLayerPerfTests PRIVATE
        src/tests/TailLayerPerfTests.cpp
        src/MKLNonUniformConvolver.cpp
        src/FFTBackend.cpp
        src/FFTExecutionContext.cpp
    )
    target_include_directories(TailLayerPerfTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/convolver
        ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
        ${CMAKE_CURRENT_SOURCE_DIR}/src/tests
    )
    target_include_directories(TailLayerPerfTests SYSTEM PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/r8brain-free-src
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_compile_definitions(TailLayerPerfTests PRIVATE
        JUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1
        $<$<BOOL:${CONVOPEQ_HAS_MKL}>:JUCE_DSP_USE_INTEL_MKL=1>
        JUCE_USE_SIMD=1
        _UNICODE UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS
    )
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(TailLayerPerfTests PRIVATE /arch:AVX2 /utf-8 /EHsc)
        if(CONVOPEQ_HAS_MKL)
            target_link_libraries(TailLayerPerfTests PRIVATE MKL::MKL)
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(TailLayerPerfTests PRIVATE
            /QxCORE-AVX2 /Qmkl:sequential
            -Wno-macro-redefined
            -Wno-unused-command-line-argument
        )
    endif()
    if(TARGET IPP::ippcore)
        target_link_libraries(TailLayerPerfTests PRIVATE IPP::ippcore IPP::ipps)
    endif()
    target_link_libraries(TailLayerPerfTests PRIVATE r8brain Psapi)
    # Release 構成のみ登録する（Debug / RelWithDebInfo では実行しない）。
    add_test(NAME TailLayerPerfTests COMMAND TailLayerPerfTests CONFIGURATIONS Release)
    # 性能測定は他テストと同時に走らせない（仕様 §3.3「他プロセスの負荷を排除」）。
    set_tests_properties(TailLayerPerfTests PROPERTIES RUN_SERIAL TRUE LABELS "perf")
    juce_generate_juce_header(TailLayerPerfTests)
    target_link_libraries(TailLayerPerfTests PRIVATE
        juce::juce_core juce::juce_dsp juce::juce_audio_basics
        juce::juce_audio_utils juce::juce_events
    )
    if(DEFINED ENV{IPPROOT})
        target_include_directories(TailLayerPerfTests SYSTEM PRIVATE "$ENV{IPPROOT}/include")
    endif()
endif()

#------------------------------------------------------------
# B-02: CacheManager ヘッダ検証（時間領域ディスクリプタ）の回帰
#   細工キャッシュによるマップ外読み出しを防ぐ検査の回帰。
#------------------------------------------------------------
if(CONVOPEQ_ENABLE_ISR_TESTS)
    juce_add_console_app(CacheManagerHeaderValidationTests)
    target_sources(CacheManagerHeaderValidationTests PRIVATE
        src/tests/CacheManagerHeaderValidationTests.cpp
        src/CacheManager.cpp
    )
    target_include_directories(CacheManagerHeaderValidationTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/convolver
        ${CMAKE_CURRENT_SOURCE_DIR}/src/tests
    )
    target_include_directories(CacheManagerHeaderValidationTests SYSTEM PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_compile_definitions(CacheManagerHeaderValidationTests PRIVATE
        JUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1
        $<$<BOOL:${CONVOPEQ_HAS_MKL}>:JUCE_DSP_USE_INTEL_MKL=1>
        JUCE_USE_SIMD=1
        _UNICODE UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS
    )
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(CacheManagerHeaderValidationTests PRIVATE /arch:AVX2 /utf-8 /EHsc)
        if(CONVOPEQ_HAS_MKL)
            target_link_libraries(CacheManagerHeaderValidationTests PRIVATE MKL::MKL)
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(CacheManagerHeaderValidationTests PRIVATE
            /QxCORE-AVX2 /Qmkl:sequential
            -Wno-macro-redefined
            -Wno-unused-command-line-argument
        )
    endif()
    target_link_libraries(CacheManagerHeaderValidationTests PRIVATE
        juce::juce_core juce::juce_dsp juce::juce_audio_basics
        juce::juce_audio_utils juce::juce_events
    )
    add_test(NAME CacheManagerHeaderValidationTests COMMAND CacheManagerHeaderValidationTests)
    juce_generate_juce_header(CacheManagerHeaderValidationTests)
endif()

#------------------------------------------------------------
# B-17: ASIO ブラックリストの用意（実行ファイル隣接 → ユーザー領域）と通知判断
#   どちらにも用意できない場合に、無言で起動しないことを固定する。
#------------------------------------------------------------
if(CONVOPEQ_ENABLE_ISR_TESTS)
    juce_add_console_app(AsioBlacklistSetupTests)
    target_sources(AsioBlacklistSetupTests PRIVATE
        src/tests/AsioBlacklistSetupTests.cpp
    )
    target_include_directories(AsioBlacklistSetupTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_include_directories(AsioBlacklistSetupTests SYSTEM PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_compile_definitions(AsioBlacklistSetupTests PRIVATE
        JUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1
        _UNICODE UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS
    )
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(AsioBlacklistSetupTests PRIVATE /utf-8 /EHsc)
    endif()
    target_link_libraries(AsioBlacklistSetupTests PRIVATE
        juce::juce_core juce::juce_events
    )
    add_test(NAME AsioBlacklistSetupTests COMMAND AsioBlacklistSetupTests)
    juce_generate_juce_header(AsioBlacklistSetupTests)
endif()

#------------------------------------------------------------
# B-04 / B-05: 入力ファイルの事前検査（RIFF チャンク境界・XML 上限）
#   JUCE 本体は改修せず、入口で拒否できることを確認する。
#------------------------------------------------------------
if(CONVOPEQ_ENABLE_ISR_TESTS)
    juce_add_console_app(InputInspectionTests)
    target_sources(InputInspectionTests PRIVATE
        src/tests/InputInspectionTests.cpp
        src/InputInspection.cpp
    )
    target_include_directories(InputInspectionTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/convolver
        ${CMAKE_CURRENT_SOURCE_DIR}/src/tests
    )
    target_include_directories(InputInspectionTests SYSTEM PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_compile_definitions(InputInspectionTests PRIVATE
        JUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1
        _UNICODE UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS
    )
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(InputInspectionTests PRIVATE /utf-8 /EHsc)
    endif()
    target_link_libraries(InputInspectionTests PRIVATE
        juce::juce_core juce::juce_events
    )
    add_test(NAME InputInspectionTests COMMAND InputInspectionTests)
    juce_generate_juce_header(InputInspectionTests)

    #------------------------------------------------------------
    # ★ B-15: 学習係数ファイルの version 管理と明示移行
    #------------------------------------------------------------
    juce_add_console_app(LearnedStateMigrationTests)
    target_sources(LearnedStateMigrationTests PRIVATE
        src/tests/LearnedStateMigrationTests.cpp
        src/learner/LearnedStateMigration.cpp
        src/InputInspection.cpp
    )
    target_include_directories(LearnedStateMigrationTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/convolver
        ${CMAKE_CURRENT_SOURCE_DIR}/src/tests
    )
    target_include_directories(LearnedStateMigrationTests SYSTEM PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_compile_definitions(LearnedStateMigrationTests PRIVATE
        JUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1
        _UNICODE UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS
    )
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(LearnedStateMigrationTests PRIVATE /utf-8 /EHsc)
    endif()
    target_link_libraries(LearnedStateMigrationTests PRIVATE
        juce::juce_core juce::juce_events
    )
    add_test(NAME LearnedStateMigrationTests COMMAND LearnedStateMigrationTests)
    juce_generate_juce_header(LearnedStateMigrationTests)
endif()

#------------------------------------------------------------
# work113 D-1R-2L: PersistentCache v3 Phase 0 Executable Contract (P0-1..P0-6)
#------------------------------------------------------------
# Owner instruction "Owner 回答 — D-1R-2K Phase 0 GO / Production
# Implementation NO-GO" section 8.
#
# PRODUCTION SOURCE CHANGE: NONE. The blocks below add test targets only.
# No production file is compiled into a different configuration, no seam is
# added to src/, and no RT path is touched (Owner section 9 pass conditions).
#
# Y-2 (forceTargetIRLengthSecForTest) was conditionally approved, but is NOT
# needed: Owner section 8 P0-1 defines the verification as pure arithmetic over
#     float32(2^21 / SR)  and  int(SR * float32(...))
# so the sweep runs entirely inside the test translation unit. The seam is
# therefore not introduced and the "production source semantic change: none"
# condition holds without any exception.
#
# Y-3 (production FaultPoint seam) is NOT approved, so P0-6 reproduces every
# failure sequence with test-owned fixtures only (read-only attribute,
# truncated file, concurrency) and asserts the current production contract by
# reading the production source text instead of instrumenting it.
if(CONVOPEQ_ENABLE_ISR_TESTS)
    # ---- P0-1 / P0-2 / P0-3 : pure arithmetic, no JUCE -----------------
    add_executable(PersistentCacheV3Phase0SRTests
        src/tests/PersistentCacheV3Phase0SRTests.cpp
    )
    target_include_directories(PersistentCacheV3Phase0SRTests PRIVATE
        ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
    target_compile_features(PersistentCacheV3Phase0SRTests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(PersistentCacheV3Phase0SRTests PRIVATE /utf-8 /EHsc)
        target_compile_definitions(PersistentCacheV3Phase0SRTests PRIVATE
            _UNICODE UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    endif()
    add_test(NAME PersistentCacheV3Phase0SRTests COMMAND PersistentCacheV3Phase0SRTests)

    # ---- P0-4 / P0-5 : classification + destructive matrix, no JUCE ----
    add_executable(PersistentCacheV3Phase0StateTests
        src/tests/PersistentCacheV3Phase0StateTests.cpp
    )
    target_include_directories(PersistentCacheV3Phase0StateTests PRIVATE
        ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
    target_compile_features(PersistentCacheV3Phase0StateTests PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(PersistentCacheV3Phase0StateTests PRIVATE /utf-8 /EHsc)
        target_compile_definitions(PersistentCacheV3Phase0StateTests PRIVATE
            _UNICODE UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    endif()
    add_test(NAME PersistentCacheV3Phase0StateTests COMMAND PersistentCacheV3Phase0StateTests)

    # ---- P0-6 : failure injection against the real cache implementation --
    juce_add_console_app(PersistentCacheV3Phase0FailureTests)
    target_sources(PersistentCacheV3Phase0FailureTests PRIVATE
        src/tests/PersistentCacheV3Phase0FailureTests.cpp
        src/MixedPhasePersistentCache.cpp
    )
    target_include_directories(PersistentCacheV3Phase0FailureTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_include_directories(PersistentCacheV3Phase0FailureTests SYSTEM PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_compile_definitions(PersistentCacheV3Phase0FailureTests PRIVATE
        JUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1
        JUCE_STANDALONE_APPLICATION=1
        JUCE_USE_SIMD=1
        _UNICODE UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS
    )
    # Owner D-1R-2AA section 7: enable the test-only timestamp-write / flush
    # fault-injection seam for THIS target only. Because the macro is defined
    # on this target alone, the seam is preprocessed out of every production
    # binary, so no permanent production fault point, resident flag, branch,
    # allocation or RT-reachable path is introduced anywhere else.
    target_compile_definitions(PersistentCacheV3Phase0FailureTests PRIVATE
        CONVOPEQ_PCACHE_TEST_SEAM=1
    )
    if(MSVC)
        target_compile_options(PersistentCacheV3Phase0FailureTests PRIVATE /utf-8 /EHsc)
    endif()
    # juce::AudioBuffer lives in juce_audio_basics (not juce_audio_utils),
    # and MixedPhasePersistentCache.h requires it.
    target_link_libraries(PersistentCacheV3Phase0FailureTests PRIVATE
        juce::juce_core juce::juce_events juce::juce_audio_basics
    )
    target_link_libraries(PersistentCacheV3Phase0FailureTests PRIVATE
        juce::juce_core juce::juce_events juce::juce_audio_basics
    )
    add_test(NAME PersistentCacheV3Phase0FailureTests COMMAND PersistentCacheV3Phase0FailureTests)
    juce_generate_juce_header(PersistentCacheV3Phase0FailureTests)

    # ---- P2-C2 : Phase 2 direct executable test matrix ----
    # Owner D-1R-2AJ section 7 requires DIRECT evidence for every canonical
    # predicate boundary, artifact classification, evictLRU(0) no-op, clear()
    # scoping and getEntryCount() semantics. The Phase 0 suites cover these only
    # indirectly.
    # PRODUCTION SOURCE CHANGE: NONE. Test target only.
    juce_add_console_app(PersistentCacheV3Phase2Tests)
    target_sources(PersistentCacheV3Phase2Tests PRIVATE
        src/tests/PersistentCacheV3Phase2Tests.cpp
        src/MixedPhasePersistentCache.cpp
    )
    target_include_directories(PersistentCacheV3Phase2Tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_include_directories(PersistentCacheV3Phase2Tests SYSTEM PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules
    )
    target_compile_definitions(PersistentCacheV3Phase2Tests PRIVATE
        JUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1
        JUCE_STANDALONE_APPLICATION=1
        JUCE_USE_SIMD=1
        _UNICODE UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS
    )
    if(MSVC)
        target_compile_options(PersistentCacheV3Phase2Tests PRIVATE /utf-8 /EHsc)
    endif()
    target_link_libraries(PersistentCacheV3Phase2Tests PRIVATE
        juce::juce_core juce::juce_events juce::juce_audio_basics
    )
    add_test(NAME PersistentCacheV3Phase2Tests COMMAND PersistentCacheV3Phase2Tests)
    juce_generate_juce_header(PersistentCacheV3Phase2Tests)
endif()

#------------------------------------------------------------
# ソースファイル
#------------------------------------------------------------
set(CONVOPEQ_ALL_SOURCES
    src/learner/LearnedStateMigration.cpp
    src/MainApplication.cpp
    src/MainWindow.cpp
    src/audioengine/AudioEngine.RebuildDispatch.cpp
    src/audioengine/AudioEngine.Commit.cpp
    src/audioengine/AudioEngine.CtorDtor.cpp
    src/audioengine/AudioEngine.Globals.cpp
    src/audioengine/AudioEngine.Learning.cpp
    src/audioengine/AudioEngine.Init.cpp
    src/audioengine/AudioEngine.Cache.cpp
    src/audioengine/AudioEngine.Snapshot.cpp
    src/audioengine/AudioEngine.Fifo.cpp
    src/audioengine/AudioEngine.Timer.cpp
    src/audioengine/AudioEngine.Mmcss.cpp
    src/audioengine/AudioEngine.Transition.cpp
    src/audioengine/AudioEngine.Parameters.cpp
    src/audioengine/AudioEngine.EQResponse.cpp
    src/audioengine/AudioEngine.UIEvents.cpp
    src/audioengine/AudioEngine.StateIO.cpp
    src/audioengine/AudioEngine.Threading.cpp
    src/audioengine/AudioEngine.Publication.cpp
    src/audioengine/AudioEngine.Reader.cpp
    src/audioengine/AudioEngine.Retire.cpp
    # ★ C09S-7 段階10: Healthy Snapshot Producer 接続（専用 worker と supervisor）。
    #   slot / pipeline はヘッダのみ（AudioEngine 非依存で単体テスト可能）。
    src/audioengine/HealthySnapshotWorker.cpp
    src/audioengine/HealthySnapshotWorkerSupervisor.cpp
    src/audioengine/ISRLifecycle.cpp
        src/audioengine/ISRRTExecution.cpp
            src/audioengine/ISRDSPHandle.cpp
                src/audioengine/ISRClosure.cpp
                src/audioengine/ISRClosureArtifactStore.cpp
                src/audioengine/ISREvidenceRunIdentity.cpp
                src/audioengine/ISRPayloadTier.cpp
                src/audioengine/ISRHB.cpp
                src/audioengine/ISRRetire.cpp
                src/audioengine/ISRRetireRouter.cpp
                src/audioengine/ISRShutdown.cpp
                src/audioengine/ISRRuntimePublicationCoordinator.cpp
                src/audioengine/ISRRuntimePublicationCoordinator_ProcessIntent.cpp
                src/audioengine/RuntimePublicationValidator.cpp
                src/audioengine/CrossfadeAuthority.cpp
                src/audioengine/PublicationAdmission.cpp
                src/audioengine/PublicationExecutor.cpp
                src/audioengine/RuntimePublicationOrchestrator.cpp
                src/audioengine/DSPLifetimeManager.cpp
                src/audioengine/ISRCoordinatorLoop.cpp  # ★ FUTURE-9: Dedicated Coordinator Worker
                src/audioengine/TelemetryRecorder.cpp
                src/audioengine/ISRDSPQuarantine.cpp
                src/audioengine/ISRClosureGraphWalker.cpp
                src/audioengine/ISRDebugRuntime.cpp
                src/audioengine/ISRRetireLatencyReport.cpp   # ★ 段階3: retire latency レポート producer
                src/audioengine/ISRPayloadTierEvidence.cpp   # ★ 段階4: payload tier レポート producer
                src/audioengine/ISRRetireRuntimeEx.cpp
                src/audioengine/FrozenRuntimeWorld.cpp          # ★ Phase4
                src/audioengine/ISREvidenceExporter.cpp
                src/audioengine/RetirePerEntryDump.cpp   # ★ v6.6: per-entry 計測の出力
                src/audioengine/RuntimeHealthMonitor.cpp
                src/audioengine/RuntimePolicyEngine.cpp    # ★ work37 Phase 0
                src/audioengine/RetryScheduler.cpp       # ★ D-5-2 Step 4-A: Delayed intent scheduler
                src/audioengine/WorldLifecycleAudit.cpp
                src/audioengine/AudioEngine.Processing.Latency.cpp
    src/audioengine/AudioEngine.Processing.PrepareToPlay.cpp
    src/audioengine/AudioEngine.Processing.ReleaseResources.cpp
    src/audioengine/AudioEngine.Processing.AudioBlock.cpp
    src/audioengine/AudioEngine.Processing.BlockDouble.cpp
    src/audioengine/AudioEngine.Processing.Snapshot.cpp
    src/audioengine/AudioEngine.Processing.DSPCoreLifecycle.cpp
    src/audioengine/AudioEngine.Processing.DSPCoreToBuffer.cpp
    src/audioengine/AudioEngine.Processing.DSPCoreFloat.cpp
    src/audioengine/AudioEngine.Processing.DSPCoreDouble.cpp
    src/audioengine/AudioEngine.Processing.DSPCoreIO.cpp
    src/CustomInputOversampler.cpp
    src/TruePeakDetector.cpp
    src/LoudnessMeter.cpp
    src/NoiseShaperLearnerTypes.h
    src/audioengine/RuntimeBuildTypes.h
    src/audioengine/RuntimeBuilder.h
    src/audioengine/DiagObjectRegistry.h
    src/audioengine/RuntimeBuilder.cpp
    src/audioengine/AutoGainPlanner.cpp  # ★ v14.0
    src/audioengine/AudioEngineProcessor.cpp
    src/PsychoacousticDither.cpp
    src/MKLRealTimeSetup.cpp
    # Convolver split implementation (v1)
    src/convolver/ConvolverProcessor.Internal.h
    src/convolver/ConvolverProcessor.Lifecycle.cpp
    src/convolver/ConvolverProcessor.Rebuild.cpp
    src/convolver/ConvolverProcessor.LoaderThread.cpp
    src/convolver/ConvolverProcessor.MixedPhase.cpp
    src/convolver/ConvolverProcessor.ResampleAndFallback.cpp
    src/convolver/ConvolverProcessor.LoadPipeline.cpp
    src/convolver/ConvolverProcessor.Runtime.cpp
    src/convolver/ConvolverProcessor.StateAndUI.cpp
    src/ConvolverState.cpp
    # Legacy monolithic (kept for backward compat, functions guarded by #if)
    src/MKLNonUniformConvolver.cpp
    # P1-1: FFT Backend Concept + ProductionFft + TestFft
    src/FFTBackend.cpp
    src/FFTExecutionContext.cpp
    src/eqprocessor/EQProcessor.Core.cpp
    src/eqprocessor/EQProcessor.Parameters.cpp
    src/eqprocessor/EQProcessor.Coefficients.cpp
    src/eqprocessor/EQProcessor.Processing.cpp
    src/eqprocessor/EQProcessor.ProcessingCache.cpp
    src/eqprocessor/PeakEstimator.cpp
    src/eqprocessor/UpperBoundEstimator.cpp
    src/eqprocessor/EQResponseSampler.cpp
    src/eqprocessor/BandHelper.cpp
    src/EQEditProcessor.cpp
    src/ConvolverControlPanel.cpp
    src/EQControlPanel.cpp
    src/SpectrumAnalyzerComponent.cpp
    src/DeviceSettings.cpp
    src/NoiseShaperLearningComponent.cpp
    src/OutputFilter.cpp
    src/NoiseShaperLearner.cpp
    src/AllpassDesigner.cpp
    src/CmaEsOptimizerDynamic.cpp
    src/AsioBlacklist.h
    src/CustomInputOversampler.h
    src/audioengine/AudioEngineProcessor.h
    src/PsychoacousticDither.h
    src/MKLNonUniformConvolver.h
    src/OutputFilter.h
    src/AllpassDesigner.h
    src/MixedPhaseOptimizationComponent.cpp
    src/IRConverter.cpp
    src/IRAnalyzer.cpp  # ★ v14.0
    src/InputInspection.cpp  # ★ B-04/B-05: 入力ファイルの事前検査
    src/ProgressiveUpgradeThread.cpp
    src/MixedPhasePersistentCache.cpp
    src/CacheManager.cpp
    src/ConvolverSettingsComponent.cpp
    src/IRDSP.cpp
    # Phase 1: RCU Snapshot Foundation (v13.0)
    src/core/EQParameters.h
    src/core/GlobalSnapshot.h
    src/core/GlobalSnapshot.cpp
    src/core/SnapshotParams.h
    src/core/SnapshotFactory.h
    src/core/SnapshotFactory.cpp
    src/core/SnapshotAssembler.h
    src/core/SnapshotAssembler.cpp
    src/core/EpochDomain.h
    src/core/RCUReader.h
    src/core/SnapshotCoordinator.h
    src/core/SnapshotCoordinator.cpp
    src/core/DeletionQueue.cpp
    # Phase 2: Types
    src/core/Types.h
    # Phase 3: Debounced snapshot worker
    src/core/CommandBuffer.h
    src/core/ThreadAffinityManager.h
    src/core/WorkerThread.h
    src/core/WorkerThread.cpp
    # ★ [P0-1] AVX2 ランタイムチェック
    src/CpuFeatureCheck.cpp
    src/CpuFeatureCheckDetail.h
)

target_sources(ConvoPeq PRIVATE ${CONVOPEQ_ALL_SOURCES})

#------------------------------------------------------------
# リンクとコンパイル定義
#------------------------------------------------------------
target_link_libraries(ConvoPeq PRIVATE
    juce::juce_audio_utils
    juce::juce_audio_devices
    juce::juce_audio_basics
    juce::juce_dsp
    juce::juce_gui_extra
    juce::juce_core
    r8brain
)

# Mark JUCE includes as SYSTEM to suppress clang-tidy warnings.
target_include_directories(ConvoPeq SYSTEM PRIVATE
    # This makes all headers under the JUCE modules directory treated as system headers.
    "${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules"
)

target_compile_definitions(ConvoPeq PRIVATE
    CONVOPEQ_STANDALONE_ONLY=1
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    CONVOPEQ_ENABLE_CONVOLVER_SPLIT_LIFECYCLE=1
    CONVOPEQ_ENABLE_CONVOLVER_SPLIT_REBUILD=1
    CONVOPEQ_ENABLE_CONVOLVER_SPLIT_LOADER_THREAD=1
    CONVOPEQ_ENABLE_CONVOLVER_SPLIT_MIXED_PHASE=1
    CONVOPEQ_ENABLE_CONVOLVER_SPLIT_RESAMPLE=1
    CONVOPEQ_ENABLE_CONVOLVER_SPLIT_LOAD_PIPELINE=1
    CONVOPEQ_ENABLE_CONVOLVER_SPLIT_RUNTIME=1
    CONVOPEQ_ENABLE_CONVOLVER_SPLIT_STATE_UI=1
    $<$<BOOL:${CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS}>:CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS=1>
    $<$<BOOL:${CONVOPEQ_ENABLE_LOAD_CHAIN_DIAGNOSTICS}>:CONVOPEQ_ENABLE_LOAD_CHAIN_DIAGNOSTICS=1>
    $<$<BOOL:${CONVOPEQ_CORRECT_POLYPHASE_GAIN}>:CONVOPEQ_CORRECT_POLYPHASE_GAIN=1>
    # CONVOPEQ_DIAG_SAMPLE_MASK は DiagnosticsConfig.h で自動設定 (Release:0xFF, Debug:0x3F)。
    # CMake 変数 CONVOPEQ_DIAG_SAMPLE_MASK が明示的に指定された場合のみ上書きする。
    $<$<BOOL:${CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS}>:$<$<BOOL:${CONVOPEQ_DIAG_SAMPLE_MASK}>:CONVOPEQ_DIAG_SAMPLE_MASK=${CONVOPEQ_DIAG_SAMPLE_MASK}>>
    JUCE_DONT_DEFINE_MIN_MAX_MACROS=1
    JUCE_APPLICATION_NAME_STRING="${APP_NAME}"
    JUCE_APPLICATION_VERSION_STRING="${PROJECT_VERSION}"
    # Windows/ASIO/SIMD settings preserved for functionality
    JUCE_USE_SSE_INTRINSICS=1
    JUCE_USE_SIMD=1
    $<$<PLATFORM_ID:Windows>:
        _UNICODE
        UNICODE
        NOMINMAX
        JUCE_ASIO=1
        _CRT_SECURE_NO_WARNINGS
    >
)

target_include_directories(ConvoPeq PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
    ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
)

#------------------------------------------------------------
# Intel MKL Configuration (post-target: linking + include paths)
# ★ Detection was moved above (before test target definitions) so CONVOPEQ_HAS_MKL
#   is available for guard clauses in the ISR test block.
#------------------------------------------------------------
# MKLROOT env var search path addition (for find_package fallback)
if(DEFINED ENV{MKLROOT})
    list(APPEND CMAKE_PREFIX_PATH "$ENV{MKLROOT}")
    list(APPEND CMAKE_PREFIX_PATH "$ENV{MKLROOT}/lib/cmake/mkl")
endif()

# Add MKL include directory as a SYSTEM path to suppress clang-tidy warnings.
if(DEFINED ENV{MKLROOT})
    target_include_directories(ConvoPeq SYSTEM PRIVATE "$ENV{MKLROOT}/include")
    if(TARGET MTNUPCMeasurement)
        target_include_directories(MTNUPCMeasurement SYSTEM PRIVATE "$ENV{MKLROOT}/include")
    endif()
    # ★ ASan-CMAKE-4 修正（2026-07-31）: FFTBackendTests は src/FFTBackend.cpp を含み、
    #   同ファイルが AlignedAllocation.h → mkl.h を include するため MKL include が必要。
    if(TARGET FFTBackendTests)
        target_include_directories(FFTBackendTests SYSTEM PRIVATE "$ENV{MKLROOT}/include")
    endif()
endif()

# Link MKL to ConvoPeq main target (detection already set CONVOPEQ_HAS_MKL above).
# ★ Note: find_package already called in the detection block above. Linking is deferred to here
#   because ConvoPeq target wasn't defined during detection.
if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    if(CONVOPEQ_HAS_MKL)
        target_link_libraries(ConvoPeq PRIVATE MKL::MKL)
    endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    target_compile_options(ConvoPeq PRIVATE /Qmkl:sequential)
    if(DEFINED ENV{ONEAPI_ROOT})
        set(_INTEL_COMPILER_ROOT "$ENV{ONEAPI_ROOT}/compiler/latest/lib")
    else()
        set(_INTEL_COMPILER_ROOT "C:/Program Files (x86)/Intel/oneAPI/compiler/latest/lib")
    endif()
    if(EXISTS "${_INTEL_COMPILER_ROOT}")
        target_link_directories(ConvoPeq PRIVATE "${_INTEL_COMPILER_ROOT}")
        if(TARGET MTNUPCMeasurement)
            target_link_directories(MTNUPCMeasurement PRIVATE "${_INTEL_COMPILER_ROOT}")
        endif()
        message(STATUS "icx: Intel compiler runtime lib dir = ${_INTEL_COMPILER_ROOT}")
    else()
        message(WARNING "icx: Intel compiler runtime lib dir not found. Link may fail with LNK1104 (libircmt.lib).")
    endif()
    unset(_INTEL_COMPILER_ROOT)
endif()

# ★ work72: JUCE_DSP_USE_INTEL_MKL は MKL が実際に利用可能な場合のみ定義
if(CONVOPEQ_HAS_MKL)
    if(TARGET ConvoPeq)
        # ★ 2026-08-08: icx (IntelLLVM) では /Qmkl:sequential によりコンパイラが自動リンクする。
        #   find_package(MKL) は icx 分岐で呼ばれないため MKL::MKL ターゲットが存在しない。
        #   MSVC (cl) の場合のみ MKL::MKL target_link_libraries を実行する。
        if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
            target_link_libraries(ConvoPeq PRIVATE MKL::MKL)
        endif()
    endif()
    message(STATUS "JUCE_DSP_USE_INTEL_MKL=1 → MKL allocator (mkl_malloc/mkl_free)")
    target_compile_definitions(ConvoPeq PRIVATE JUCE_DSP_USE_INTEL_MKL=1)
else()
    message(STATUS "JUCE_DSP_USE_INTEL_MKL undefined → system aligned allocator (work72)")
endif()

#------------------------------------------------------------
# Intel IPP Configuration
#------------------------------------------------------------
if(DEFINED ENV{IPPROOT})
    list(APPEND CMAKE_PREFIX_PATH "$ENV{IPPROOT}")
    list(APPEND CMAKE_PREFIX_PATH "$ENV{IPPROOT}/lib/cmake/ipp")
    target_include_directories(ConvoPeq SYSTEM PRIVATE "$ENV{IPPROOT}/include")
    if(TARGET MTNUPCMeasurement)
        target_include_directories(MTNUPCMeasurement SYSTEM PRIVATE "$ENV{IPPROOT}/include")
    endif()
endif()

if(IPP_FOUND)
    message(STATUS "Intel IPP found.")
    target_link_libraries(ConvoPeq PRIVATE IPP::ippcore IPP::ipps)
    if(TARGET MTNUPCMeasurement)
        target_link_libraries(MTNUPCMeasurement PRIVATE IPP::ippcore IPP::ipps)
    endif()
else()
    message(STATUS "Intel IPP not found - skipping (CI build or no IPP SDK).")
endif()

#------------------------------------------------------------
# JUCEヘッダー自動生成 (JuceHeader.h)
#------------------------------------------------------------
juce_generate_juce_header(ConvoPeq)

# TSan/Linux: generate JuceHeader.h without building the ConvoPeq app body.
# The Windows build keeps the app dependency above.
if(NOT MSVC AND TARGET ISRSemanticValidationTests)
    add_custom_target(ConvoPeqJuceHeader
        DEPENDS "${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode/JuceHeader.h")
    add_dependencies(ISRSemanticValidationTests ConvoPeqJuceHeader)
endif()

#------------------------------------------------------------
# PGO (Profile-Guided Optimization) Support
# MSVC専用・Ninja Multi-Config対応・Audio thread制約完全遵守
# プロファイル収集は build\ConvoPeq_artefacts\Release\ConvoPeq.exe 実行時を前提
# .pgd も .pgc と同じ artefacts/Release フォルダ内に配置（ユーザーの指摘対応）
#------------------------------------------------------------
option(CONVOPEQ_PGO_INSTRUMENT "PGO instrumentation build (1st pass: /GENPROFILE)" OFF)
option(CONVOPEQ_PGO_USE        "PGO optimized build (2nd pass: /USEPROFILE)" OFF)
set(CONVOPEQ_PGO_PGD "${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/Release/ConvoPeq.pgd" CACHE FILEPATH "PGO .pgd file path (USE phase)")

# B3: icx で PGO が要求された場合は警告
if(CONVOPEQ_PGO_INSTRUMENT AND CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    message(WARNING "[PGO] PGO is currently supported only for MSVC. "
                    "icx users: /Qprof-gen and /Qprof-use are available but not yet integrated.")
endif()

if(CONVOPEQ_PGO_INSTRUMENT)
    message(STATUS "[PGO] Instrumentation mode enabled (/GENPROFILE) ── .pgc/.pgdはartefacts/Release内")
    target_compile_options(ConvoPeq PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/GL>           # Whole Program Optimization
    )
    target_link_options(ConvoPeq PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/LTCG /GENPROFILE:PGD=${CONVOPEQ_PGO_PGD}>
    )
elseif(CONVOPEQ_PGO_USE)
    message(STATUS "[PGO] Optimization mode enabled (/USEPROFILE with ${CONVOPEQ_PGO_PGD})")
    target_compile_options(ConvoPeq PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/GL>
    )
    target_link_options(ConvoPeq PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/LTCG /USEPROFILE:PGD=${CONVOPEQ_PGO_PGD}>
    )
else()
    # 通常のRelease（LTCGのみ）
    if("Release" IN_LIST CMAKE_CONFIGURATION_TYPES OR CMAKE_BUILD_TYPE STREQUAL "Release")
        message(STATUS "[PGO] Normal Release build with LTCG")
        target_compile_options(ConvoPeq PRIVATE
            $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:/GL>
        )
        target_link_options(ConvoPeq PRIVATE
            $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:/LTCG>
        )
    endif()
endif()

#------------------------------------------------------------
# プラットフォーム固有設定
#------------------------------------------------------------
if(WIN32)
    # Windows: COM初期化ライブラリ (WASAPI/ASIO等で必要)
    target_link_libraries(ConvoPeq PRIVATE
        ole32 avrt
    )

    # Visual Studio / icx 用設定
    set(CONVOPEQ_ARTEFACTS_ROOT "${CMAKE_BINARY_DIR}/ConvoPeq_artefacts")
    set_target_properties(ConvoPeq PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIG>"
        RUNTIME_OUTPUT_DIRECTORY "${CONVOPEQ_ARTEFACTS_ROOT}"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CONVOPEQ_ARTEFACTS_ROOT}/Debug"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CONVOPEQ_ARTEFACTS_ROOT}/Release"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CONVOPEQ_ARTEFACTS_ROOT}/RelWithDebInfo"
        RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${CONVOPEQ_ARTEFACTS_ROOT}/MinSizeRel"
    )

    # 著作権情報の設定 (Windows リソース)
    set_target_properties(ConvoPeq PROPERTIES
        JUCE_COMPANY_COPYRIGHT "${APP_COPYRIGHT}"
    )

endif()

#------------------------------------------------------------
# MSVC固有設定
#------------------------------------------------------------
if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    target_compile_options(ConvoPeq PRIVATE
        /utf-8      # ソースコードと実行時の文字セットをUTF-8に設定
        /W4         # 警告レベル4 (高)
        # B6: /wd4100 /wd4189 は JUCE/r8brain 対策。自前コードの警告も隠す可能性あり。
        # 将来的に JUCE ライブラリターゲットと自前コードターゲットを分割して分離を検討。
        /wd4100     # C4100: 参照されないパラメーター (JUCE内部の警告を抑制)
        /wd4189     # C4189: ローカル変数が初期化されましたが、参照されていません (r8brain対策)
        /MP1        # マルチプロセッサコンパイル有効化 (1コアに制限してメモリ使用量を最小化)
        /EHsc       # 標準C++例外処理のみ有効化 (SEH無効 - 構造化例外処理は使用しない)
        /Zm400      # C1060緩和: コンパイラ内部ヒープ上限を400%に設定
        /bigobj     # 大規模オブジェクトファイル対応: .objファイルサイズ制限を解放
    )

    target_compile_definitions(ConvoPeq PRIVATE JUCE_DISABLE_ACCESSIBILITY=1)
    target_compile_definitions(ConvoPeq PRIVATE JUCE_WIN_PER_MONITOR_DPI_AWARE=0)

    # グローバルReleaseフラグ: /GL と /arch:AVX2 は含めない（ConvoPeq ターゲットに個別適用済み）
    # /GL → INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE で自動追加
    # /arch:AVX2 → target_compile_options(ConvoPeq PRIVATE /arch:AVX2) で追加
    # ★ work88 (Phase 7): /EHsc を追加 — 欠落すると JUCE が「exceptions 無効」で C1189 エラー
    #   （Debug の CMAKE_CXX_FLAGS_DEBUG には /EHsc があり、Release だけ欠落していた既存バグ）
    # ★ work92 C-8 (big 3-9/3-10): /fp:fast を除去（MSVC 既定の /fp:precise に戻す）。
    #   DSP 数値精度を優先し、MSVC ビルドの AMD 動作を標準 AVX2 + precise で保証する。
    #   （数値回帰は CTest 全テストの期待値で検証 — AC-C8-1）
    set(CMAKE_CXX_FLAGS_RELEASE "/Zm400 /bigobj /O2 /Ob2 /DNDEBUG /Gw /Gy /Zi /utf-8 /EHsc")
    set(CMAKE_C_FLAGS_RELEASE "/Zm400 /bigobj /O2 /DNDEBUG /Gw /Gy /Zi /utf-8 /EHsc")

    # Debugフラグを明示設定（CMakeデフォルトに /utf-8 /bigobj /Zm400 を追加）
    # ランタイムライブラリ (/MDd /MTd) は JUCE の juce_add_gui_app が制御するため設定しない
    set(CMAKE_CXX_FLAGS_DEBUG "/D_DEBUG /bigobj /Zm400 /Ob0 /Od /Zi /RTC1 /utf-8 /EHsc")
    set(CMAKE_C_FLAGS_DEBUG   "/D_DEBUG /bigobj /Zm400 /Ob0 /Od /Zi /RTC1 /utf-8 /EHsc")

    # RelWithDebInfo も Release/Debug と同じ semantic source から /utf-8 を得る。
    # 欠落していた場合、RWDI の compile edge は CMake デフォルト (/Zi /O2 /Ob1 /DNDEBUG)
    # にフォールバックして /utf-8 を失い、UTF-8 (BOM 無し) ソースを CP932 解釈して
    # C4819 + mojibake 構文エラー（例: AtomicAccess.h(55)）となる。
    # (I3-4-H 監査: RWDI 492 CXX edge のうち 9 edge / 7 target が欠落・fixture で再現済み)
    # /EHsc は RWDI にも欠落しているが、本修正の根因 (/utf-8) と切り離すため
    # 別途 provenance audit を経てから適用する (I3-4-H4 契約)。
    set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "/Zi /O2 /Ob1 /DNDEBUG /utf-8")
    set(CMAKE_C_FLAGS_RELWITHDEBINFO   "/Zi /O2 /Ob1 /DNDEBUG /utf-8")
    # MSVCリンカーフラグは target_link_options で設定（他コンパイラに漏洩しない）
    target_link_options(ConvoPeq PRIVATE
        $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:/DEBUG /LTCG /OPT:REF /OPT:ICF /OPT:LBR>
    )

    # AVX2を全コンフィグで有効化
    target_compile_options(ConvoPeq PRIVATE /arch:AVX2)

    # ReleaseビルドでLTCGを有効化
    set_property(TARGET ConvoPeq PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)

#    # ASanフラグが環境変数やデフォルト設定から混入する場合があるため、強力に削除
#    foreach(flag_var
#        CMAKE_CXX_FLAGS CMAKE_CXX_FLAGS_DEBUG CMAKE_CXX_FLAGS_RELEASE
#        CMAKE_C_FLAGS CMAKE_C_FLAGS_DEBUG CMAKE_C_FLAGS_RELEASE)
#        string(REGEX REPLACE "[/-][Ff][Ss]anitize=address" "" ${flag_var} "${${flag_var}}")
#    endforeach()

#    # Visual Studioプロジェクト設定でASanを強制的に無効化
#    set_target_properties(ConvoPeq PROPERTIES
#        VS_GLOBAL_EnableAsan "false"
#    )
    # Debugビルドでインクリメンタルリンクを無効化
    target_link_options(ConvoPeq PRIVATE
        $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Debug>>:/INCREMENTAL:NO>
    )

    # スタティックCRTリンク（DLL依存排除・ASan除外）
    # Debug→/MTd、Release/RelWithDebInfo/MinSizeRel→/MT
    # 注意: /MTd は /fsanitize=address と非互換のため、Debugタスクから ASan を除去すること
    set_property(TARGET ConvoPeq PROPERTY MSVC_RUNTIME_LIBRARY
        "MultiThreaded$<$<CONFIG:Debug>:Debug>")
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    # ============================================================
    # IntelLLVM (icx) 固有設定
    # ============================================================
    target_compile_options(ConvoPeq PRIVATE
        -Wall -Wextra
        -Wno-unused-parameter
        /EHsc
        /utf-8
        -Wno-unknown-argument
    )

    target_compile_definitions(ConvoPeq PRIVATE JUCE_DISABLE_ACCESSIBILITY=1)
    target_compile_definitions(ConvoPeq PRIVATE JUCE_WIN_PER_MONITOR_DPI_AWARE=0)

    # Release 最適化フラグ: Intel 第4世代Core(Haswell, 2013〜)以降に極限最適化
    # /O2: 標準最適化（2026-08-11: /O3 は JUCE 巨大ファイル（juce_gui_basics 等）で
    #   LLVM ERROR: out of memory を引き起こすため /O2 に変更。AVX2 + fp:fast で性能は維持）
    # /QxCORE-AVX2: Haswell以降のAVX2+FMA必須、Intel専用コード生成
    # /fp:fast: 高速浮動小数点（icx デフォルト）。明示的なデノーマル対策により
    #   微小信号の消失リスクを排除しつつ、最高の演算性能を実現。
    # /Qipo: プログラム全体最適化(=LTO, リンク時に -fuse-ld=lld 自動追加)
    # /Gy: 関数レベルリンク
    # /Zi: PDBデバッグ情報
    # 注: /fp:precise + /Qimf-arch-consistency:true は icx 2026.0 でメモリ枯渇
    #     (LLVM ERROR: out of memory) を引き起こすため使用しない。
    #     /Oi /Ot は /O2 指定時のデフォルトと同一のため明示指定不要。
    #     /Qdiag-disable は ICX で非サポート（Intel移行ガイド）。
    #     xilink.exe は icx では非推奨（Intel移行ガイド）。
    # 注: 下記の string(REGEX REPLACE "/GL|-GL") は直後の set() で上書きされるため削除済
    # icx Release: CMake規定の-MDを/MTで上書き（静的CRT+静的MKLリンク）
    # ASan 有効時は動的CRT（/MD）が必要なため、/MT を付与しない。
    target_compile_options(ConvoPeq PRIVATE
        $<$<AND:$<CONFIG:Release>,$<NOT:$<BOOL:${ENABLE_ASAN}>>>:/MT>
    )
    # /Qipo は CMAKE_CXX_FLAGS_RELEASE からは除去し、ConvoPeq ターゲットのみに適用。
    # 注: string(REGEX REPLACE "/GL|-GL") は直後の set() で上書きされるため不要（除去済）
    # ★ work92 C-8 (big 3-9/3-10/R-9): compiler matrix 分離。
    #   (2) icx: /QxCORE-AVX2 を global Release flags から除去し target 固有・
    #       config-gated に移行（旧 :1606-1607 の global 指定 + 旧 :1622 の全 config
    #       無条件指定を廃止 — Debug まで AVX2 要求が漏洩しない）。
    #   /fp:fast は icx の性能上の意図的選択（:1590-1593 コメント: LLVM OOM 回避で
    #   /O2 + fp:fast 維持）として icx Release のみに残置する。
    #   icx の AVX2 codegen は G6 実測（PLAN v3 §5-0）で AVX2 サブセット内を確認済みだが
    #   全コードパスの保証ではないため、icx バイナリの AMD 実行は「unsupported（公式
    #   サポート対象外）」と README/ビルドドキュメントに明記すること（実行可否は断定しない）。
    set(CMAKE_CXX_FLAGS_RELEASE "/O2 /DNDEBUG /fp:fast /Gy /Zi /utf-8 /EHsc")
    set(CMAKE_C_FLAGS_RELEASE "/O2 /DNDEBUG /fp:fast /Gy /Zi /utf-8 /EHsc")
    # ConvoPeq ターゲットのみ LTCG(/Qipo) を有効化
    # ASan 有効時は Qipo を無効化（ASan と LTO は非互換）
    target_compile_options(ConvoPeq PRIVATE
        $<$<AND:$<CONFIG:Release>,$<NOT:$<BOOL:${ENABLE_ASAN}>>>:/Qipo>
    )

    # icx リンカーフラグ: /Qipo はリンク時に自動で -fuse-ld=lld を追加
    # /DEBUG, /OPT:REF, /OPT:ICF は target_link_options で設定（MSVCに漏洩しない）
    # ASan 有効時は Qipo 無効
    target_link_options(ConvoPeq PRIVATE
        $<$<AND:$<CXX_COMPILER_ID:IntelLLVM>,$<CONFIG:Release>,$<NOT:$<BOOL:${ENABLE_ASAN}>>>:/DEBUG /Qipo>
    )

    # ★ work92 C-8: /QxCORE-AVX2 は config-gated・CXX のみ（旧「全コンフィグで有効化」を廃止）。
    #   AVX2 は JUCE の SIMD レジスタ保持契約（vzeroupper 自動挿入）とあわせて
    #   Release の DSP 性能 path のみで要求する。Debug は baseline ISA でビルドし、
    #   デバッガ互換性と AVX2 非対応環境での検証可能性を確保する。
    target_compile_options(ConvoPeq PRIVATE
        $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:/QxCORE-AVX2>
    )

    # icx -mvzeroupper: AVX→legacy SSE 境界に vzeroupper を自動挿入
    # CXX 翻訳単位のみに限定（Cコンパイラには不要）
    target_compile_options(ConvoPeq PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-mvzeroupper>
    )

    # JUCE の NOMINMAX 再定義警告・未使用コマンドライン引数警告を抑制
    target_compile_options(ConvoPeq PRIVATE
        -Wno-unused-command-line-argument
        -Wno-macro-redefined
    )

    # icx では /Qipo でIPOを明示指定するため、INTERPROCEDURAL_OPTIMIZATION は不要
    # （CMakeのINTERPROCEDURAL_OPTIMIZATIONはMSVCで/GLを追加するが、icxでは警告になるため）

    # icx の Debug フラグは MSVC と同一形式で動作
    # /Od(最適化無効), /Zi(PDB) は CMake デフォルトで設定されるため特別な分岐不要

    # B2: icx Debug にも明示的に /MT を指定（デフォルトと同一だが明示性向上）
    # ASan 有効時は動的CRT（/MDd）が必要なため、/MT を付与しない。
    target_compile_options(ConvoPeq PRIVATE
        $<$<AND:$<CONFIG:Debug>,$<NOT:$<BOOL:${ENABLE_ASAN}>>>:/MT>
    )
    # icx + MSVC Runtime Library ハンドリング
    # icx は MSVC の MSVC_RUNTIME_LIBRARY プロパティを完全には認識しないため、
    # 明示的に linker ライブラリを追加する
    # /MT コンパイル → リンク時に libcmtd.lib (Debug) / libcmt.lib (Release) が必要
    if(ENABLE_ASAN)
        target_link_libraries(ConvoPeq PRIVATE
            $<$<CONFIG:Debug>:msvcrtd>
            $<$<CONFIG:Release>:msvcrt>
            $<$<CONFIG:RelWithDebInfo>:msvcrtd>
        )
    else()
        target_link_libraries(ConvoPeq PRIVATE
            $<$<CONFIG:Debug>:libcmtd>
            $<$<CONFIG:Release>:libcmt>
            $<$<CONFIG:RelWithDebInfo>:libcmt>
        )
    endif()
    # icx Windows のデフォルトは /MT（静的CRTリンク）で追加設定不要
    # Intel公式ドキュメント(2025.2)で Default=/MT を確認済
endif()

#------------------------------------------------------------
# AddressSanitizer (ASan) オプション（ターゲット定義後でなければならない）
#------------------------------------------------------------
# 重要: MSVC ASan は動的CRT（/MDd）との組み合わせでのみ機能する。
# 静的CRT（/MTd）は LNK2038 エラーを引き起こす。
# 従って ENABLE_ASAN=ON 時は CRT を DLL リンクに切り替える。
option(ENABLE_ASAN "Enable AddressSanitizer (Debug only)" OFF)
if(ENABLE_ASAN)
    # ASan と PGO は同時有効化不可
    if(CONVOPEQ_PGO_INSTRUMENT OR CONVOPEQ_PGO_USE)
        message(FATAL_ERROR "ENABLE_ASAN cannot be combined with PGO. "
                            "Disable PGO before enabling ASan.")
    endif()

    # ASan 時は LTCG / IPO / Qipo を無効化
    set_property(TARGET ConvoPeq PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
    set_property(TARGET ConvoPeq PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE FALSE)
    set_property(TARGET ConvoPeq PROPERTY INTERPROCEDURAL_OPTIMIZATION_DEBUG FALSE)
    # ASan 時は /RTC1 を除去（/RTC1 と ASan は非互換）
    # /RTC1- は MSVC cl では /RTC1 として解釈されるため、Debug 構成の
    # CMAKE_CXX_FLAGS_DEBUG 由来の /RTC1 のみ除去対象とする
    # （RelWithDebInfo は /O2 のため /RTC1 と共存不能、/RTC1 自体を持たない）。
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(ConvoPeq PRIVATE $<$<CONFIG:Debug>:/RTC1-> /fsanitize=address)
        target_link_options(ConvoPeq PRIVATE /fsanitize=address)
        # MSVC ASan requires dynamic CRT (/MDd) — override static CRT
        set_property(TARGET ConvoPeq PROPERTY MSVC_RUNTIME_LIBRARY
            "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(ConvoPeq PRIVATE -fsanitize=address)
        target_link_options(ConvoPeq PRIVATE -fsanitize=address)
        # icx でも動的 CRT に切り替え（ENABLE_ASAN 時のみ）
        # 注意: 通常時は静的CRT（/MT）のまま。ASan は動的CRT（/MD）が必須。
        # 既存の target_compile_options に /MT が残っていないことを確認すること。
        # set_property だけでは不十分で、compile_options 側の /MT が優先される場合がある。
        set_property(TARGET ConvoPeq PROPERTY MSVC_RUNTIME_LIBRARY
            "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
    endif()

    # B-02 / B-04 / B-05 / B-12 の回帰テストも同じ構成で ASan 化する。
    # RelWithDebInfo を想定。Debug では /RTC1 を外す。
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        foreach(_asanTarget CacheManagerHeaderValidationTests InputInspectionTests TailLayerIntegrityTests)
            if(TARGET ${_asanTarget})
                target_compile_options(${_asanTarget} PRIVATE
                    $<$<CONFIG:Debug>:/RTC1-> /fsanitize=address)
                target_link_options(${_asanTarget} PRIVATE /fsanitize=address)
                # テスト側が「ASan 構成である」ことを判定できるようにする。
                #   ASan は割当を隔離するため、ヒープ増分を予算として読めない。
                target_compile_definitions(${_asanTarget} PRIVATE CONVOPEQ_ASAN_BUILD=1)
                set_property(TARGET ${_asanTarget} PROPERTY MSVC_RUNTIME_LIBRARY
                    "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
            endif()
        endforeach()
    endif()
endif()

#------------------------------------------------------------
# ENABLE_TSAN: ThreadSanitizer (Clang only, MSVC未対応)
#------------------------------------------------------------
option(ENABLE_TSAN "Enable ThreadSanitizer (Clang only)" OFF)

if(ENABLE_TSAN AND ENABLE_ASAN)
    message(FATAL_ERROR "ENABLE_TSAN and ENABLE_ASAN are mutually exclusive."
                        "Enable only one sanitizer at a time.")
endif()

if(ENABLE_TSAN AND MSVC)
    message(FATAL_ERROR "ENABLE_TSAN requires Clang (MSVC not supported)."
                        "Use Clang on Linux/WSL or enable ASan instead.")
endif()

if(ENABLE_TSAN)
    # TSan は動的 CRT が必須（静的 CRT とは非互換）
    set_property(TARGET ConvoPeq PROPERTY MSVC_RUNTIME_LIBRARY
        "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")

    target_compile_options(ConvoPeq PRIVATE -fsanitize=thread)
    target_link_options(ConvoPeq PRIVATE -fsanitize=thread)

    # 診断用: テスト本体も TSan で計装する。ConvoPeq へのフラグは
    # テストターゲットへ伝播しないため、明示的に付ける。
    # Linux (非 MSVC) ではテストに付く /EHsc /utf-8 が clang を壊すため、
    # TSan 診断時に限りコンパイルオプションを空にしてから計装フラグを付ける。
    set(_CONVOPEQ_TSAN_TESTS
        ISRSemanticValidationTests
        ISRRuntimeIdentityTests
        ScopedEpochReaderTests
        ScopedEpochReaderStructuralTests
        MpscBoundedRingTests
    )
    foreach(_tsan_test IN LISTS _CONVOPEQ_TSAN_TESTS)
        if(TARGET ${_tsan_test})
            if(NOT MSVC)
                set_property(TARGET ${_tsan_test} PROPERTY COMPILE_OPTIONS "")
            endif()
            target_compile_options(${_tsan_test} PRIVATE -fsanitize=thread)
            target_link_options(${_tsan_test} PRIVATE -fsanitize=thread)
            if(NOT MSVC)
                if(_tsan_test STREQUAL "ISRSemanticValidationTests")
                    target_compile_definitions(${_tsan_test} PRIVATE CONVOPEQ_TSAN_PORTABILITY=1)
                    target_compile_options(${_tsan_test} PRIVATE
                        -include ${CMAKE_CURRENT_SOURCE_DIR}/src/tests/tsan/WindowsCompatShim.h)
                endif()
                if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
                    # ★ WORK113 (D167 follow-up): 16B DSPHandle atomic の
                    #   is_always_lock_free static_assert を clang/x86-64 で満たす。
                    #   ENABLE_TSAN は直前で COMPILE_OPTIONS を空にするため、ここで付ける。
                    target_compile_options(${_tsan_test} PRIVATE -mcx16)
                    target_link_options(${_tsan_test} PRIVATE -mcx16)
                endif()
            endif()
        endif()
    endforeach()
    unset(_tsan_test)

    # TSan と LTCG/IPO は非互換
    set_property(TARGET ConvoPeq PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
    set_property(TARGET ConvoPeq PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE FALSE)
    set_property(TARGET ConvoPeq PROPERTY INTERPROCEDURAL_OPTIMIZATION_DEBUG FALSE)

    message(STATUS "ENABLE_TSAN=ON: ThreadSanitizer enabled (Clang only)")
endif()

#------------------------------------------------------------
# GCC/Clangコンパイラ設定 (Windows/MSVC環境では未使用だが参考として残す)
#------------------------------------------------------------
# if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
#     target_compile_options(ConvoPeq PRIVATE
#         # 警告
#         -Wall -Wextra -Wpedantic
#
#         # Release最適化
#         $<$<CONFIG:Release>:-O3>            # 最大最適化
#         $<$<CONFIG:Release>:-march=native>  # CPUネイティブ命令
#
#         # Debug情報
#         $<$<CONFIG:Debug>:-g -O0>
#     )
# endif()

#------------------------------------------------------------
# インストール設定（オプション）
#------------------------------------------------------------
install(TARGETS ConvoPeq
    RUNTIME DESTINATION bin
    BUNDLE DESTINATION bin
    RESOURCE DESTINATION bin
)

if(MSVC)
    # PDBファイル（デバッグ情報）のインストール
    # Releaseビルドでもクラッシュ時の解析に役立ちます
    install(FILES $<TARGET_PDB_FILE:ConvoPeq>
        DESTINATION bin
        OPTIONAL
    )
endif()

#------------------------------------------------------------
# RC1109対策: icx+Ninja環境でcmcldeps.exeがRCコンパイラを
# 正しく実行できない問題。Windows SDK インクルードパスを
# CMAKE_RC_FLAGS に明示設定してrc.exeがwindows.hを見つけられるようにする。
# 注: INCLUDE展開ロジックは上部「Windows RC Compiler Fix for Ninja」と重複するが、
# こちらは cmcldeps 無効化とダミーディレクトリ作成が目的であり、
# INCLUDE展開は上部ブロックが Ninja 専用、こちらは全ジェネレータ対応の補完として残す。
#------------------------------------------------------------
if(WIN32 AND CMAKE_GENERATOR MATCHES "Ninja" AND (NOT MSVC OR CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM"))
    # icx+Ninja: cmcldeps による RC 実行を無効化（RC1109回避）
    # IntelLLVM（icx）は MSVC=TRUE となるため、NOT MSVC だけでは不足
    set(CMAKE_NINJA_CMCLDEPS_RC "")

    foreach(config Release Debug RelWithDebInfo MinSizeRel)
        file(MAKE_DIRECTORY
            "${CMAKE_BINARY_DIR}/CMakeFiles/ConvoPeq_rc_lib.dir/${config}/ConvoPeq_artefacts/JuceLibraryCode")
    endforeach()
endif()

#------------------------------------------------------------
# Clang-Tidy Integration (Build-time analysis)
#------------------------------------------------------------
# src/*.cpp のみに clang-tidy を適用（JUCE配下は対象外）
if(CONVOPEQ_ENABLE_CLANG_TIDY AND CLANG_TIDY_EXECUTABLE)
    file(GLOB_RECURSE CONVOPEQ_APP_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
    )

    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        set(CLANG_TIDY_CMD
            "${CLANG_TIDY_EXECUTABLE}"
            "-p=${CMAKE_BINARY_DIR}"
            "--extra-arg-before=--driver-mode=cl"
            "--extra-arg=/EHsc"
            "--extra-arg=-fexceptions"
            "--extra-arg=-D_HAS_EXCEPTIONS=1"
            "--header-filter=.*/src/.*"
        )
    else()
        set(CLANG_TIDY_CMD
            "${CLANG_TIDY_EXECUTABLE}"
            "-p=${CMAKE_BINARY_DIR}"
            "--extra-arg=/EHsc"
            "--extra-arg=-fexceptions"
            "--extra-arg=-D_HAS_EXCEPTIONS=1"
            "--header-filter=.*/src/.*"
        )
    endif()

    set_source_files_properties(${CONVOPEQ_APP_SOURCES}
        PROPERTIES CXX_CLANG_TIDY "${CLANG_TIDY_CMD}"
    )
endif()

# ★ icx/LLVM: 深いテンプレート展開時に OOM (clang frontend signal) が発生する。
#   -j2 でビルド並列度制限 (build.bat) により回避。
if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    set_source_files_properties(src/audioengine/AudioEngine.Snapshot.cpp
        PROPERTIES COMPILE_FLAGS "/O1"
    )
    set_source_files_properties(src/audioengine/AudioEngine.Learning.cpp
        PROPERTIES COMPILE_FLAGS "/O1"
    )
    set_source_files_properties(src/audioengine/AudioEngine.RebuildDispatch.cpp
        PROPERTIES COMPILE_FLAGS "/O1"
    )
    set_source_files_properties(src/audioengine/AudioEngine.Transition.cpp
        PROPERTIES COMPILE_FLAGS "/O1"
    )
    set_source_files_properties(src/MainApplication.cpp
        PROPERTIES COMPILE_FLAGS "/O1"
    )
endif()
# B4: アプリ本体がテストに依存する逆依存を解消。テスト集約ターゲットが存在する場合はそちらに付け替える
# add_dependencies(ConvoPeq GainStagingContractTests EQProcessorMaxGainTests)

#------------------------------------------------------------
# B4 IntegrationTest Harness: real AudioEngine (no GUI)
#------------------------------------------------------------
# B4 残課題 #1: 実 AudioEngine を起動し publish パイプライン
#   (commitRuntimePublication facade → OwnerChannel → IntentQueue → CoordinatorLoop →
#    executePublish → RuntimeStore swap → onPublishCommitted → receipt) を実スレッドで通す
#   統合テスト。GUI (MainApplication/MainWindow) を除外し、AudioEngine 本体ソースを
#   コンパイルするスタンドアロン exe とする。
if(CONVOPEQ_ENABLE_ISR_TESTS)
    set(CONVOPEQ_HARNESS_EXCLUDED_SOURCES
        src/MainApplication.cpp
        src/MainWindow.cpp
    )
    set(CONVOPEQ_HARNESS_SOURCES)
    foreach(_src ${CONVOPEQ_ALL_SOURCES})
        list(FIND CONVOPEQ_HARNESS_EXCLUDED_SOURCES "${_src}" _excluded_idx)
        if(_excluded_idx EQUAL -1)
            list(APPEND CONVOPEQ_HARNESS_SOURCES "${_src}")
        endif()
    endforeach()

    add_executable(AudioEngineHarness
        src/tests/AudioEngineHarness/AudioEngineHarness.cpp
        # U3 (R-107 Stage 3): RT 経路の新規確保プローブ（このターゲットにのみリンクする）
        src/tests/AudioEngineHarness/RtAllocProbe.cpp
        src/tests/AudioEngineHarness/PublishPipelineIntegrationTests.cpp
        src/tests/AudioEngineHarness/SoakPublishIntegrationTests.cpp
        src/tests/AudioEngineHarness/DeferredFlowIntegrationTests.cpp
        src/tests/AudioEngineHarness/DeferredPublishViewStateMachineTests.cpp
        src/tests/AudioEngineHarness/ConvolverStateRoundTripTests.cpp
        # ★ C-08 (2026-12-04): StereoConvolver の部分構築破棄の所有権テスト
        src/tests/AudioEngineHarness/AudioEngineConvolverOwnershipTests.cpp
        # N1 (PR #168) 受け入れ検証: Bypass 切替のオフライン音声分析（CLI 専用）
        src/tests/AudioEngineHarness/N1BypassAudioAnalysis.cpp
        src/tests/AudioEngineHarness/STG8RecoveryObligationTests.cpp
        src/tests/AudioEngineHarness/EngineInstanceCountTests.cpp
        # ★ 段階2: closure evidence の実測化（T1〜T21。--closure-evidence で実行）
        src/tests/AudioEngineHarness/ClosureEvidenceTests.cpp
        # ★ 段階3: retire_latency_report の実測 producer（R3-01〜R3-12。--retire-latency-report で実行）
        src/tests/AudioEngineHarness/RetireLatencyReportTests.cpp
        # ★ 段階4: payload_tier_report の実測 producer（P1〜P10。--payload-tier-evidence で実行）
        src/tests/AudioEngineHarness/PayloadTierEvidenceTests.cpp
    src/tests/AudioEngineHarness/B2DiagSinkTests.cpp
    src/tests/AudioEngineHarness/A2A3aQuarantineTests.cpp
        src/tests/AudioEngineHarness/RtMeasureRingTests.cpp
    src/tests/AudioEngineHarness/V11ReaderReacquireTests.cpp
    src/tests/AudioEngineHarness/V11EngineRetireProtectionTests.cpp
        src/tests/AudioEngineHarness/STG9ReclaimAccountingTests.cpp
        src/tests/AudioEngineHarness/STG11D18CrossfadeTests.cpp
        src/tests/AudioEngineHarness/Phase5Gate3CrossfadeTests.cpp
        src/tests/AudioEngineHarness/STG11EQRetireTests.cpp
        src/tests/STG11D2SnapshotRetireTests.cpp
        src/tests/AudioEngineHarness/STG11D3AffinityFailureTests.cpp
        src/tests/AudioEngineHarness/STG11D4SuccessObservationTests.cpp
        src/tests/AudioEngineHarness/STG11D5MmcssObservationTests.cpp
        src/tests/AudioEngineHarness/STG11D7StateEnumGuardTests.cpp
        src/tests/AudioEngineHarness/STG11D8IRLengthFiniteTests.cpp
        src/tests/AudioEngineHarness/STG11D9TailFiniteTests.cpp
        src/tests/AudioEngineHarness/STG11D10EQEnumGuardTests.cpp
        src/tests/AudioEngineHarness/STG11D11TotalGainFiniteTests.cpp
        src/tests/AudioEngineHarness/STG11D12StateIntegerGuardTests.cpp
        src/tests/AudioEngineHarness/BulkParameterRestoreTests.cpp
        src/tests/AudioEngineHarness/STG11D12NoiseShaperEnumGuardTests.cpp
        src/tests/AudioEngineHarness/IRLoadAdmissionTests.cpp
        # BUG-1: 学習状態 accessor のロック（専用ストレステスト・opt-in）
        src/tests/AudioEngineHarness/NoiseShaperStateRaceTests.cpp
        # B-07: 復元要求と公開値・保存スナップショットの同期（専用テスト・opt-in）
        src/tests/AudioEngineHarness/NoiseShaperRestoreSyncTests.cpp
        # ★ C09S-7 (2026-12-06): rollback 経路の RB テスト。
        #   この TU が convo::c09s7test::* フックの定義を持つ唯一の TU である。
        src/tests/AudioEngineHarness/C09S7RollbackTests.cpp
        src/tests/AudioEngineHarness/Issue328ReceiptOrderTests.cpp
        src/tests/AudioEngineHarness/IdlePublishAttemptHarnessTests.cpp
        src/tests/AudioEngineHarness/RuntimeParameterGuardTests.cpp
        src/tests/AudioEngineHarness/WorldRetirementMeasurementTests.cpp
        src/tests/AudioEngineHarness/T1Measurement.cpp
        src/tests/AudioEngineHarness/T2Measurement.cpp
        src/tests/AudioEngineHarness/T3Measurement.cpp
        src/tests/AudioEngineHarness/T4Measurement.cpp
        src/tests/AudioEngineHarness/OdenomCampaignTests.cpp
        src/tests/AudioEngineHarness/BassBuzzMeasurement.cpp
        src/tests/AudioEngineHarness/P1PolyphaseGainCharacterization.cpp
        ${CONVOPEQ_HARNESS_SOURCES}
    )
    target_compile_features(AudioEngineHarness PRIVATE cxx_std_20)
    target_compile_options(AudioEngineHarness PRIVATE /EHsc /utf-8)
    # ★ AVX2: DSPCoreDouble.cpp の fastTanhV256 が __AVX2__/__FMA__ ガード付きのため必須
    #   （ConvoPeq ターゲットと同一フラグ: MSVC → /arch:AVX2, IntelLLVM → /QxCORE-AVX2）
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(AudioEngineHarness PRIVATE /arch:AVX2)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(AudioEngineHarness PRIVATE /QxCORE-AVX2)
    endif()
    target_compile_definitions(AudioEngineHarness PRIVATE
        CONVOPEQ_STANDALONE_ONLY=1
        CONVOPEQ_UNIT_TESTS=1
        # ★ 段階2: closure evidence のテスト専用 seam（pause hook / open 失敗注入）
        CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS=1
        # ★ WORK113 (2026-11-19): exitReader の interleaving 検証 seam（DQ-W1）を使う。
        #   このマクロは本ターゲット（テスト）だけに定義する。製品ビルドには入らない。
        CONVOPEQ_ENABLE_DRAIN_TEST_FACTORY=1
        # ★ C09S-7 (2026-12-06): rollback の決定論的フックを有効にする。
        #   **このターゲットにだけ**定義する。製品ターゲットは未定義であり、
        #   フックの宣言・呼び出し・定義がすべて消える（RB-31 が検査する）。
        CONVOPEQ_C09S7_ROLLBACK_TEST=1
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        # ★ 2026-11-08: 本ターゲットは ConvoPeq と同じエンジン TU をビルドする。
        #   定義が無いと TUs の間で JUCE_DSP_USE_INTEL_MKL の defined 状態が変わり、
        #   DiagnosticsConfig.h の allocator 選択（mkl vs system）が TU ごとに食い違って
        #   ODR 違反 → aligned_free で AV になる（FrozenRuntimeWorld の破棄経路で実測）。
        #   MKL が無い構成ではリンクできないため、検出時のみ定義する（未定義でも
        #   DiagnosticsConfig.h 側の値判定により全 TU が system allocator で一貫する）。
        $<$<BOOL:${CONVOPEQ_HAS_MKL}>:JUCE_DSP_USE_INTEL_MKL=1>
        CONVOPEQ_ENABLE_CONVOLVER_SPLIT_LIFECYCLE=1
        CONVOPEQ_ENABLE_CONVOLVER_SPLIT_REBUILD=1
        CONVOPEQ_ENABLE_CONVOLVER_SPLIT_LOADER_THREAD=1
        CONVOPEQ_ENABLE_CONVOLVER_SPLIT_MIXED_PHASE=1
        CONVOPEQ_ENABLE_CONVOLVER_SPLIT_RESAMPLE=1
        CONVOPEQ_ENABLE_CONVOLVER_SPLIT_LOAD_PIPELINE=1
        CONVOPEQ_ENABLE_CONVOLVER_SPLIT_RUNTIME=1
        CONVOPEQ_ENABLE_CONVOLVER_SPLIT_STATE_UI=1
        $<$<BOOL:${CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS}>:CONVOPEQ_ENABLE_RUNTIME_DIAGNOSTICS=1>
    $<$<BOOL:${CONVOPEQ_ENABLE_LOAD_CHAIN_DIAGNOSTICS}>:CONVOPEQ_ENABLE_LOAD_CHAIN_DIAGNOSTICS=1>
    $<$<BOOL:${CONVOPEQ_ENABLE_TEST_HOOKS}>:CONVOPEQ_ENABLE_TEST_HOOKS=1>
        $<$<BOOL:${CONVOPEQ_CORRECT_POLYPHASE_GAIN}>:CONVOPEQ_CORRECT_POLYPHASE_GAIN=1>
        JUCE_DONT_DEFINE_MIN_MAX_MACROS=1
        JUCE_APPLICATION_NAME_STRING="${APP_NAME}"
        JUCE_APPLICATION_VERSION_STRING="${PROJECT_VERSION}"
        JUCE_USE_SSE_INTRINSICS=1
        JUCE_USE_SIMD=1
        $<$<PLATFORM_ID:Windows>:
            _UNICODE
            UNICODE
            NOMINMAX
            JUCE_ASIO=1
            _CRT_SECURE_NO_WARNINGS
        >
    )
    target_include_directories(AudioEngineHarness PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/eqprocessor
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
    )
    target_include_directories(AudioEngineHarness SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules")
    if(DEFINED ENV{MKLROOT})
        target_include_directories(AudioEngineHarness SYSTEM PRIVATE "$ENV{MKLROOT}/include")
    endif()
    if(DEFINED ENV{IPPROOT})
        target_include_directories(AudioEngineHarness SYSTEM PRIVATE "$ENV{IPPROOT}/include")
    endif()
    target_link_libraries(AudioEngineHarness PRIVATE
        juce::juce_audio_utils
        juce::juce_audio_devices
        juce::juce_audio_basics
        juce::juce_dsp
        juce::juce_gui_extra
        juce::juce_gui_basics
        juce::juce_core
        r8brain
    )
    # ★ ASan-CMAKE-4 fix: Guard MKL/IPP links — only link when actually found.
    #   CI runners without Intel oneAPI have CONVOPEQ_HAS_MKL=OFF → skip linking gracefully.
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        if(CONVOPEQ_HAS_MKL)
            target_link_libraries(AudioEngineHarness PRIVATE MKL::MKL)
        else()
            message(STATUS "AudioEngineHarness: CONVOPEQ_HAS_MKL=OFF → skipping MKL link (system aligned allocator)")
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(AudioEngineHarness PRIVATE /Qmkl:sequential)
    endif()
    # ★ IPP: ProductionFft::createPlan / NoiseShaperLearner が ippsMalloc_8u・ippsFFT* を参照
    #   （ConvoPeq 本体と同一: 930行 find_package(IPP) → IPP::ippcore IPP::ipps）
    if(IPP_FOUND)
        target_link_libraries(AudioEngineHarness PRIVATE IPP::ippcore IPP::ipps)
    endif()
    # JuceHeader.h 生成順序: ConvoPeq (juce_add_gui_app) が生成するため依存させる
    # ★ 2026-08-XX: AudioEngineHarness はスタンドアロンテスト用途。
    #   ConvoPeq 依存を外すことで、 icx リンカー問題の影響を回避し独立ビルドできる。
    # add_dependencies(AudioEngineHarness ConvoPeq)
    add_test(NAME AudioEngineHarness COMMAND AudioEngineHarness)
    # ★ C09S-7 (2026-12-06): rollback の RB テスト（opt-in。専用プロセスで実行する）。
    #   こちらは必須テストである（RB-22 を含まない）。
    add_test(NAME C09S7Rollback
             COMMAND AudioEngineHarness)
    set_tests_properties(C09S7Rollback PROPERTIES
        ENVIRONMENT "CONVOPEQ_C09S7_ROLLBACK_TEST=1;CONVOPEQ_APPDATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/c09s7-rollback-appdata;CONVOPEQ_SOURCE_ROOT=${CMAKE_CURRENT_SOURCE_DIR}")
    # ★ C09S-7 段階7 (2026-12-07): RB-22 は補助テストとして独立させる。
    #   必須テスト（C09S7Rollback）とは別プロセス・別終了コードで実行し、
    #   失敗しても必須側の合否に影響しない（Owner 判断 §1.4）。
    #   LABELS で必須と補助を区別する（`ctest -L auxiliary` で補助だけを実行できる）。
    add_test(NAME C09S7RollbackAux
             COMMAND AudioEngineHarness)
    set_tests_properties(C09S7RollbackAux PROPERTIES
        ENVIRONMENT "CONVOPEQ_C09S7_ROLLBACK_AUX_TEST=1;CONVOPEQ_APPDATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/c09s7-rollback-aux-appdata;CONVOPEQ_SOURCE_ROOT=${CMAKE_CURRENT_SOURCE_DIR}"
        LABELS "auxiliary;c09s7")
    # Issue #236: bulk parameter restore が rebuild を 1 回に畳み、bulk 外の
    #   setter は従来どおり rebuild することを固定する（既定スイートとは別実行）。
    add_test(NAME BulkParameterRestoreContract COMMAND AudioEngineHarness --bulk-restore-contract)
    set_tests_properties(BulkParameterRestoreContract PROPERTIES TIMEOUT 180)
    # ★ 段階3: retire_latency_report の実測 producer（R3-01〜R3-12）。
    #   エンジンを起動しない軽量テスト。recorder は専用プロセスなので singleton を占有できる。
    add_test(NAME RetireLatencyReport COMMAND AudioEngineHarness --retire-latency-report)
    set_tests_properties(RetireLatencyReport PROPERTIES TIMEOUT 180)
    # ★ 段階4: payload_tier_report の実測 producer（P1〜P10。engine を起動しない軽量テスト）。
    add_test(NAME PayloadTierEvidence COMMAND AudioEngineHarness --payload-tier-evidence)
    set_tests_properties(PayloadTierEvidence PROPERTIES TIMEOUT 180)
    # V-08: structural checks must inspect THIS worktree, explicitly.
    set_tests_properties(AudioEngineHarness PROPERTIES ENVIRONMENT "CONVOPEQ_SOURCE_ROOT=${CMAKE_CURRENT_SOURCE_DIR}")

    #------------------------------------------------------------
    # work113 C1（R15-2 + R17-2 + R18-1）: PolyphaseGainFidelityTests
    #   Phase 0 REF-FIDELITY 基盤（test-only・40 番目 target）。
    #   production CustomInputOversampler.cpp を同一 target・同一 compile option で
    #   compile し（R17-3 同一 BUILD-ID 契約）、Shadow 独立 reference model と
    #   bitwise 比較する。production 側 flag token は Phase 1 まで
    #   一切定義しない（R15-2 — 本ブロックにも token を書かない）。
    #------------------------------------------------------------
    add_executable(PolyphaseGainFidelityTests
        src/tests/AudioEngineHarness/PolyphaseGainFidelityTests.cpp
        src/CustomInputOversampler.cpp
    )
    target_compile_features(PolyphaseGainFidelityTests PRIVATE cxx_std_20)
    target_compile_options(PolyphaseGainFidelityTests PRIVATE /EHsc /utf-8)
    # ★ AudioEngineHarness と同一フラグ（R17-3: 同一 compiler configuration を保証）
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(PolyphaseGainFidelityTests PRIVATE /arch:AVX2)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(PolyphaseGainFidelityTests PRIVATE /QxCORE-AVX2)
    endif()
    target_compile_definitions(PolyphaseGainFidelityTests PRIVATE
        $<$<BOOL:${CONVOPEQ_CORRECT_POLYPHASE_GAIN}>:CONVOPEQ_CORRECT_POLYPHASE_GAIN=1>
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_DONT_DEFINE_MIN_MAX_MACROS=1
        JUCE_APPLICATION_NAME_STRING="${APP_NAME}"
        JUCE_APPLICATION_VERSION_STRING="${PROJECT_VERSION}"
        JUCE_USE_SSE_INTRINSICS=1
        JUCE_USE_SIMD=1
        $<$<PLATFORM_ID:Windows>:
            _UNICODE
            UNICODE
            NOMINMAX
            _CRT_SECURE_NO_WARNINGS
        >
    )
    target_include_directories(PolyphaseGainFidelityTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
    )
    target_include_directories(PolyphaseGainFidelityTests SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules")
    target_link_libraries(PolyphaseGainFidelityTests PRIVATE
        juce::juce_audio_basics
        juce::juce_dsp
        juce::juce_gui_basics
        juce::juce_core
    )
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        if(CONVOPEQ_HAS_MKL)
            target_link_libraries(PolyphaseGainFidelityTests PRIVATE MKL::MKL)
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(PolyphaseGainFidelityTests PRIVATE /Qmkl:sequential)
    endif()
    if(IPP_FOUND)
        target_link_libraries(PolyphaseGainFidelityTests PRIVATE IPP::ippcore IPP::ipps)
    endif()
    # JuceHeader.h 生成順序: ConvoPeq (juce_add_gui_app) が生成するため依存させる
    add_dependencies(PolyphaseGainFidelityTests ConvoPeq)
    add_test(NAME PolyphaseGainFidelityTests COMMAND PolyphaseGainFidelityTests)

    # ★ RES2-01: test-only numeric metrics for OFF/ON comparison (no thresholds).
    add_executable(PolyphaseGainMetrics
        src/tests/PolyphaseGainMetrics.cpp
        src/CustomInputOversampler.cpp
    )
    target_compile_features(PolyphaseGainMetrics PRIVATE cxx_std_20)
    target_compile_options(PolyphaseGainMetrics PRIVATE /EHsc /utf-8)
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(PolyphaseGainMetrics PRIVATE /arch:AVX2)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(PolyphaseGainMetrics PRIVATE /QxCORE-AVX2)
    endif()
    target_compile_definitions(PolyphaseGainMetrics PRIVATE
        $<$<BOOL:${CONVOPEQ_CORRECT_POLYPHASE_GAIN}>:CONVOPEQ_CORRECT_POLYPHASE_GAIN=1>
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_DONT_DEFINE_MIN_MAX_MACROS=1
        JUCE_APPLICATION_NAME_STRING="${APP_NAME}"
        JUCE_APPLICATION_VERSION_STRING="${PROJECT_VERSION}"
        JUCE_USE_SSE_INTRINSICS=1
        JUCE_USE_SIMD=1
        $<$<PLATFORM_ID:Windows>:
            _UNICODE
            UNICODE
            NOMINMAX
            _CRT_SECURE_NO_WARNINGS
        >
    )
    target_include_directories(PolyphaseGainMetrics PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_BINARY_DIR}/ConvoPeq_artefacts/JuceLibraryCode
    )
    target_include_directories(PolyphaseGainMetrics SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/JUCE/modules")
    target_link_libraries(PolyphaseGainMetrics PRIVATE
        juce::juce_audio_basics
        juce::juce_dsp
        juce::juce_gui_basics
        juce::juce_core
    )
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        if(CONVOPEQ_HAS_MKL)
            target_link_libraries(PolyphaseGainMetrics PRIVATE MKL::MKL)
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(PolyphaseGainMetrics PRIVATE /Qmkl:sequential)
    endif()
    if(IPP_FOUND)
        target_link_libraries(PolyphaseGainMetrics PRIVATE IPP::ippcore IPP::ipps)
    endif()
    add_dependencies(PolyphaseGainMetrics ConvoPeq)
    add_test(NAME PolyphaseGainMetrics COMMAND PolyphaseGainMetrics)

    # ★ v6.6: 退役遅延の per-entry 計測（リング・TLS・reset・出力）の単体検証。
    add_executable(RetirePerEntryRecorderTests
        src/tests/RetirePerEntryRecorderTests.cpp
        src/audioengine/RetirePerEntryDump.cpp
    )
    target_include_directories(RetirePerEntryRecorderTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
    )
    target_compile_features(RetirePerEntryRecorderTests PRIVATE cxx_std_20)
    target_compile_options(RetirePerEntryRecorderTests PRIVATE /EHsc /utf-8)
    # テスト専用の継ぎ目（製品ビルドには存在しない）。
    target_compile_definitions(RetirePerEntryRecorderTests PRIVATE CONVOPEQ_PER_ENTRY_TEST_SEAMS=1)
    add_test(NAME RetirePerEntryRecorderTests COMMAND RetirePerEntryRecorderTests)

    # ★ v6.6: publishEpoch の戻り値契約と並行 publisher の記録（EpochDomain を直接使う）。
    add_executable(RetirePerEntryPublishEpochTests
        src/tests/RetirePerEntryPublishEpochTests.cpp
        src/audioengine/RetirePerEntryDump.cpp
    )
    target_include_directories(RetirePerEntryPublishEpochTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_compile_features(RetirePerEntryPublishEpochTests PRIVATE cxx_std_20)
    target_compile_options(RetirePerEntryPublishEpochTests PRIVATE /EHsc /utf-8)
    # テスト専用の継ぎ目（製品ビルドには存在しない）。
    target_compile_definitions(RetirePerEntryPublishEpochTests PRIVATE CONVOPEQ_PER_ENTRY_TEST_SEAMS=1)
    add_test(NAME RetirePerEntryPublishEpochTests COMMAND RetirePerEntryPublishEpochTests)

    # ★ RES2-07: test-only overhead measurement of the U5 instrument (env-selected mode).
    add_executable(RtMeasureOverheadTests
        src/tests/RtMeasureOverheadTests.cpp
    )
    target_include_directories(RtMeasureOverheadTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/audioengine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    )
    target_compile_features(RtMeasureOverheadTests PRIVATE cxx_std_20)
    add_test(NAME RtMeasureOverheadTests COMMAND RtMeasureOverheadTests)
endif()

#------------------------------------------------------------
# ENABLE_ASAN: テスト/ハーネス ターゲットにも ASan を適用
#   ConvoPeq 本体は既存の ENABLE_ASAN ブロックで処理済み（動的 CRT /MDd に切替）。
#   テスト/ハーネスは CMake デフォルトの動的 CRT（/MDd）のため /fsanitize=address
#   をそのまま付加できる。/RTC1 は ASan と非互換のため除去する。
#------------------------------------------------------------
if(ENABLE_ASAN)
    set(CONVOPEQ_ASAN_TEST_TARGETS
        ISRRuntimeIdentityTests RuntimePublicationCoordinatorTests
        ISRSemanticValidationTests RetireGraceSemanticsTests
        OwnerChannelTests NormalRetireDSPHandleCompareTests
        RuntimeSemanticSchemaValidationTests ObservePathSingleSourceTests
        OverlapAuthoritySingularTests ShadowCompareContractTests
        CrossfadeExecutorLocalContractTests RuntimeWorldAuthorityProjectionTests
        PartialPublicationRejectTests RebuildAdmissionRegressionTests
        BuildInputSemanticContractTests DeferredDeletionQueueReclaimTests
        MpscBoundedRingTests DSPHandleTableTests
        PriorityIntegrationTests GainStagingContractTests EQProcessorMaxGainTests
        EQAnalysisUnitTests FFTBackendTests EQBoundExcessBenchmark
        AudioEngineHarness ISRSoakTests
        ShutdownRetireIntentDrainTests StuckReaderFallbackDrainTests
        STG10ReaderQuarantineTests
        ScopedEpochReaderTests
        ScopedEpochReaderStructuralTests
        STG11EQRetireTests
        STG11D2SnapshotRetireTests
        TerminalTelemetryContractTests
        ReaderTagTableTests
        ReaderMeasureRegistryTests
        ReaderTagEntryTests
        # ★ C-43: these four were the only test targets missing from the ASan list.
        AdmissionPackedStateTests
        DrainContractTests
        LoaderCurrencyContractTests
        invariant_INV3_INV5Tests)
    foreach(tgt IN LISTS CONVOPEQ_ASAN_TEST_TARGETS)
        if(TARGET ${tgt})
            if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
                # /RTC1- は MSVC cl では /RTC1 として解釈される（D8016）。Debug 構成の
                # CMAKE_CXX_FLAGS_DEBUG 由来の /RTC1 のみ除去対象とする。
                # /utf-8: コメントの日本語が Shift-JIS 誤解釈でパース崩れを起こすため
                # （RelWithDebInfo の CMAKE_CXX_FLAGS には /utf-8 が無い）。
                target_compile_options(${tgt} PRIVATE $<$<CONFIG:Debug>:/RTC1-> /utf-8 /fsanitize=address)
                target_link_options(${tgt} PRIVATE /fsanitize=address)
                # MSVC ASan は CRT と一致したランタイム DLL を要求する:
                #   /MDd (Debug)          -> clang_rt.asan_dbg_dynamic-*.dll
                #   /MD  (RelWithDebInfo) -> clang_rt.asan_dynamic-*.dll
                # 展開は release 版 DLL で統一しているため、ASan 実行は RelWithDebInfo
                # (/MD) を標準とする。Debug をビルドする場合も CRT を一致させる。
                set_property(TARGET ${tgt} PROPERTY MSVC_RUNTIME_LIBRARY_DEBUG "MultiThreadedDebugDLL")
                set_property(TARGET ${tgt} PROPERTY MSVC_RUNTIME_LIBRARY_RELWITHDEBINFO "MultiThreadedDLL")
                set_property(TARGET ${tgt} PROPERTY MSVC_RUNTIME_LIBRARY_RELEASE "MultiThreadedDLL")
            elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
                target_compile_options(${tgt} PRIVATE -fsanitize=address)
                target_link_options(${tgt} PRIVATE -fsanitize=address)
            endif()
        endif()
    endforeach()
endif()
