cmake_minimum_required(VERSION 3.22)
project(acoustic_twin VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(ACOUSTIC_TWIN_WITH_ONNX "Compile ONNX backend skeleton" OFF)
option(ACOUSTIC_TWIN_BUILD_PLUGIN "Build JUCE plugin (AGPLv3/commercial JUCE; OFF by default)" OFF)
option(ACOUSTIC_TWIN_BUILD_TESTS "Build tests" ON)

# Core: Apache-2.0, no external dependencies, no runtime downloads.
add_library(acoustic_twin_core STATIC
  src/engine.cpp src/estimator.cpp src/wav.cpp src/model_json.cpp src/inference.cpp)
target_include_directories(acoustic_twin_core PUBLIC include)
if(MSVC)
  target_compile_options(acoustic_twin_core PRIVATE /W4)
else()
  target_compile_options(acoustic_twin_core PRIVATE -Wall -Wextra)
endif()
find_package(Threads REQUIRED)
target_link_libraries(acoustic_twin_core PUBLIC Threads::Threads)
if(ACOUSTIC_TWIN_WITH_ONNX)
  target_compile_definitions(acoustic_twin_core PRIVATE ACOUSTIC_TWIN_WITH_ONNX)
endif()

add_executable(acoustic-twin tools/main.cpp)
target_link_libraries(acoustic-twin PRIVATE acoustic_twin_core)

if(ACOUSTIC_TWIN_BUILD_TESTS)
  enable_testing()
  add_executable(acoustic_twin_tests tests/test_main.cpp)
  target_link_libraries(acoustic_twin_tests PRIVATE acoustic_twin_core)
  add_test(NAME core_tests COMMAND acoustic_twin_tests)
  add_executable(acoustic_twin_alloc_test tests/test_alloc.cpp)
  target_link_libraries(acoustic_twin_alloc_test PRIVATE acoustic_twin_core)
  add_test(NAME alloc_test COMMAND acoustic_twin_alloc_test)
  add_test(NAME cli_smoke COMMAND sh -c
    "$<TARGET_FILE:acoustic-twin> sweep /tmp/at_sweep.wav --seconds 1 && \
     $<TARGET_FILE:acoustic-twin> analyze /tmp/at_sweep.wav --out /tmp/at_model.json && \
     $<TARGET_FILE:acoustic-twin> render /tmp/at_sweep.wav /tmp/at_model.json /tmp/at_render.wav && \
     $<TARGET_FILE:acoustic-twin> bench")
endif()

# Plugin: OFF by default. JUCE 8.0.15 via FetchContent (same pattern as
# frozen-in-flames-plugin). JUCE is AGPLv3/commercial dual-licensed; the
# plugin target inherits that choice, the core above does not.
if(ACOUSTIC_TWIN_BUILD_PLUGIN)
  include(FetchContent)
  FetchContent_Declare(juce
    GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
    GIT_TAG        8.0.15
    GIT_SHALLOW    TRUE)
  FetchContent_MakeAvailable(juce)
  set(AT_FORMATS VST3 Standalone)
  if(APPLE)
    list(APPEND AT_FORMATS AU)
  endif()
  juce_add_plugin(AcousticTwinPlugin
    COMPANY_NAME "Frozen In Flames"
    BUNDLE_ID com.frozeninflames.acoustictwin
    PLUGIN_MANUFACTURER_CODE FrIF
    PLUGIN_CODE AcTw
    FORMATS ${AT_FORMATS}
    PRODUCT_NAME "Acoustic Digital Twin"
    DESCRIPTION "Acoustic digital twin: estimated early reflections and late tail."
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    COPY_PLUGIN_AFTER_BUILD FALSE
    VST3_CATEGORIES Fx Reverb
    AU_MAIN_TYPE kAudioUnitType_Effect)
  juce_generate_juce_header(AcousticTwinPlugin)
  target_sources(AcousticTwinPlugin PRIVATE
    plugin/PluginProcessor.cpp plugin/PluginEditor.cpp
    plugin/PluginProcessor.h plugin/PluginEditor.h)
  target_include_directories(AcousticTwinPlugin PRIVATE plugin)
  target_compile_definitions(AcousticTwinPlugin PUBLIC
    JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0
    JUCE_DISPLAY_SPLASH_SCREEN=0)
  target_link_libraries(AcousticTwinPlugin PRIVATE
    acoustic_twin_core
    juce::juce_audio_utils
    juce::juce_recommended_config_flags
    juce::juce_recommended_warning_flags)
endif()
