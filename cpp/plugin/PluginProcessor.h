#pragma once
// Plugin skeleton wrapping HybridEngine. DAW load and audible behaviour
// are UNVERIFIED until tested in a host; see README-cpp.md license
// boundary (JUCE is AGPLv3/commercial dual-licensed; core is Apache-2.0).
#include <juce_audio_utils/juce_audio_utils.h>
#include "acoustic_twin/engine.hpp"
class AcousticTwinProcessor : public juce::AudioProcessor {
 public:
  AcousticTwinProcessor();
  void prepareToPlay(double sampleRate,int samplesPerBlock) override;
  void releaseResources() override {}
  void processBlock(juce::AudioBuffer<float>&,juce::MidiBuffer&) override;
  juce::AudioProcessorEditor* createEditor() override;
  bool hasEditor() const override {return true;}
  const juce::String getName() const override {return "Acoustic Digital Twin";}
  bool acceptsMidi() const override {return false;}
  bool producesMidi() const override {return false;}
  double getTailLengthSeconds() const override {return 4.0;}
  int getNumPrograms() override {return 1;}
  int getCurrentProgram() override {return 0;}
  void setCurrentProgram(int) override {}
  const juce::String getProgramName(int) override {return {};}
  void changeProgramName(int,const juce::String&) override {}
  void getStateInformation(juce::MemoryBlock&) override;
  void setStateInformation(const void*,int) override;
  juce::AudioProcessorValueTreeState apvts;
 private:
  acoustic_twin::HybridEngine engine_;
  acoustic_twin::AcousticModel model_;
  void publishFromParams();
  JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(AcousticTwinProcessor)
};
