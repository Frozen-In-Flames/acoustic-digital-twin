#pragma once
#include <juce_audio_utils/juce_audio_utils.h>
class AcousticTwinProcessor;
class AcousticTwinEditor : public juce::AudioProcessorEditor {
 public:
  explicit AcousticTwinEditor(AcousticTwinProcessor&);
  void paint(juce::Graphics&) override;
  void resized() override;
 private:
  AcousticTwinProcessor& processor_;
  juce::Slider wet_,threshold_;
  juce::ToggleButton calibration_;
  using SliderAttachment=juce::AudioProcessorValueTreeState::SliderAttachment;
  using ButtonAttachment=juce::AudioProcessorValueTreeState::ButtonAttachment;
  std::unique_ptr<SliderAttachment> wetAttach_,thresholdAttach_;
  std::unique_ptr<ButtonAttachment> calibrationAttach_;
  JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(AcousticTwinEditor)
};
