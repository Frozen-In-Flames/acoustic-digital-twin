#include "PluginEditor.h"
#include "PluginProcessor.h"
AcousticTwinEditor::AcousticTwinEditor(AcousticTwinProcessor& p)
  :AudioProcessorEditor(&p),processor_(p){
  for(auto* s:{&wet_,&threshold_}){
    s->setSliderStyle(juce::Slider::LinearHorizontal);
    s->setTextBoxStyle(juce::Slider::TextBoxRight,false,60,20);
    addAndMakeVisible(*s);
  }
  calibration_.setButtonText("Calibration Mode");
  addAndMakeVisible(calibration_);
  wetAttach_=std::make_unique<SliderAttachment>(processor_.apvts,"wet",wet_);
  thresholdAttach_=std::make_unique<SliderAttachment>(processor_.apvts,"confidence_threshold",threshold_);
  calibrationAttach_=std::make_unique<ButtonAttachment>(processor_.apvts,"calibration_mode",calibration_);
  setSize(420,180);
}
void AcousticTwinEditor::paint(juce::Graphics& g){
  g.fillAll(juce::Colours::darkgrey);
  g.setColour(juce::Colours::white);
  g.setFont(16.f);
  g.drawText("Acoustic Digital Twin",getLocalBounds().removeFromTop(30),juce::Justification::centred);
  g.setFont(12.f);
  g.drawText("Wet",10,40,80,20,juce::Justification::left);
  g.drawText("Confidence threshold",10,80,160,20,juce::Justification::left);
}
void AcousticTwinEditor::resized(){
  wet_.setBounds(90,40,getWidth()-100,24);
  threshold_.setBounds(170,80,getWidth()-180,24);
  calibration_.setBounds(10,120,200,24);
}
