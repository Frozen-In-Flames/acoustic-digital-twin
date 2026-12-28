#include "PluginProcessor.h"
#include "PluginEditor.h"
namespace {
juce::AudioProcessorValueTreeState::ParameterLayout makeLayout(){
  using namespace juce;
  AudioProcessorValueTreeState::ParameterLayout layout;
  auto add=[&](const char* id,const char* name,float lo,float hi,float def){
    layout.add(std::make_unique<AudioParameterFloat>(ParameterID{id,1},name,NormalisableRange<float>(lo,hi),def));};
  add("wet","Wet",0.f,1.f,0.25f);
  add("confidence_threshold","Confidence Threshold",0.f,1.f,0.35f);
  add("source_x","Source X",-10.f,10.f,0.f);
  add("source_y","Source Y",0.f,5.f,1.5f);
  add("source_z","Source Z",-10.f,10.f,-2.f);
  add("listener_x","Listener X",-10.f,10.f,0.f);
  add("listener_y","Listener Y",0.f,5.f,1.6f);
  add("listener_z","Listener Z",-10.f,10.f,0.f);
  layout.add(std::make_unique<juce::AudioParameterBool>(
      juce::ParameterID{"calibration_mode",1},"Calibration Mode",false));
  return layout;
}
}
AcousticTwinProcessor::AcousticTwinProcessor()
  :AudioProcessor(BusesProperties().withInput("Input",juce::AudioChannelSet::stereo(),true)
                                   .withOutput("Output",juce::AudioChannelSet::stereo(),true)),
   apvts(*this,nullptr,"PARAMETERS",makeLayout()){
  model_.insufficient_data=false; model_.confidence=0.9f;
}
void AcousticTwinProcessor::prepareToPlay(double sampleRate,int samplesPerBlock){
  engine_.prepare(sampleRate,samplesPerBlock);
  publishFromParams();
}
void AcousticTwinProcessor::publishFromParams(){
  auto get=[&](const char* id){return apvts.getRawParameterValue(id)->load();};
  model_.wet_mix=get("wet");
  model_.source={get("source_x"),get("source_y"),get("source_z")};
  model_.listener={get("listener_x"),get("listener_y"),get("listener_z")};
  engine_.set_confidence_threshold(get("confidence_threshold"));
  // Calibration mode: estimator/worker wiring is a later integration step;
  // the flag currently only marks intent and does not alter audio.
  engine_.publish_model(model_);
}
void AcousticTwinProcessor::processBlock(juce::AudioBuffer<float>& buffer,juce::MidiBuffer&){
  juce::ScopedNoDenormals noDenormals;
  publishFromParams(); // cheap: double-buffered publish, no allocation
  int channels=juce::jmin(2,buffer.getNumChannels());
  engine_.process(buffer.getReadPointer(0),
                  channels>1?buffer.getReadPointer(1):nullptr,
                  buffer.getWritePointer(0),
                  channels>1?buffer.getWritePointer(1):nullptr,
                  buffer.getNumSamples(),channels);
}
juce::AudioProcessorEditor* AcousticTwinProcessor::createEditor(){
  return new AcousticTwinEditor(*this);
}
void AcousticTwinProcessor::getStateInformation(juce::MemoryBlock& dest){
  if(auto xml=apvts.copyState().createXml())copyXmlToBinary(*xml,dest);
}
void AcousticTwinProcessor::setStateInformation(const void* data,int size){
  if(auto xml=getXmlFromBinary(data,size))
    apvts.replaceState(juce::ValueTree::fromXml(*xml));
}
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter(){
  return new AcousticTwinProcessor();
}
