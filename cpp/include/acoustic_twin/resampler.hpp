#pragma once
// Capture-path resampler to the internal 48 kHz analysis rate.
// Honest scope: linear interpolation with a one-pole low-pass pre-filter
// when downsampling. This is NOT a polyphase anti-aliasing resampler;
// alias suppression is modest (single pole). It is used only for analysis
// capture, never in the render path. Replace with polyphase if capture
// fidelity becomes load-bearing.
#include <algorithm>
#include <cmath>
#include <vector>
namespace acoustic_twin {
class CaptureResampler {
 public:
  void prepare(double in_rate,double out_rate=48000.0){
    ratio_=in_rate/out_rate;
    double fc=std::min(in_rate,out_rate)*0.45;
    lp_a_=float(1.0-std::exp(-2*3.141592653589793*fc/in_rate));
    if(in_rate<=out_rate)lp_a_=1.f; // no pre-filter needed upsampling
    lp_state_=0; phase_=0; prev_=0; first_=true;
  }
  std::vector<float> process(const float* in,size_t n){ // analysis path, allocates
    std::vector<float> out; if(n==0)return out;
    out.reserve(size_t(n/ratio_)+2);
    for(size_t i=0;i<n;i++){
      lp_state_+=lp_a_*(in[i]-lp_state_);
      float cur=lp_state_;
      if(first_){prev_=cur;first_=false;continue;}
      while(phase_<1.0){ out.push_back(prev_+float(phase_)*(cur-prev_)); phase_+=ratio_; }
      phase_-=1.0; prev_=cur;
    }
    return out;
  }
 private:
  double ratio_=1,phase_=0; float lp_a_=1,lp_state_=0,prev_=0; bool first_=true;
};
} // namespace acoustic_twin
