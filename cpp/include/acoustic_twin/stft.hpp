#pragma once
// 1024-point STFT, 50% overlap (hop 512), periodic Hann window.
// Analysis path: may allocate in prepare; process_frame does not allocate
// after prepare. Band energies cover octave bands centred 125 Hz..8 kHz.
#include <array>
#include <cmath>
#include <complex>
#include <vector>
#include <algorithm>
#include "acoustic_twin/fft.hpp"
namespace acoustic_twin {
inline constexpr int kStftSize=1024, kStftHop=512, kStftBins=kStftSize/2+1;
inline constexpr std::array<float,7> kStftBandCentresHz{125.f,250.f,500.f,1000.f,2000.f,4000.f,8000.f};
struct StftFrame {
  std::array<float,kStftBins> magnitude{};
  std::array<float,kStftBins> phase{};
  std::array<float,7> band_energy{}; // linear power per octave band
  uint64_t index=0;
};
class Stft {
 public:
  void prepare(double sample_rate){
    sr_=sample_rate; window_.resize(kStftSize);
    const double pi=3.14159265358979323846;
    for(int i=0;i<kStftSize;i++)window_[i]=float(0.5-0.5*std::cos(2*pi*i/kStftSize)); // periodic Hann
    buf_.assign(kStftSize,0.f); spec_.assign(kStftSize,{}); frame_index_=0;
  }
  // Analyse one 1024-sample frame (already window-aligned by caller).
  const StftFrame& process_frame(const float* frame){
    for(int i=0;i<kStftSize;i++)spec_[i]={frame[i]*window_[i],0.f};
    fft(spec_);
    for(int k=0;k<kStftBins;k++){frame_.magnitude[k]=std::abs(spec_[k]);frame_.phase[k]=std::arg(spec_[k]);}
    frame_.band_energy.fill(0.f);
    for(int k=1;k<kStftBins;k++){
      float f=float(k*sr_/kStftSize); float p=frame_.magnitude[k]*frame_.magnitude[k];
      for(int b=0;b<7;b++){float lo=kStftBandCentresHz[b]*0.70710678f,hi=kStftBandCentresHz[b]*1.41421356f;
        if(f>=lo&&f<hi){frame_.band_energy[b]+=p;break;}}
    }
    frame_.index=frame_index_++; return frame_;
  }
  // Streaming: push hop samples, returns true when a frame was produced.
  bool push_hop(const float* hop,StftFrame& out){
    std::move(buf_.begin()+kStftHop,buf_.end(),buf_.begin());
    std::copy(hop,hop+kStftHop,buf_.begin()+kStftHop);
    out=process_frame(buf_.data()); return true;
  }
  const std::vector<float>& window() const {return window_;}
  double sample_rate() const {return sr_;}
 private:
  double sr_=48000; std::vector<float> window_,buf_;
  std::vector<std::complex<float>> spec_; StftFrame frame_; uint64_t frame_index_=0;
};
// Overlap-add reconstruction from magnitude/phase frames (test/analysis use).
inline std::vector<float> istft_ola(const std::vector<StftFrame>& frames){
  if(frames.empty())return {};
  size_t len=kStftSize+(frames.size()-1)*kStftHop;
  std::vector<float> out(len,0.f),norm(len,0.f);
  const double pi=3.14159265358979323846;
  std::vector<float> win(kStftSize);
  for(int i=0;i<kStftSize;i++)win[i]=float(0.5-0.5*std::cos(2*pi*i/kStftSize));
  std::vector<std::complex<float>> spec(kStftSize);
  for(size_t fr=0;fr<frames.size();fr++){
    for(int k=0;k<kStftBins;k++)spec[k]=std::polar(frames[fr].magnitude[k],frames[fr].phase[k]);
    for(int k=1;k<kStftSize/2;k++)spec[kStftSize-k]=std::conj(spec[k]);
    fft(spec,true);
    size_t off=fr*kStftHop;
    for(int i=0;i<kStftSize;i++){out[off+i]+=spec[i].real()*win[i];norm[off+i]+=win[i]*win[i];}
  }
  for(size_t i=0;i<len;i++)if(norm[i]>1e-8f)out[i]/=norm[i];
  return out;
}
} // namespace acoustic_twin
