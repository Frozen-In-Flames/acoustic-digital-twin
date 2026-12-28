#include "acoustic_twin/inference.hpp"
#include "acoustic_twin/estimator.hpp"
#include <chrono>
#include <cmath>
namespace acoustic_twin {
std::optional<AcousticModel> DspEstimatorBackend::infer(const InferenceInput& in){
  if(in.waveform.size()<48000/4)return std::nullopt;
  AcousticModel m=estimate_blind(in.waveform,{},in.sample_rate);
  if(m.insufficient_data)return std::nullopt;
  return m;
}
bool OnnxBackend::init(std::string& error){
#ifdef ACOUSTIC_TWIN_WITH_ONNX
  // Skeleton: linking ONNX Runtime and creating a session from path_ is
  // intentionally not implemented until a real exported model exists.
  // See docs/onnx-contract.md for the exact tensor contract to implement.
  error="ONNX backend skeleton: session creation not implemented (no model bundled); path="+path_;
  ready_=false; return false;
#else
  error="built without ACOUSTIC_TWIN_WITH_ONNX; ONNX backend unavailable";
  ready_=false; return false;
#endif
}
std::optional<AcousticModel> OnnxBackend::infer(const InferenceInput&){
  if(!ready_)return std::nullopt; // never fabricate a model
  return std::nullopt;
}
InferenceWorker::InferenceWorker(HybridEngine& e,std::unique_ptr<IInferenceBackend> b)
  :engine_(e),backend_(std::move(b)){}
InferenceWorker::~InferenceWorker(){stop();}
bool InferenceWorker::start(std::string& error){
  if(!backend_->init(error))return false;
  running_=true; thread_=std::thread([this]{run();}); return true;
}
void InferenceWorker::stop(){
  running_=false; if(thread_.joinable())thread_.join();
}
void InferenceWorker::run(){
  Stft stft; stft.prepare(48000);
  std::vector<float> window; window.reserve(48000*2);
  std::vector<float> hop(kStftHop);
  InferenceInput in; in.sample_rate=48000;
  uint64_t seq=0;
  while(running_){
    size_t got=ring_.pop_block(hop.data(),kStftHop);
    if(got<kStftHop){
      if(got>0){window.insert(window.end(),hop.begin(),hop.begin()+got);}
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      continue;
    }
    window.insert(window.end(),hop.begin(),hop.end());
    StftFrame frame; stft.push_hop(hop.data(),frame);
    in.log_magnitude.reserve(in.log_magnitude.size()+kStftBins);
    for(int k=0;k<kStftBins;k++)in.log_magnitude.push_back(std::log(frame.magnitude[k]+1e-8f));
    in.frames++;
    if(window.size()>=48000*2){ // infer every ~2 s of capture
      in.waveform=window;
      if(auto m=backend_->infer(in)){m->sequence=++seq;engine_.publish_model(*m);published_++;}
      window.clear(); in.log_magnitude.clear(); in.frames=0;
    }
  }
}
} // namespace acoustic_twin
