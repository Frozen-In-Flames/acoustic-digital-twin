// Core test suite. Prints measured estimator errors; asserts tolerances.
#include <cmath>
#include <cstdio>
#include <random>
#include <thread>
#include <chrono>
#include "acoustic_twin/engine.hpp"
#include "acoustic_twin/estimator.hpp"
#include "acoustic_twin/inference.hpp"
#include "acoustic_twin/model_json.hpp"
#include "acoustic_twin/resampler.hpp"
#include "acoustic_twin/ring_buffer.hpp"
#include "acoustic_twin/stft.hpp"
#include "acoustic_twin/wav.hpp"
using namespace acoustic_twin;
static int checks=0,failures=0;
#define CHECK(cond,msg) do{checks++;if(!(cond)){failures++;std::printf("FAIL %s:%d %s\n",__FILE__,__LINE__,msg);}}while(0)
static bool near(float a,float b,float tol){return std::fabs(a-b)<=tol;}

// Synthetic shoebox IR: direct + 6 first-order image sources with known
// delays + exponentially decaying noise tail with target RT60.
struct Shoebox{std::vector<float> ir;std::vector<float> er_delays_ms;float rt60;};
static Shoebox make_shoebox(double sr,float rt60){
  Shoebox s; s.rt60=rt60;
  int n=int(sr*2.0); s.ir.assign(n,0.f);
  // Room 5x3x4 m, source (1.5,1.5,1), listener (3.5,1.6,3). c=343.
  // First-order image distances computed by mirroring source across walls.
  float src[3]={1.5f,1.5f,1.f}, lis[3]={3.5f,1.6f,3.f}, dims[3]={5.f,3.f,4.f};
  auto dist=[&](float x,float y,float z){return std::sqrt((x-lis[0])*(x-lis[0])+(y-lis[1])*(y-lis[1])+(z-lis[2])*(z-lis[2]));};
  float direct_d=dist(src[0],src[1],src[2]);
  int direct_idx=int(sr*0.005);
  s.ir[direct_idx]=1.f;
  const float wall_gain=0.55f;
  for(int axis=0;axis<3;axis++)for(int side=0;side<2;side++){
    float img[3]={src[0],src[1],src[2]};
    img[axis]=side==0?-src[axis]:2*dims[axis]-src[axis];
    float d=dist(img[0],img[1],img[2]);
    float delay_ms=(d-direct_d)/343.f*1000.f;
    int idx=direct_idx+int(delay_ms*0.001*sr);
    float g=wall_gain*direct_d/d;
    if(idx<n){s.ir[idx]+=g;s.er_delays_ms.push_back(delay_ms);}
  }
  std::sort(s.er_delays_ms.begin(),s.er_delays_ms.end());
  // Decaying noise tail (one-pole low-passed), -60 dB at rt60.
  std::mt19937 rng(42); std::normal_distribution<float> nd(0,1);
  float lp=0;
  for(int i=direct_idx;i<n;i++){
    float t=float(i-direct_idx)/float(sr);
    float env=std::pow(10.f,-3.f*t/rt60);
    lp+=0.35f*(nd(rng)-lp);
    s.ir[i]+=0.25f*env*lp;
  }
  return s;
}

int main(){
  const double sr=48000;
  // --- Ring buffer: full/empty, wraparound ---
  {
    SpscRingBuffer<int> rb(8);
    CHECK(rb.empty()&&!rb.full(),"ring starts empty");
    for(int i=0;i<8;i++)CHECK(rb.push(i),"ring push to capacity");
    CHECK(rb.full()&&!rb.push(99),"ring full rejects, all slots usable");
    int v; for(int i=0;i<8;i++){CHECK(rb.pop(v)&&v==i,"ring FIFO order");}
    CHECK(rb.empty()&&!rb.pop(v),"ring empty pop fails");
    for(int round=0;round<100;round++){ // wraparound
      for(int i=0;i<5;i++)rb.push(round*10+i);
      for(int i=0;i<5;i++){rb.pop(v);CHECK(v==round*10+i,"ring wraparound order");}
    }
    CHECK(rb.capacity()==8,"ring capacity");
  }
  // --- Model differ: full-field ---
  {
    AcousticModel a,b; CHECK(!models_differ(a,b),"identical models");
    b.early[3].azimuth_rad=0.5f; CHECK(models_differ(a,b),"azimuth-only change detected");
    b=a; b.rt60_s[4]=2.f; CHECK(models_differ(a,b),"rt60 band change detected");
    b=a; b.source.x=1; CHECK(models_differ(a,b),"position change detected");
  }
  // --- STFT: sine peak bin, Parseval-ish, OLA reconstruction ---
  {
    Stft stft; stft.prepare(sr);
    std::vector<float> frame(kStftSize);
    double freq=1000; int expect_bin=int(std::lround(freq*kStftSize/sr));
    for(int i=0;i<kStftSize;i++)frame[i]=float(std::sin(2*3.14159265358979*freq*i/sr));
    const StftFrame& f=stft.process_frame(frame.data());
    int peak_bin=int(std::max_element(f.magnitude.begin(),f.magnitude.end())-f.magnitude.begin());
    CHECK(std::abs(peak_bin-expect_bin)<=1,"STFT sine peak bin");
    // Parseval: sum |x*w|^2 = (1/N) sum |X|^2 over full spectrum.
    double time_e=0; for(int i=0;i<kStftSize;i++){double xw=frame[i]*stft.window()[i];time_e+=xw*xw;}
    double freq_e=f.magnitude[0]*f.magnitude[0]+f.magnitude[kStftSize/2]*f.magnitude[kStftSize/2];
    for(int k=1;k<kStftSize/2;k++)freq_e+=2.0*f.magnitude[k]*f.magnitude[k];
    freq_e/=kStftSize;
    CHECK(std::fabs(time_e-freq_e)/time_e<0.01,"STFT Parseval energy");
    CHECK(f.band_energy[3]>f.band_energy[0]&&f.band_energy[3]>f.band_energy[6],"STFT band energy at 1 kHz");
    // OLA reconstruction of a chirp-ish signal.
    int total=8192; std::vector<float> sig(total);
    for(int i=0;i<total;i++)sig[i]=float(0.5*std::sin(2*3.14159265*(200+800.0*i/total)*i/sr));
    std::vector<StftFrame> frames;
    Stft st2; st2.prepare(sr);
    for(int off=0;off+kStftSize<=total;off+=kStftHop)frames.push_back(st2.process_frame(sig.data()+off));
    auto rec=istft_ola(frames);
    double err=0,ref=0;
    for(int i=kStftSize;i<total-kStftSize;i++){err+=(rec[i]-sig[i])*(rec[i]-sig[i]);ref+=sig[i]*sig[i];}
    CHECK(std::sqrt(err/ref)<0.02,"STFT overlap-add reconstruction");
  }
  // --- Resampler 44.1k -> 48k length + sine preserved ---
  {
    CaptureResampler rs; rs.prepare(44100);
    std::vector<float> in(44100);
    for(int i=0;i<44100;i++)in[i]=float(std::sin(2*3.14159265*440*i/44100));
    auto out=rs.process(in.data(),in.size());
    CHECK(std::abs(int(out.size())-48000)<50,"resampler output length");
    float p=0; for(float v:out)p=std::max(p,std::fabs(v));
    CHECK(p>0.9f&&p<1.05f,"resampler sine amplitude");
  }
  // --- Engine: rates, block sizes, mono/stereo, finite output ---
  for(double rate:{44100.0,48000.0,96000.0}){
    HybridEngine e; e.prepare(rate,4096);
    AcousticModel m; m.insufficient_data=false; m.confidence=0.9f; m.wet_mix=0.3f;
    m.early[0]={10.f,0.4f,-0.5f,0.f}; m.early[1]={23.f,0.3f,0.6f,0.2f};
    e.publish_model(m);
    for(int block:{1,7,128,256,1024,4096}){
      std::vector<float> il(block,0.3f),ir(block,0.3f),ol(block),orr(block);
      e.process(il.data(),ir.data(),ol.data(),orr.data(),block,2);
      bool finite=true; for(float v:ol)finite&=std::isfinite(v);
      CHECK(finite,"engine finite stereo output");
    }
    std::vector<float> il(256,0.3f),ol(256);
    e.process(il.data(),nullptr,ol.data(),nullptr,256,1);
    bool finite=true; for(float v:ol)finite&=std::isfinite(v);
    CHECK(finite,"engine finite mono output");
    CHECK(!e.using_fallback(),"confident model not gated");
  }
  // --- Confidence gate -> fallback ---
  {
    HybridEngine e; e.prepare(sr,4096);
    AcousticModel m; m.insufficient_data=false; m.confidence=0.1f; m.wet_mix=0.9f;
    e.publish_model(m);
    std::vector<float> il(256,0.2f),ol(256);
    e.process(il.data(),nullptr,ol.data(),nullptr,256,1);
    CHECK(e.using_fallback(),"low confidence gated to fallback");
    AcousticModel m2; m2.insufficient_data=true; m2.confidence=0.99f;
    e.publish_model(m2); e.process(il.data(),nullptr,ol.data(),nullptr,256,1);
    CHECK(e.using_fallback(),"insufficient_data gated to fallback");
  }
  // --- Click test: model swap + position jump, bounded delta ---
  {
    HybridEngine e; e.prepare(sr,4096);
    AcousticModel m; m.insufficient_data=false; m.confidence=0.9f; m.wet_mix=0.35f;
    m.early[0]={8.f,0.5f,-0.8f,0.f}; m.rt60_s={1.2f,1.2f,1.1f,1.f,0.9f,0.7f};
    e.publish_model(m);
    const int total=48000; std::vector<float> in(total),out(total);
    for(int i=0;i<total;i++)in[i]=float(0.6*std::sin(2*3.14159265*220*i/sr));
    e.process(in.data(),nullptr,out.data(),nullptr,24000,1);
    float steady_delta=0; for(int i=20001;i<24000;i++)steady_delta=std::max(steady_delta,std::fabs(out[i]-out[i-1]));
    AcousticModel m2=m; m2.source={4.f,2.f,3.f}; m2.listener={-3.f,1.f,-2.f};
    m2.early[0]={40.f,0.6f,1.2f,0.4f}; m2.rt60_s={2.5f,2.4f,2.2f,2.f,1.6f,1.2f}; m2.wet_mix=0.6f;
    e.publish_model(m2);
    e.process(in.data()+24000,nullptr,out.data()+24000,nullptr,24000,1);
    float swap_delta=0; for(int i=24001;i<28000;i++)swap_delta=std::max(swap_delta,std::fabs(out[i]-out[i-1]));
    std::printf("click test: steady delta=%.5f swap delta=%.5f ratio=%.2f\n",steady_delta,swap_delta,swap_delta/steady_delta);
    CHECK(swap_delta<steady_delta*3.f+0.02f,"model swap + position jump: no click");
    CHECK(e.models_applied()>=2,"models applied counted");
  }
  // --- Estimator: shoebox IR ---
  Shoebox shoe=make_shoebox(sr,0.6f);
  {
    EstimateDiagnostics diag;
    AcousticModel m=estimate_from_ir(shoe.ir,{},sr,&diag);
    std::printf("IR estimate: confidence=%.3f mean_r2=%.3f rt60=[",m.confidence,diag.mean_r2);
    for(int b=0;b<kRt60Bands;b++)std::printf("%s%.3f",b?", ":"",m.rt60_s[b]);
    std::printf("] (target 0.600) er_delays=[");
    for(int i=0;i<kEarlyReflections&&m.early[i].gain>0;i++)std::printf("%s%.2f",i?", ":"",m.early[i].delay_ms);
    std::printf("] known=[");
    for(size_t i=0;i<shoe.er_delays_ms.size();i++)std::printf("%s%.2f",i?", ":"",shoe.er_delays_ms[i]);
    std::printf("]\n");
    CHECK(!m.insufficient_data,"IR estimate sufficient");
    // Mid bands (500 Hz, 1 kHz) within 40% of target.
    for(int b:{2,3}){
      float err=std::fabs(m.rt60_s[b]-0.6f)/0.6f;
      std::printf("  band %g Hz RT60 error %.1f%%\n",kBandCentresHz[b],err*100);
      CHECK(err<0.40f,"IR RT60 mid-band error <40%");
    }
    // Each known early delay has a picked peak within 2 ms (tail noise may
    // add extra picks; known taps must be found).
    for(float known:shoe.er_delays_ms){
      float best=1e9; for(auto&e:m.early)if(e.gain>0)best=std::min(best,std::fabs(e.delay_ms-known));
      std::printf("  known ER %.2f ms nearest pick error %.2f ms\n",known,best);
      CHECK(best<2.0f,"early delay error <2 ms");
    }
    CHECK(m.spatial_confidence<0.3f,"mono IR low spatial confidence");
    CHECK(m.early[0].azimuth_rad==0.f,"mono azimuth 0");
  }
  // --- Estimator: sweep deconvolution round trip ---
  {
    auto sweep=generate_exponential_sweep(sr,2.0);
    auto recorded=convolve_fft(sweep,shoe.ir);
    auto ir=deconvolve_sweep(recorded,sr,2.0);
    EstimateDiagnostics diag;
    AcousticModel m=estimate_from_ir(ir,{},sr,&diag);
    std::printf("sweep estimate: confidence=%.3f rt60_mid=%.3f (target 0.600)\n",m.confidence,m.rt60_s[3]);
    CHECK(!m.insufficient_data,"sweep estimate sufficient");
    CHECK(std::fabs(m.rt60_s[3]-0.6f)/0.6f<0.45f,"sweep RT60 error <45%");
  }
  // --- Estimator: blind on bursts convolved with shoebox IR ---
  {
    std::mt19937 rng(7); std::normal_distribution<float> nd(0,1);
    std::vector<float> dry(int(sr*6),0.f);
    for(int burst=0;burst<4;burst++){
      int start=int(sr*(0.2+burst*1.4));
      float lp=0;
      for(int i=0;i<int(sr*0.05);i++){lp+=0.4f*(nd(rng)-lp);dry[start+i]=lp;}
    }
    auto wet=convolve_fft(dry,shoe.ir);
    EstimateDiagnostics diag;
    AcousticModel m=estimate_blind(wet,{},sr,&diag);
    std::printf("blind estimate: confidence=%.3f mean_r2=%.3f segments=%d rt60=[",m.confidence,diag.mean_r2,diag.decay_segments);
    for(int b=0;b<kRt60Bands;b++)std::printf("%s%.3f",b?", ":"",m.rt60_s[b]);
    std::printf("] (target 0.600)\n");
    CHECK(!m.insufficient_data,"blind estimate sufficient");
    float err=std::fabs(m.rt60_s[3]-0.6f)/0.6f;
    std::printf("  blind 1 kHz RT60 error %.1f%%\n",err*100);
    CHECK(err<0.50f,"blind RT60 error <50%");
  }
  // --- Estimator: insufficient data cases ---
  {
    std::vector<float> silence(int(sr*2),0.f);
    CHECK(estimate_blind(silence,{},sr).insufficient_data,"silence insufficient");
    std::mt19937 rng(3); std::normal_distribution<float> nd(0,0.3f);
    std::vector<float> noise(int(sr*3)); for(auto&v:noise)v=nd(rng);
    EstimateDiagnostics d; auto nm=estimate_blind(noise,{},sr,&d);
    std::printf("noise: flatness=%.3f crest=%.2f note=%s\n",d.spectral_flatness,d.crest_factor,d.note.c_str());
    CHECK(nm.insufficient_data,"stationary noise insufficient");
    std::vector<float> shorty(int(sr*0.1),0.5f);
    CHECK(estimate_blind(shorty,{},sr).insufficient_data,"too short insufficient");
  }
  // --- Stereo ITD azimuth sign ---
  {
    std::vector<float> l(int(sr*1.0),0.f),r(int(sr*1.0),0.f);
    int direct=int(sr*0.01); l[direct]=1; r[direct]=1;
    // Reflection 20 ms later, right ear delayed 0.4 ms => source left => azimuth<0.
    int refl=direct+int(sr*0.020); l[refl]=0.6f; r[refl+int(sr*0.0004)]=0.6f;
    std::mt19937 rng(1); std::normal_distribution<float> nd(0,1); float lp=0;
    float lp_r=0; for(int i=direct;i<int(sr);i++){float env=std::pow(10.f,-3.f*float(i-direct)/float(sr)/0.5f);lp+=0.3f*(nd(rng)-lp);lp_r+=0.3f*(nd(rng)-lp_r);l[i]+=0.2f*env*lp;r[i]+=0.2f*env*lp_r;}
    AcousticModel m=estimate_from_ir(l,r,sr);
    bool found=false; for(auto&e:m.early)if(e.gain>0.2f&&std::fabs(e.delay_ms-20.f)<2){found=true;
      std::printf("stereo ER azimuth=%.3f rad (expect <0)\n",e.azimuth_rad);
      CHECK(e.azimuth_rad<-0.2f,"ITD azimuth sign/magnitude");}
    CHECK(found,"stereo ER peak found");
    CHECK(m.spatial_confidence>0.5f,"stereo spatial confidence");
  }
  // --- WAV + JSON round trips ---
  {
    WavData w; w.sample_rate=48000; w.channels=2; w.left.resize(4800); w.right.resize(4800);
    for(int i=0;i<4800;i++){w.left[i]=float(0.5*std::sin(i*0.1));w.right[i]=float(0.25*std::cos(i*0.1));}
    std::string err; CHECK(write_wav16("at_test.wav",w,err),"wav write");
    WavData back; CHECK(read_wav("at_test.wav",back,err),"wav read");
    CHECK(back.channels==2&&back.left.size()==4800,"wav shape");
    CHECK(back.left.size()>100&&near(back.left[100],w.left[100],0.001f),"wav sample value");
    AcousticModel m; m.insufficient_data=false; m.confidence=0.77f; m.rt60_s[2]=1.23f;
    m.early[1]={12.5f,0.33f,-0.4f,0.1f}; m.source={1,2,3};
    AcousticModel m2; CHECK(model_from_json(model_to_json(m),m2,err),"json parse");
    CHECK(near(m2.confidence,0.77f,1e-5)&&near(m2.rt60_s[2],1.23f,1e-5)&&near(m2.early[1].delay_ms,12.5f,1e-4)
          &&near(m2.source.z,3.f,1e-5)&&!m2.insufficient_data,"json round trip values");
  }
  // --- ONNX skeleton honesty + worker smoke ---
  {
    OnnxBackend onnx("nonexistent.onnx"); std::string err;
    CHECK(!onnx.init(err)&&!err.empty(),"ONNX skeleton init fails explicitly");
    InferenceInput in; CHECK(!onnx.infer(in).has_value(),"ONNX skeleton fabricates nothing");
    HybridEngine e; e.prepare(sr,4096);
    InferenceWorker worker(e,std::make_unique<DspEstimatorBackend>());
    CHECK(worker.start(err),"worker starts");
    // Feed 2.5 s of bursts+tail through the ring buffer.
    std::mt19937 rng(9); std::normal_distribution<float> nd(0,1);
    std::vector<float> dry(int(sr*2.5),0.f); float lp=0;
    for(int i=0;i<int(sr*0.05);i++){lp+=0.4f*(nd(rng)-lp);dry[int(sr*0.1)+i]=lp;}
    auto wet=convolve_fft(dry,shoe.ir); wet.resize(int(sr*2.5));
    size_t pushed=0; while(pushed<wet.size()){pushed+=worker.push_capture(wet.data()+pushed,wet.size()-pushed);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));}
    for(int i=0;i<100&&worker.models_published()==0;i++)std::this_thread::sleep_for(std::chrono::milliseconds(20));
    std::printf("worker models published=%llu\n",(unsigned long long)worker.models_published());
    CHECK(worker.models_published()>=1,"worker published a model");
    worker.stop();
  }
  std::printf("%d checks, %d failures\n",checks,failures);
  return failures?1:0;
}
