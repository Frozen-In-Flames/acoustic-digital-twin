// acoustic-twin CLI: analyze / render / sweep / bench.
#include <chrono>
#include <ctime>
#include <cmath>
#include <cstdio>
#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#include <cstring>
#include <algorithm>
#include <fstream>
#include <string>
#include <vector>
#include "acoustic_twin/engine.hpp"
#include "acoustic_twin/estimator.hpp"
#include "acoustic_twin/model_json.hpp"
#include "acoustic_twin/resampler.hpp"
#include "acoustic_twin/wav.hpp"
using namespace acoustic_twin;
namespace {
std::string read_file(const std::string& p){std::ifstream f(p);return {std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>()};}
bool has_flag(int argc,char**argv,const char*flag){for(int i=0;i<argc;i++)if(!std::strcmp(argv[i],flag))return true;return false;}
const char* flag_value(int argc,char**argv,const char*flag){for(int i=0;i+1<argc;i++)if(!std::strcmp(argv[i],flag))return argv[i+1];return nullptr;}
int usage(){std::fprintf(stderr,
  "usage:\n"
  "  acoustic-twin analyze in.wav --out model.json [--ir | --sweep-response]\n"
  "  acoustic-twin render in.wav model.json out.wav\n"
  "  acoustic-twin sweep out.wav [--seconds 3]\n"
  "  acoustic-twin bench\n");return 2;}
}
int main(int argc,char**argv){
  if(argc<2)return usage();
  std::string cmd=argv[1]; std::string err;
  if(cmd=="sweep"&&argc>=3){
    double secs=3; if(auto v=flag_value(argc,argv,"--seconds"))secs=std::atof(v);
    WavData w; w.sample_rate=48000; w.channels=1;
    w.left=generate_exponential_sweep(48000,secs);
    if(!write_wav16(argv[2],w,err)){std::fprintf(stderr,"%s\n",err.c_str());return 1;}
    std::printf("wrote sweep %.1f s 20 Hz-20 kHz to %s\n",secs,argv[2]); return 0;
  }
  if(cmd=="analyze"&&argc>=3){
    const char* out=flag_value(argc,argv,"--out"); if(!out)return usage();
    WavData w; if(!read_wav(argv[2],w,err)){std::fprintf(stderr,"%s\n",err.c_str());return 1;}
    // Analysis at internal 48 kHz.
    std::vector<float> l=w.left,r=w.right;
    if(w.sample_rate!=48000){
      CaptureResampler rs; rs.prepare(w.sample_rate);
      l=rs.process(w.left.data(),w.left.size());
      if(w.channels==2){CaptureResampler rs2;rs2.prepare(w.sample_rate);r=rs2.process(w.right.data(),w.right.size());}
    }
    EstimateDiagnostics diag; AcousticModel m;
    if(has_flag(argc,argv,"--ir")) m=estimate_from_ir(l,r,48000,&diag);
    else if(has_flag(argc,argv,"--sweep-response")){
      auto ir=deconvolve_sweep(l,48000);
      m=estimate_from_ir(ir,{},48000,&diag);
    } else m=estimate_blind(l,r,48000,&diag);
    std::ofstream f(out); f<<model_to_json(m);
    std::printf("confidence=%.3f insufficient=%s mean_r2=%.3f snr_db=%.1f segments=%d note=%s\n",
      m.confidence,m.insufficient_data?"true":"false",diag.mean_r2,diag.snr_db,diag.decay_segments,diag.note.c_str());
    std::printf("rt60_s=[");for(int i=0;i<kRt60Bands;i++)std::printf("%s%.3f",i?", ":"",m.rt60_s[i]);std::printf("]\n");
    return 0;
  }
  if(cmd=="render"&&argc>=5){
    WavData w; if(!read_wav(argv[2],w,err)){std::fprintf(stderr,"%s\n",err.c_str());return 1;}
    AcousticModel m; if(!model_from_json(read_file(argv[3]),m,err)){std::fprintf(stderr,"%s\n",err.c_str());return 1;}
    HybridEngine engine; engine.prepare(w.sample_rate,4096); engine.publish_model(m);
    int ch=w.channels; size_t n=w.left.size();
    std::vector<float> ol(n),orr(ch==2?n:0);
    const int block=256;
    for(size_t i=0;i<n;i+=block){int cur=int(std::min<size_t>(block,n-i));
      engine.process(w.left.data()+i,ch==2?w.right.data()+i:nullptr,ol.data()+i,ch==2?orr.data()+i:nullptr,cur,ch);}
    WavData out; out.sample_rate=w.sample_rate; out.channels=ch; out.left=ol; out.right=orr;
    if(!write_wav16(argv[4],out,err)){std::fprintf(stderr,"%s\n",err.c_str());return 1;}
    std::printf("rendered %zu frames, fallback=%s\n",n,engine.using_fallback()?"true":"false");
    return 0;
  }
  if(cmd=="bench"){
    for(int block:{128,256}){
      HybridEngine engine; engine.prepare(48000,4096);
      AcousticModel m; m.insufficient_data=false; m.confidence=0.9f; m.wet_mix=0.3f;
      for(int i=0;i<kEarlyReflections;i++)m.early[i]={float(5+i*15),0.2f,float(-1+i*0.18),0.f};
      engine.publish_model(m);
      std::vector<float> in(block),inr(block),ol(block),orr(block);
      for(int i=0;i<block;i++)in[i]=inr[i]=0.5f*std::sin(2*3.14159265*440*i/48000);
      const double audio_seconds=10.0; int blocks=int(audio_seconds*48000/block);
      // Thread CPU time, not wall clock: excludes VM preemption stalls
      // that are not DSP cost. Wall-clock worst on this shared VM was
      // ~28 ms from scheduling alone; p99/worst below are CPU time.
#if defined(_WIN32)
      auto cpu_now=[](){FILETIME c,e,k,u;GetThreadTimes(GetCurrentThread(),&c,&e,&k,&u);
        auto q=[](const FILETIME&f){return (uint64_t(f.dwHighDateTime)<<32)|f.dwLowDateTime;};
        return double(q(k)+q(u))*1e-7;};
#else
      auto cpu_now=[](){timespec ts;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;};
#endif
      double worst_us=0; std::vector<double> times; times.reserve(blocks);
      double t0=cpu_now();
      for(int b=0;b<blocks;b++){
        double bt0=cpu_now();
        engine.process(in.data(),inr.data(),ol.data(),orr.data(),block,2);
        double us=(cpu_now()-bt0)*1e6;
        if(b>100){times.push_back(us);worst_us=std::max(worst_us,us);}
      }
      double wall=cpu_now()-t0;
      std::sort(times.begin(),times.end()); double p99=times.empty()?0:times[size_t(times.size()*0.99)];
      std::printf("block=%d cpu=%.2f%% of one core p99_block=%.1f us worst_block=%.1f us (budget %.1f us) latency=0 samples dry path\n",
        block,100*wall/audio_seconds,p99,worst_us,block*1000.0/48.0);
    }
    return 0;
  }
  return usage();
}
