#include "acoustic_twin/engine.hpp"
#include <algorithm>
#include <cmath>
namespace acoustic_twin {
namespace {
constexpr float kPi=3.14159265358979323846f;
float clampf(float v,float lo,float hi){return std::min(hi,std::max(lo,v));}
float rt60_mean(const AcousticModel& m){float s=0;for(float v:m.rt60_s)s+=clampf(v,0.05f,8.f);return s/kRt60Bands;}
} // namespace

void HybridEngine::prepare(double sample_rate,int max_block){
  sr_=sample_rate; max_block_=max_block;
  fade_len_=std::max(1,int(std::lround(sr_*0.002))); // 2 ms
  const int er_len=int(std::ceil(sr_*0.250))+2;
  const float comb_base[4]={1557.f,1617.f,1491.f,1422.f}; // at 44.1 kHz
  const float ap_base[2]={225.f,556.f};
  for(auto& b:banks_){
    b.er_line.assign(er_len,0.f); b.er_write=0; b.tap_lp.fill(0.f);
    for(int c=0;c<4;c++)for(auto* combs:{&b.combs_l,&b.combs_r}){
      auto& cb=(*combs)[c];
      float len=comb_base[c]*float(sr_/44100.0)*(combs==&b.combs_r?1.007f:1.f); // stereo decorrelation
      cb.base_len=len; cb.buf.assign(int(len)+64,0.f); cb.write=0; cb.lp=0;
      cb.phase=float(c)*1.7f+(combs==&b.combs_r?0.9f:0.f);
    }
    for(int a=0;a<2;a++)for(auto* aps:{&b.ap_l,&b.ap_r}){
      auto& ap=(*aps)[a];
      ap.buf.assign(int(ap_base[a]*sr_/44100.0)+2,0.f); ap.write=0; ap.gain=0.5f;
    }
    b.valid=false;
  }
  active_=0; fade_from_=-1; seen_seq_=publish_seq_.load();
  configure_bank(banks_[0],fallback_model()); banks_[0].valid=true;
  fallback_active_=true; wet_smooth_=banks_[0].model.wet_mix;
  src_smooth_=banks_[0].model.source; lis_smooth_=banks_[0].model.listener;
}

void HybridEngine::publish_model(const AcousticModel& m){
  int cur=published_idx_.load(std::memory_order_acquire);
  int nxt=1-cur; slots_[nxt]=m;
  published_idx_.store(nxt,std::memory_order_release);
  publish_seq_.fetch_add(1,std::memory_order_release);
}

void HybridEngine::configure_bank(Bank& b,const AcousticModel& m){
  b.model=m;
  float rt=rt60_mean(m);
  // Damping from high-band RT60 relative to mean: shorter HF tail = darker.
  float hf_ratio=clampf(m.rt60_s[5]/std::max(0.05f,rt),0.1f,1.5f);
  for(auto* combs:{&b.combs_l,&b.combs_r})for(auto& cb:*combs){
    // Feedback for -60 dB in rt seconds: g = 10^(-3*len/(sr*rt)).
    cb.feedback=clampf(std::pow(10.f,-3.f*cb.base_len/(float(sr_)*rt)),0.f,0.98f);
    cb.damp=clampf(0.55f-0.35f*hf_ratio,0.05f,0.7f);
  }
  float ap_g=clampf(0.3f+0.4f*m.diffusion,0.f,0.75f);
  for(auto* aps:{&b.ap_l,&b.ap_r})for(auto& ap:*aps)ap.gain=ap_g;
  // Note: delay-line contents are intentionally preserved across retune so
  // the tail does not click; only coefficients change.
}

void HybridEngine::render_bank(Bank& b,float mono_in,float& wet_l,float& wet_r){
  // ER sparse taps from this bank's own line (written once per sample by caller).
  float er_l=0,er_r=0;
  const int er_n=int(b.er_line.size());
  // Relative azimuth of source as seen by listener (smoothed positions).
  float rel_az=std::atan2(src_smooth_.x-lis_smooth_.x,-(src_smooth_.z-lis_smooth_.z));
  for(int i=0;i<kEarlyReflections;i++){
    const auto& e=b.model.early[i]; if(e.gain==0.f)continue;
    int delay=int(std::lround(clampf(e.delay_ms,0.f,250.f)*0.001*sr_));
    int idx=b.er_write-1-delay; // er_write points past newest sample
    idx%=er_n; if(idx<0)idx+=er_n;
    float s=b.er_line[idx]*clampf(e.gain,-1.f,1.f);
    // Elevation brightness proxy: overhead/floor reflections are darker.
    float bright=clampf(1.f-0.6f*std::fabs(std::sin(e.elevation_rad)),0.15f,1.f);
    float a=clampf(0.15f+0.85f*bright,0.f,1.f);
    float& lp_l=b.tap_lp[i*2]; float& lp_r=b.tap_lp[i*2+1];
    lp_l+=a*(s-lp_l); lp_r+=a*(s-lp_r);
    // Constant-power pan from azimuth.
    float pan=clampf(std::sin(clampf(e.azimuth_rad+rel_az,-kPi,kPi)),-1.f,1.f);
    float ang=(pan+1.f)*kPi/4.f;
    er_l+=lp_l*std::cos(ang); er_r+=lp_r*std::sin(ang);
  }
  // Late tail: 4 modulated feedback combs per channel in parallel.
  auto run_combs=[&](std::array<Comb,4>& combs)->float{
    float sum=0;
    for(auto& cb:combs){
      const int n=int(cb.buf.size());
      // Modulation +-6 samples at ~0.7 Hz, fractional read, always in range
      // (starter bug: modulation could index out of range / wrong slot).
      float mod=6.f*std::sin(cb.phase);
      cb.phase+=2*kPi*0.7f/float(sr_); if(cb.phase>2*kPi)cb.phase-=2*kPi;
      float read_pos=float(cb.write)-cb.base_len+mod;
      int i0=int(std::floor(read_pos)); float frac=read_pos-float(i0);
      int idx0=((i0%n)+n)%n; int idx1=(idx0+1)%n;
      float delayed=cb.buf[idx0]*(1-frac)+cb.buf[idx1]*frac;
      cb.lp+= (1.f-cb.damp)*(delayed-cb.lp);
      cb.buf[cb.write]=mono_in+cb.lp*cb.feedback;
      cb.write=(cb.write+1)%n;
      sum+=delayed;
    }
    return sum*0.25f;
  };
  float tail_l=run_combs(b.combs_l), tail_r=run_combs(b.combs_r);
  auto run_aps=[&](std::array<Allpass,2>& aps,float x)->float{
    for(auto& ap:aps){ const int n=int(ap.buf.size());
      float delayed=ap.buf[ap.write];
      float y=-ap.gain*x+delayed;
      ap.buf[ap.write]=x+ap.gain*delayed;
      ap.write=(ap.write+1)%n; x=y; }
    return x;
  };
  tail_l=run_aps(b.ap_l,tail_l); tail_r=run_aps(b.ap_r,tail_r);
  wet_l=er_l+tail_l*0.7f; wet_r=er_r+tail_r*0.7f;
}

void HybridEngine::process(const float* in_l,const float* in_r,float* out_l,float* out_r,int num_samples,int channels){
  // Pick up a newly published model at block boundary (sequence check).
  uint64_t seq=publish_seq_.load(std::memory_order_acquire);
  if(seq!=seen_seq_){
    seen_seq_=seq;
    AcousticModel m=slots_[published_idx_.load(std::memory_order_acquire)];
    bool gated=m.insufficient_data||m.confidence<threshold_.load();
    AcousticModel effective=gated?fallback_model():m;
    if(gated){effective.source=m.source;effective.listener=m.listener;}
    int target=1-active_;
    if(fade_from_>=0){ /* mid-fade: finish instantly to the newest model */ }
    configure_bank(banks_[target],effective); banks_[target].valid=true;
    fade_from_=active_; active_=target; fade_pos_=0;
    fallback_active_=gated; applied_++;
  }
  const float smooth_a=float(1.0-std::exp(-1.0/(0.010*sr_))); // 10 ms
  for(int i=0;i<num_samples;i++){
    float dry_l=in_l[i];
    float dry_r=channels>1?in_r[i]:dry_l;
    float mono=0.5f*(dry_l+dry_r);
    // Smooth source/listener toward the active model (per-sample).
    const AcousticModel& am=banks_[active_].model;
    src_smooth_.x+=smooth_a*(am.source.x-src_smooth_.x);
    src_smooth_.y+=smooth_a*(am.source.y-src_smooth_.y);
    src_smooth_.z+=smooth_a*(am.source.z-src_smooth_.z);
    lis_smooth_.x+=smooth_a*(am.listener.x-lis_smooth_.x);
    lis_smooth_.y+=smooth_a*(am.listener.y-lis_smooth_.y);
    lis_smooth_.z+=smooth_a*(am.listener.z-lis_smooth_.z);
    float dist=std::sqrt(std::pow(src_smooth_.x-lis_smooth_.x,2)+std::pow(src_smooth_.y-lis_smooth_.y,2)+std::pow(src_smooth_.z-lis_smooth_.z,2));
    float wet_target=clampf(am.wet_mix,0.f,1.f)/(1.f+0.08f*std::max(0.f,dist-1.f));
    if(fallback_active_)wet_target=std::min(wet_target,0.15f);
    wet_smooth_+=smooth_a*(wet_target-wet_smooth_);
    // Write input ONCE into each bank's own ER line (both banks stay fed,
    // so a crossfade never reads stale history and never double-writes).
    for(auto& b:banks_){ b.er_line[b.er_write]=mono; b.er_write=(b.er_write+1)%int(b.er_line.size()); }
    float wet_l,wet_r;
    render_bank(banks_[active_],mono,wet_l,wet_r);
    if(fade_from_>=0){
      float old_l,old_r;
      render_bank(banks_[fade_from_],mono,old_l,old_r);
      float t=float(fade_pos_+1)/float(fade_len_);
      float g_new=0.5f-0.5f*std::cos(kPi*t); // raised cosine
      wet_l=old_l*(1-g_new)+wet_l*g_new;
      wet_r=old_r*(1-g_new)+wet_r*g_new;
      if(++fade_pos_>=fade_len_)fade_from_=-1;
    }
    float w=wet_smooth_;
    out_l[i]=dry_l*(1.f-0.5f*w)+wet_l*w;
    if(channels>1)out_r[i]=dry_r*(1.f-0.5f*w)+wet_r*w;
    sample_counter_++;
  }
}
} // namespace acoustic_twin
