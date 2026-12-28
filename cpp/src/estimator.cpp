#include "acoustic_twin/estimator.hpp"
#include "acoustic_twin/fft.hpp"
#include "acoustic_twin/stft.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
namespace acoustic_twin {
namespace {
constexpr double kPi=3.14159265358979323846;
float clampf(float v,float lo,float hi){return std::min(hi,std::max(lo,v));}
float rms_of(const std::vector<float>& x){ if(x.empty())return 0; double s=0; for(float v:x)s+=double(v)*v; return float(std::sqrt(s/x.size())); }
float peak_of(const std::vector<float>& x){ float p=0; for(float v:x)p=std::max(p,std::fabs(v)); return p; }

// One-pole HP+LP octave band filter (analysis only, modest selectivity).
std::vector<float> band_filter(const std::vector<float>& x,double sr,float centre){
  float lo=centre*0.7071f, hi=centre*1.4142f;
  float a_hp=float(std::exp(-2*kPi*lo/sr));
  float a_lp=float(1-std::exp(-2*kPi*hi/sr));
  std::vector<float> y(x.size()); float hp_y=0,hp_x=0,lp=0;
  for(size_t i=0;i<x.size();i++){
    hp_y=a_hp*(hp_y+x[i]-hp_x); hp_x=x[i];
    lp+=a_lp*(hp_y-lp); y[i]=lp;
  }
  return y;
}
float spectral_flatness(const std::vector<float>& x,double sr){
  if(x.size()<kStftSize)return 1.f;
  Stft stft; stft.prepare(sr);
  std::vector<float> frame(x.begin(),x.begin()+kStftSize);
  const StftFrame& f=stft.process_frame(frame.data());
  double log_sum=0,lin_sum=0; int n=0;
  for(int k=2;k<kStftBins;k++){double m=f.magnitude[k]+1e-12;log_sum+=std::log(m);lin_sum+=m;n++;}
  if(n==0||lin_sum<=0)return 1.f;
  return float(std::exp(log_sum/n)/(lin_sum/n));
}
struct SignalStats{float peak=0,rms=0,crest=0,snr_db=0,flatness=0;int transients=0;};
SignalStats stats_of(const std::vector<float>& x,double sr){
  SignalStats s; s.peak=peak_of(x); s.rms=rms_of(x);
  s.crest=s.rms>0?s.peak/s.rms:0;
  // Noise floor: 10th percentile of 10 ms window RMS.
  int win=std::max(1,int(sr*0.010)); std::vector<float> wr;
  for(size_t i=0;i+win<=x.size();i+=win){double a=0;for(int j=0;j<win;j++)a+=double(x[i+j])*x[i+j];wr.push_back(float(std::sqrt(a/win)));}
  if(!wr.empty()){auto sorted=wr;std::sort(sorted.begin(),sorted.end());
    float floor_rms=std::max(1e-9f,sorted[size_t(sorted.size()*0.10)]);
    s.snr_db=20*std::log10(std::max(1e-9f,s.rms)/floor_rms);
    for(size_t i=1;i<wr.size();i++)if(wr[i]>3*wr[i-1]&&wr[i]>0.2f*s.peak)s.transients++;
  }
  s.flatness=spectral_flatness(x,sr);
  return s;
}
bool insufficient(const std::vector<float>& x,double sr,const SignalStats& s,std::string& why){
  if(double(x.size())/sr<0.25){why="too short (<0.25 s)";return true;}
  if(s.rms<1e-5f||s.peak<1e-4f){why="silence / below noise floor";return true;}
  // Stationary noise: flat spectrum, low crest, no transients.
  if(s.flatness>0.45f&&s.crest<5.f&&s.transients==0){why="stationary noise, no decay structure";return true;}
  return false;
}
float confidence_from(const SignalStats& s,float mean_r2,double seconds,int segments){
  float snr_c=clampf(s.snr_db/40.f,0.f,1.f);
  float len_c=clampf(float(seconds/3.0),0.f,1.f);
  float seg_c=clampf(segments/3.f,0.f,1.f);
  return clampf(0.35f*clampf(mean_r2,0.f,1.f)+0.25f*snr_c+0.2f*len_c+0.2f*seg_c,0.f,0.95f);
}
void fill_absorption(AcousticModel& m){
  // Sabine inversion when room volume known; else monotone map from RT60.
  float V=m.room_dims_m.x*m.room_dims_m.y*m.room_dims_m.z;
  float S=2*(m.room_dims_m.x*m.room_dims_m.y+m.room_dims_m.x*m.room_dims_m.z+m.room_dims_m.y*m.room_dims_m.z);
  for(int b=0;b<kRt60Bands;b++){
    float rt=clampf(m.rt60_s[b],0.05f,8.f);
    float a=(V>0&&S>0)? 0.161f*V/(S*rt) : clampf(0.9f/(rt+0.4f),0.02f,0.95f);
    m.absorption[b]=clampf(a,0.02f,0.98f);
  }
}
} // namespace

float schroeder_rt60(const std::vector<float>& segment,double sr,float& r2_out){
  r2_out=0; if(segment.size()<size_t(sr*0.05))return -1;
  std::vector<double> energy(segment.size()+1,0);
  for(size_t i=segment.size();i-- >0;)energy[i]=energy[i+1]+double(segment[i])*segment[i];
  if(energy[0]<=0)return -1;
  std::vector<double> db(segment.size());
  for(size_t i=0;i<segment.size();i++)db[i]=10*std::log10(std::max(1e-12,energy[i]/energy[0]));
  // Regression between -5 dB and -35 dB (or deepest available, min -15 dB).
  double lo=-5, hi=std::max(-35.0,db.back()+1.0);
  if(hi>-15)return -1;
  double sx=0,sy=0,sxx=0,sxy=0; int n=0;
  for(size_t i=0;i<db.size();i++)if(db[i]<=lo&&db[i]>=hi){
    double t=double(i)/sr; sx+=t;sy+=db[i];sxx+=t*t;sxy+=t*db[i];n++;}
  if(n<10)return -1;
  double denom=n*sxx-sx*sx; if(std::fabs(denom)<1e-12)return -1;
  double slope=(n*sxy-sx*sy)/denom; double intercept=(sy-slope*sx)/n;
  if(slope>=-1.0)return -1; // decaying slower than 60 s RT60: not a decay
  double mean_y=sy/n,ss_tot=0,ss_res=0;
  for(size_t i=0;i<db.size();i++)if(db[i]<=lo&&db[i]>=hi){
    double t=double(i)/sr; double pred=slope*t+intercept;
    ss_res+=(db[i]-pred)*(db[i]-pred); ss_tot+=(db[i]-mean_y)*(db[i]-mean_y);}
  r2_out=ss_tot>0?float(1-ss_res/ss_tot):0;
  return float(-60.0/slope);
}

std::vector<float> generate_exponential_sweep(double sr,double duration_s,double f1,double f2){
  int n=int(sr*duration_s); std::vector<float> x(n);
  double T=duration_s, ratio=std::log(f2/f1);
  for(int i=0;i<n;i++){double t=i/sr;
    double phase=2*kPi*f1*T/ratio*(std::exp(t/T*ratio)-1);
    double fade=std::min(1.0,std::min(t, T-t)/0.01);
    x[i]=float(0.9*fade*std::sin(phase));}
  return x;
}
std::vector<float> deconvolve_sweep(const std::vector<float>& recorded,double sr,double duration_s,double f1,double f2){
  auto sweep=generate_exponential_sweep(sr,duration_s,f1,f2);
  // Inverse filter: time-reversed sweep with exponential amplitude decay
  // compensating the sweep's -3 dB/octave energy distribution.
  std::vector<float> inv(sweep.size());
  double ratio=std::log(f2/f1);
  for(size_t i=0;i<sweep.size();i++){
    double t=double(i)/sr; // time into the reversed (inverse) filter
    inv[i]=sweep[sweep.size()-1-i]*float(std::exp(-t/duration_s*ratio));
  }
  auto conv=convolve_fft(recorded,inv);
  // IR peak sits near index sweep.size()-1 (linear-phase alignment).
  size_t start=sweep.size()>0?sweep.size()-1:0;
  if(start>=conv.size())return {};
  std::vector<float> ir(conv.begin()+start,conv.end());
  float p=peak_of(ir); if(p>0)for(auto&v:ir)v/=p;
  return ir;
}

AcousticModel estimate_from_ir(const std::vector<float>& ir_l,const std::vector<float>& ir_r,double sr,EstimateDiagnostics* diag){
  AcousticModel m; EstimateDiagnostics d;
  auto st=stats_of(ir_l,sr);
  d.snr_db=st.snr_db; d.crest_factor=st.crest; d.spectral_flatness=st.flatness; d.transients=st.transients;
  std::string why;
  // An IR may legitimately be short-tailed; silence check still applies.
  if(ir_l.size()<size_t(sr*0.05)||st.peak<1e-4f){
    m.insufficient_data=true; m.confidence=0; d.note="insufficient: empty/silent IR";
    if(diag)*diag=d;
    return m;
  }
  (void)why;
  // Direct sound: first sample above 10% of peak within first 100 ms.
  size_t search=std::min(ir_l.size(),size_t(sr*0.1));
  size_t direct=0; for(size_t i=0;i<search;i++)if(std::fabs(ir_l[i])>0.1f*st.peak){direct=i;break;}
  float direct_amp=std::max(1e-9f,std::fabs(ir_l[direct]));
  // Early-reflection peak picking, 2..250 ms after direct.
  struct Peak{size_t idx;float amp;};
  std::vector<Peak> peaks;
  size_t begin=direct+size_t(sr*0.002), end=std::min(ir_l.size(),direct+size_t(sr*0.250));
  int min_sep=int(sr*0.001);
  for(size_t i=begin+1;i+1<end;i++){
    float a=std::fabs(ir_l[i]);
    if(a>std::fabs(ir_l[i-1])&&a>=std::fabs(ir_l[i+1])&&a>0.03f*direct_amp){
      if(!peaks.empty()&&int(i-peaks.back().idx)<min_sep){
        if(a>peaks.back().amp)peaks.back()={i,a};
      } else peaks.push_back({i,a});
    }
  }
  std::sort(peaks.begin(),peaks.end(),[](const Peak&a,const Peak&b){return a.amp>b.amp;});
  if(peaks.size()>size_t(kEarlyReflections))peaks.resize(kEarlyReflections);
  std::sort(peaks.begin(),peaks.end(),[](const Peak&a,const Peak&b){return a.idx<b.idx;});
  bool stereo=ir_r.size()==ir_l.size()&&!ir_r.empty();
  m.early={};
  for(size_t i=0;i<peaks.size();i++){
    auto& e=m.early[i];
    e.delay_ms=float(double(peaks[i].idx-direct)/sr*1000.0);
    e.gain=clampf(peaks[i].amp/direct_amp,0.f,1.f);
    e.azimuth_rad=0; e.elevation_rad=0;
    if(stereo){
      // ITD by cross-correlation in +-1 ms window around the peak.
      int win=int(sr*0.002), max_lag=int(sr*0.001);
      int best_lag=0; double best=-1e30;
      for(int lag=-max_lag;lag<=max_lag;lag++){
        double c=0; for(int j=-win;j<win;j++){
          long li=long(peaks[i].idx)+j, ri=li+lag;
          if(li>=0&&ri>=0&&li<long(ir_l.size())&&ri<long(ir_r.size()))c+=double(ir_l[li])*ir_r[ri];}
        if(c>best){best=c;best_lag=lag;}
      }
      double itd=double(best_lag)/sr; // >0: right delayed => source left
      e.azimuth_rad=float(-std::asin(clampf(float(343.0*itd/0.18),-1.f,1.f)));
    }
  }
  m.spatial_confidence=stereo?0.7f:0.1f;
  // Band RT60 from the decay after direct sound.
  std::vector<float> tail(ir_l.begin()+direct,ir_l.end());
  float r2_sum=0; int r2_n=0;
  for(int b=0;b<kRt60Bands;b++){
    auto band=band_filter(tail,sr,kBandCentresHz[b]);
    float r2=0; float rt=schroeder_rt60(band,sr,r2);
    m.rt60_s[b]=rt>0?clampf(rt,0.05f,8.f):0.8f;
    d.band_r2[b]=r2; if(rt>0){r2_sum+=r2;r2_n++;}
  }
  d.mean_r2=r2_n?r2_sum/r2_n:0; d.decay_segments=1;
  fill_absorption(m);
  m.diffusion=clampf(float(peaks.size())/kEarlyReflections,0.1f,0.9f);
  m.wet_mix=0.25f;
  m.confidence=confidence_from(st,d.mean_r2,double(ir_l.size())/sr,3);
  m.insufficient_data=false;
  d.note=stereo?"IR estimate, stereo ITD azimuth":"IR estimate, mono: azimuth 0, low spatial confidence";
  if(diag)*diag=d;
  return m;
}

AcousticModel estimate_blind(const std::vector<float>& x_l,const std::vector<float>& x_r,double sr,EstimateDiagnostics* diag){
  (void)x_r;
  AcousticModel m; EstimateDiagnostics d;
  auto st=stats_of(x_l,sr);
  d.snr_db=st.snr_db; d.crest_factor=st.crest; d.spectral_flatness=st.flatness; d.transients=st.transients;
  std::string why;
  if(insufficient(x_l,sr,st,why)){
    m.insufficient_data=true; m.confidence=0; d.note="insufficient: "+why;
    if(diag)*diag=d;
    return m;
  }
  // Offset detection: 10 ms RMS falls below 30% of preceding 100 ms max.
  int win=std::max(1,int(sr*0.010));
  std::vector<float> wr;
  for(size_t i=0;i+win<=x_l.size();i+=win){double a=0;for(int j=0;j<win;j++)a+=double(x_l[i+j])*x_l[i+j];wr.push_back(float(std::sqrt(a/win)));}
  std::vector<size_t> offsets;
  for(size_t i=10;i<wr.size();i++){
    float prev_max=0; for(size_t j=i-10;j<i;j++)prev_max=std::max(prev_max,wr[j]);
    if(prev_max>0.15f*st.peak&&wr[i]<0.3f*prev_max&&(offsets.empty()||i-offsets.back()>30))
      offsets.push_back(i*win);
  }
  // Collect decay segments (up to 1.5 s each); fall back to post-peak decay.
  std::vector<std::pair<size_t,size_t>> segments;
  for(size_t off:offsets)segments.push_back({off,std::min(x_l.size(),off+size_t(sr*1.0))});
  if(segments.empty()){
    size_t peak_idx=size_t(std::max_element(x_l.begin(),x_l.end(),[](float a,float b){return std::fabs(a)<std::fabs(b);})-x_l.begin());
    segments.push_back({peak_idx,x_l.size()});
  }
  d.decay_segments=int(segments.size());
  float r2_sum=0; int r2_n=0;
  for(int b=0;b<kRt60Bands;b++){
    auto band=band_filter(x_l,sr,kBandCentresHz[b]);
    std::vector<float> rts; float band_r2=0;
    for(auto& seg:segments){
      if(seg.second-seg.first<size_t(sr*0.1))continue;
      std::vector<float> s(band.begin()+seg.first,band.begin()+seg.second);
      float r2=0; float rt=schroeder_rt60(s,sr,r2);
      if(rt>0&&r2>0.5f){rts.push_back(rt);band_r2=std::max(band_r2,r2);}
    }
    if(!rts.empty()){std::sort(rts.begin(),rts.end());m.rt60_s[b]=clampf(rts[rts.size()/2],0.05f,8.f);}
    else m.rt60_s[b]=0.8f;
    d.band_r2[b]=band_r2; if(band_r2>0){r2_sum+=band_r2;r2_n++;}
  }
  d.mean_r2=r2_n?r2_sum/r2_n:0;
  if(d.mean_r2<0.3f){
    m.insufficient_data=true; m.confidence=0.1f;
    d.note="insufficient: no reliable decay fit (mean R2<0.3)";
    if(diag)*diag=d;
    return m;
  }
  fill_absorption(m);
  m.early={}; // blind path does not invent early reflections
  m.spatial_confidence=0.1f;
  m.diffusion=0.5f; m.wet_mix=0.25f;
  m.confidence=confidence_from(st,d.mean_r2,double(x_l.size())/sr,d.decay_segments);
  m.insufficient_data=false;
  d.note="blind Schroeder decay estimate";
  if(diag)*diag=d;
  return m;
}
} // namespace acoustic_twin
