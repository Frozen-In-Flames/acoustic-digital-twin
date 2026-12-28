#pragma once
// AcousticModel: the parameter contract between estimator, inference worker,
// CLI JSON and HybridEngine. Core is Apache-2.0 (see README-cpp.md).
#include <array>
#include <cmath>
#include <cstdint>
namespace acoustic_twin {
struct Vec3 { float x=0,y=0,z=0; };
struct EarlyReflection {
  float delay_ms=0;   // relative to direct sound, 0..250
  float gain=0;       // linear, relative to direct
  float azimuth_rad=0;// -pi..pi, 0 = front
  float elevation_rad=0;
};
inline constexpr int kEarlyReflections=12;
inline constexpr int kRt60Bands=6;
// Octave band centres (Hz) for rt60_s / absorption.
inline constexpr std::array<float,kRt60Bands> kBandCentresHz{125.f,250.f,500.f,1000.f,2000.f,4000.f};
struct AcousticModel {
  std::array<EarlyReflection,kEarlyReflections> early{};
  std::array<float,kRt60Bands> rt60_s{0.8f,0.8f,0.8f,0.8f,0.7f,0.6f};
  std::array<float,kRt60Bands> absorption{0.3f,0.3f,0.3f,0.3f,0.35f,0.4f}; // 0..1, derived/estimated
  Vec3 room_dims_m{5.f,3.f,4.f}; // width, height, depth; 0 = unknown
  float diffusion=0.5f;          // 0..1
  float wet_mix=0.25f;           // 0..1
  Vec3 source{0.f,1.5f,-2.f};
  Vec3 listener{0.f,1.6f,0.f};
  float confidence=0.f;          // 0..1 overall
  float spatial_confidence=0.f;  // 0..1, low for mono capture
  bool insufficient_data=true;
  uint32_t version=1;            // schema version
  uint64_t sequence=0;           // producer sequence, monotonic per producer
};
// Full-field comparison (starter bug: only a few fields were checked, so
// azimuth/RT60-band/position-only changes were silently dropped).
inline bool models_differ(const AcousticModel& a,const AcousticModel& b,float eps=1e-6f){
  auto d=[&](float x,float y){return std::fabs(x-y)>eps;};
  for(int i=0;i<kEarlyReflections;i++){
    const auto&p=a.early[i];const auto&q=b.early[i];
    if(d(p.delay_ms,q.delay_ms)||d(p.gain,q.gain)||d(p.azimuth_rad,q.azimuth_rad)||d(p.elevation_rad,q.elevation_rad))return true;}
  for(int i=0;i<kRt60Bands;i++) if(d(a.rt60_s[i],b.rt60_s[i])||d(a.absorption[i],b.absorption[i]))return true;
  if(d(a.room_dims_m.x,b.room_dims_m.x)||d(a.room_dims_m.y,b.room_dims_m.y)||d(a.room_dims_m.z,b.room_dims_m.z))return true;
  if(d(a.diffusion,b.diffusion)||d(a.wet_mix,b.wet_mix)||d(a.confidence,b.confidence)||d(a.spatial_confidence,b.spatial_confidence))return true;
  if(d(a.source.x,b.source.x)||d(a.source.y,b.source.y)||d(a.source.z,b.source.z))return true;
  if(d(a.listener.x,b.listener.x)||d(a.listener.y,b.listener.y)||d(a.listener.z,b.listener.z))return true;
  return a.insufficient_data!=b.insufficient_data||a.version!=b.version;
}
inline AcousticModel fallback_model(){ // Schroeder-style generic damped tail
  AcousticModel m; m.insufficient_data=false; m.confidence=0.f;
  m.rt60_s={0.9f,0.85f,0.8f,0.75f,0.65f,0.5f};
  m.absorption={0.35f,0.35f,0.4f,0.45f,0.55f,0.65f};
  m.diffusion=0.6f; m.wet_mix=0.15f; // wet capped in fallback
  m.early={}; m.early[0]={11.f,0.18f,-0.6f,0.f}; m.early[1]={17.f,0.14f,0.7f,0.f};
  m.early[2]={29.f,0.10f,-1.1f,0.2f}; m.early[3]={43.f,0.07f,1.2f,-0.1f};
  return m;
}
} // namespace acoustic_twin
