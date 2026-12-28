#pragma once
// HybridAcousticEngine: sparse early-reflection taps + modulated feedback
// comb / allpass late tail, double-buffered model publish, <=2 ms
// raised-cosine crossfade on model change, confidence gate to a generic
// Schroeder-style fallback.
//
// Real-time contract: after prepare(), process() performs no allocation,
// no locking and no blocking (verified by an allocation-counter test that
// overrides global operator new). publish_model() may be called from one
// non-audio thread at a time (single publisher); process() is the single
// consumer. Algorithmic latency of the dry path is 0 samples.
//
// Starter bug fixed: the crossfade path rendered twice per sample into a
// SHARED early-reflection delay line, writing it twice and advancing comb
// state twice. Here each bank owns its ER delay line and comb/allpass
// state; input is written once into each bank's own line, and each bank
// renders at most once per sample.
#include <array>
#include <atomic>
#include <cstdint>
#include <vector>
#include "acoustic_twin/model.hpp"
namespace acoustic_twin {
class HybridEngine {
 public:
  void prepare(double sample_rate,int max_block=4096);
  // Single-publisher. Safe to call while process() runs.
  void publish_model(const AcousticModel& m);
  void set_confidence_threshold(float t){threshold_.store(t);}
  float confidence_threshold() const {return threshold_.load();}
  // In-place safe. channels 1 or 2; right pointers ignored when mono.
  void process(const float* in_l,const float* in_r,float* out_l,float* out_r,int num_samples,int channels);
  double sample_rate() const {return sr_;}
  bool using_fallback() const {return fallback_active_;}
  uint64_t models_applied() const {return applied_;}
 private:
  struct Comb { std::vector<float> buf; int write=0; float lp=0; float feedback=0.7f; float damp=0.3f; float base_len=1500; float phase=0; };
  struct Allpass { std::vector<float> buf; int write=0; float gain=0.5f; };
  struct Bank {
    AcousticModel model; bool valid=false;
    std::vector<float> er_line; int er_write=0;         // mono input history, 250 ms
    std::array<float,kEarlyReflections*2> tap_lp{};     // per-tap brightness state L/R
    std::array<Comb,4> combs_l, combs_r;
    std::array<Allpass,2> ap_l, ap_r;
  };
  void configure_bank(Bank& b,const AcousticModel& m);
  void render_bank(Bank& b,float mono_in,float& wet_l,float& wet_r);
  double sr_=48000; int max_block_=4096;
  std::array<Bank,2> banks_; int active_=0;
  int fade_from_=-1; int fade_pos_=0, fade_len_=96; // <=2 ms at any rate
  // Double-buffered publish slot.
  std::array<AcousticModel,2> slots_;
  std::atomic<int> published_idx_{0};
  std::atomic<uint64_t> publish_seq_{0};
  uint64_t seen_seq_=0, applied_=0;
  std::atomic<float> threshold_{0.35f};
  bool fallback_active_=true;
  // Smoothed source/listener (per-sample one-pole, no zipper).
  Vec3 src_smooth_{0,1.5f,-2.f}, lis_smooth_{0,1.6f,0};
  float wet_smooth_=0.15f;
  uint64_t sample_counter_=0;
};
} // namespace acoustic_twin
