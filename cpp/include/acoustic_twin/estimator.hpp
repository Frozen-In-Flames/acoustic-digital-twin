#pragma once
// Real DSP estimator (starter placeholder replaced).
//  (a) Impulse / exponential-sweep deconvolution -> IR -> early-reflection
//      peak picking; azimuth from ITD/ILD when stereo, else 0 with low
//      spatial confidence.
//  (b) Blind: band RT60 by Schroeder energy-decay regression on decay
//      segments after offsets, with fit R^2.
//  (c) Confidence from SNR, decay-fit quality, length, transient content;
//      insufficient_data for silence / stationary noise / too short.
#include <string>
#include <vector>
#include "acoustic_twin/model.hpp"
namespace acoustic_twin {
struct EstimateDiagnostics {
  float snr_db=0, mean_r2=0, crest_factor=0, spectral_flatness=0;
  int decay_segments=0, transients=0;
  std::array<float,kRt60Bands> band_r2{};
  std::string note;
};
std::vector<float> generate_exponential_sweep(double sr,double duration_s=3.0,double f1=20,double f2=20000);
// Deconvolve a recorded sweep response to an impulse response.
std::vector<float> deconvolve_sweep(const std::vector<float>& recorded,double sr,double duration_s=3.0,double f1=20,double f2=20000);
// Analyse an impulse response (right may be empty for mono).
AcousticModel estimate_from_ir(const std::vector<float>& ir_l,const std::vector<float>& ir_r,double sr,EstimateDiagnostics* diag=nullptr);
// Blind estimate from an ordinary recording (right may be empty).
AcousticModel estimate_blind(const std::vector<float>& x_l,const std::vector<float>& x_r,double sr,EstimateDiagnostics* diag=nullptr);
// Schroeder decay regression on one band-filtered decay segment.
// Returns RT60 seconds (<=0 on failure) and R^2 of the dB-curve fit.
float schroeder_rt60(const std::vector<float>& segment,double sr,float& r2_out);
} // namespace acoustic_twin
