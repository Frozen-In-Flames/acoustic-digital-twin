#pragma once
// In-repo WAV IO: read 16/24-bit PCM and float32 (mono/stereo), write
// 16-bit PCM. No external dependency.
#include <string>
#include <vector>
namespace acoustic_twin {
struct WavData { double sample_rate=48000; int channels=1; std::vector<float> left,right; };
bool read_wav(const std::string& path,WavData& out,std::string& error);
bool write_wav16(const std::string& path,const WavData& in,std::string& error);
} // namespace acoustic_twin
