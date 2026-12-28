#pragma once
// Inference backend interface + worker thread.
// Tensor contract: docs/onnx-contract.md. No trained network and no
// weights are bundled; the DSP estimator is the default backend and the
// ONNX backend is a skeleton behind ACOUSTIC_TWIN_WITH_ONNX (default OFF).
#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>
#include "acoustic_twin/engine.hpp"
#include "acoustic_twin/ring_buffer.hpp"
#include "acoustic_twin/stft.hpp"
namespace acoustic_twin {
// Feature block handed to a backend: `frames` consecutive STFT frames at
// 48 kHz, 1024-point Hann, hop 512. Log-magnitude, 513 bins per frame.
struct InferenceInput {
  int frames=0; int bins=kStftBins; double sample_rate=48000;
  std::vector<float> log_magnitude; // frames*bins, row-major
  std::vector<float> waveform;      // mono 48 kHz samples behind the frames
};
class IInferenceBackend {
 public:
  virtual ~IInferenceBackend()=default;
  virtual bool init(std::string& error)=0;
  virtual std::optional<AcousticModel> infer(const InferenceInput& in)=0;
  virtual const char* name() const=0;
};
// Default backend: blind DSP estimator over the waveform window.
class DspEstimatorBackend : public IInferenceBackend {
 public:
  bool init(std::string&) override {return true;}
  std::optional<AcousticModel> infer(const InferenceInput& in) override;
  const char* name() const override {return "dsp-estimator";}
};
// ONNX skeleton. Without ACOUSTIC_TWIN_WITH_ONNX and an ONNX Runtime SDK,
// init() fails with an explicit error; it never fabricates output.
class OnnxBackend : public IInferenceBackend {
 public:
  explicit OnnxBackend(std::string model_path):path_(std::move(model_path)){}
  bool init(std::string& error) override;
  std::optional<AcousticModel> infer(const InferenceInput& in) override;
  const char* name() const override {return "onnx-skeleton";}
 private:
  std::string path_; bool ready_=false;
};
// Worker: drains capture ring buffer -> resample to 48 kHz (caller feeds
// 48 kHz mono; see CaptureResampler) -> STFT frames -> backend ->
// engine.publish_model(). Runs on its own thread; stop() joins.
class InferenceWorker {
 public:
  InferenceWorker(HybridEngine& engine,std::unique_ptr<IInferenceBackend> backend);
  ~InferenceWorker();
  bool start(std::string& error);
  void stop();
  // Capture thread: push mono 48 kHz samples. Returns samples accepted.
  size_t push_capture(const float* samples,size_t n){return ring_.push_block(samples,n);}
  uint64_t models_published() const {return published_.load();}
 private:
  void run();
  HybridEngine& engine_;
  std::unique_ptr<IInferenceBackend> backend_;
  SpscRingBuffer<float> ring_{1<<16};
  std::thread thread_; std::atomic<bool> running_{false};
  std::atomic<uint64_t> published_{0};
};
} // namespace acoustic_twin
