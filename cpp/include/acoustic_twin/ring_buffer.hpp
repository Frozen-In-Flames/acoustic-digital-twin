#pragma once
// Single-producer / single-consumer lock-free ring buffer.
// Starter bug fixed: full/empty ambiguity. Head/tail are monotonic 64-bit
// counters (never reduced modulo capacity for the occupancy test), so
// empty <=> head==tail and full <=> tail-head==capacity, with all
// `capacity` slots usable. Capacity must be a power of two.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>
namespace acoustic_twin {
template<typename T>
class SpscRingBuffer {
 public:
  explicit SpscRingBuffer(size_t capacity_pow2=8192){resize(capacity_pow2);}
  void resize(size_t capacity_pow2){ // not thread-safe; call before use
    size_t c=1; while(c<capacity_pow2)c<<=1;
    buf_.assign(c,T{}); mask_=c-1; head_.store(0); tail_.store(0);
  }
  size_t capacity() const { return mask_+1; }
  size_t size() const { return size_t(tail_.load(std::memory_order_acquire)-head_.load(std::memory_order_acquire)); }
  bool empty() const { return size()==0; }
  bool full() const { return size()==capacity(); }
  bool push(const T& v){ // producer thread only
    uint64_t t=tail_.load(std::memory_order_relaxed);
    if(t-head_.load(std::memory_order_acquire)>=capacity())return false;
    buf_[t&mask_]=v; tail_.store(t+1,std::memory_order_release); return true;
  }
  bool pop(T& v){ // consumer thread only
    uint64_t h=head_.load(std::memory_order_relaxed);
    if(tail_.load(std::memory_order_acquire)==h)return false;
    v=buf_[h&mask_]; head_.store(h+1,std::memory_order_release); return true;
  }
  size_t push_block(const T* src,size_t n){size_t k=0;while(k<n&&push(src[k]))k++;return k;}
  size_t pop_block(T* dst,size_t n){size_t k=0;while(k<n&&pop(dst[k]))k++;return k;}
 private:
  std::vector<T> buf_; size_t mask_=0;
  alignas(64) std::atomic<uint64_t> head_{0};
  alignas(64) std::atomic<uint64_t> tail_{0};
};
} // namespace acoustic_twin
