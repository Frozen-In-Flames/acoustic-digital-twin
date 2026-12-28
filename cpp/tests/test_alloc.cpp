// Proves process() performs no allocation: global operator new is
// overridden with a counter; after prepare()+publish, the counter must
// not move across many process() calls including a model swap crossfade.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>
#include "acoustic_twin/engine.hpp"
static std::atomic<long> g_allocs{0};
void* operator new(std::size_t n){g_allocs++;void*p=std::malloc(n);if(!p)throw std::bad_alloc();return p;}
void* operator new[](std::size_t n){g_allocs++;void*p=std::malloc(n);if(!p)throw std::bad_alloc();return p;}
void operator delete(void*p)noexcept{std::free(p);}
void operator delete[](void*p)noexcept{std::free(p);}
void operator delete(void*p,std::size_t)noexcept{std::free(p);}
void operator delete[](void*p,std::size_t)noexcept{std::free(p);}
using namespace acoustic_twin;
int main(){
  HybridEngine e; e.prepare(48000,4096);
  AcousticModel m; m.insufficient_data=false; m.confidence=0.9f;
  for(int i=0;i<kEarlyReflections;i++)m.early[i]={float(5+i*10),0.2f,0.3f,0.f};
  e.publish_model(m);
  std::vector<float> il(4096,0.3f),ir(4096,0.3f),ol(4096),orr(4096);
  e.process(il.data(),ir.data(),ol.data(),orr.data(),256,2); // warm-up / apply
  long before=g_allocs.load();
  for(int b=0;b<200;b++)e.process(il.data(),ir.data(),ol.data(),orr.data(),256,2);
  AcousticModel m2=m; m2.source={3,2,1}; m2.rt60_s={2,2,2,2,2,2};
  e.publish_model(m2);
  for(int b=0;b<200;b++)e.process(il.data(),ir.data(),ol.data(),orr.data(),128,2); // includes crossfade
  long after=g_allocs.load();
  std::printf("allocations during process(): %ld\n",after-before);
  if(after!=before){std::printf("FAIL allocation in process()\n");return 1;}
  std::printf("PASS no allocation in process()\n");
  return 0;
}
