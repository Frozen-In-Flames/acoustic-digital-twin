#pragma once
// In-repo iterative radix-2 FFT (no external dependency). Size must be a
// power of two. Forward transform is unscaled; inverse scales by 1/N.
#include <cmath>
#include <complex>
#include <vector>
namespace acoustic_twin {
inline bool fft(std::vector<std::complex<float>>& a,bool inverse=false){
  const size_t n=a.size(); if(n==0||(n&(n-1)))return false;
  for(size_t i=1,j=0;i<n;i++){ size_t bit=n>>1;
    for(;j&bit;bit>>=1)j^=bit;
    j^=bit;
    if(i<j)std::swap(a[i],a[j]); }
  const float pi=3.14159265358979323846f;
  for(size_t len=2;len<=n;len<<=1){
    float ang=2*pi/float(len)*(inverse?1.f:-1.f);
    std::complex<float> wlen(std::cos(ang),std::sin(ang));
    for(size_t i=0;i<n;i+=len){ std::complex<float> w(1,0);
      for(size_t k=0;k<len/2;k++){
        auto u=a[i+k]; auto v=a[i+k+len/2]*w;
        a[i+k]=u+v; a[i+k+len/2]=u-v; w*=wlen; } } }
  if(inverse) for(auto&x:a)x/=float(n);
  return true;
}
// Linear convolution via FFT (analysis path only; allocates).
inline std::vector<float> convolve_fft(const std::vector<float>& x,const std::vector<float>& h){
  if(x.empty()||h.empty())return {};
  size_t need=x.size()+h.size()-1,n=1; while(n<need)n<<=1;
  std::vector<std::complex<float>> a(n),b(n);
  for(size_t i=0;i<x.size();i++)a[i]=x[i];
  for(size_t i=0;i<h.size();i++)b[i]=h[i];
  fft(a); fft(b); for(size_t i=0;i<n;i++)a[i]*=b[i]; fft(a,true);
  std::vector<float> y(need); for(size_t i=0;i<need;i++)y[i]=a[i].real();
  return y;
}
} // namespace acoustic_twin
