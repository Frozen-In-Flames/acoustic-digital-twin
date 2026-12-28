#include "acoustic_twin/wav.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <fstream>
namespace acoustic_twin {
namespace {
uint16_t u16(const uint8_t*p){return uint16_t(p[0]|(p[1]<<8));}
uint32_t u32(const uint8_t*p){return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);}
void put_u16(std::ofstream&f,uint16_t v){uint8_t b[2]={uint8_t(v),uint8_t(v>>8)};f.write((char*)b,2);}
void put_u32(std::ofstream&f,uint32_t v){uint8_t b[4]={uint8_t(v),uint8_t(v>>8),uint8_t(v>>16),uint8_t(v>>24)};f.write((char*)b,4);}
}
bool read_wav(const std::string& path,WavData& out,std::string& error){
  std::ifstream f(path,std::ios::binary);
  if(!f){error="cannot open "+path;return false;}
  std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)),std::istreambuf_iterator<char>());
  if(data.size()<44||std::memcmp(data.data(),"RIFF",4)||std::memcmp(data.data()+8,"WAVE",4)){error="not a WAV file";return false;}
  int format=0,channels=0,bits=0; uint32_t rate=0;
  const uint8_t* pcm=nullptr; size_t pcm_len=0;
  for(size_t off=12;off+8<=data.size();){
    uint32_t len=u32(&data[off+4]);
    if(!std::memcmp(&data[off],"fmt ",4)&&off+8+16<=data.size()){
      format=u16(&data[off+8]); channels=u16(&data[off+10]); rate=u32(&data[off+12]); bits=u16(&data[off+22]);
    } else if(!std::memcmp(&data[off],"data",4)){
      pcm=&data[off+8]; pcm_len=std::min<size_t>(len,data.size()-(off+8));
    }
    off+=8+len+(len&1);
  }
  if(!pcm||channels<1||channels>2||rate==0){error="missing fmt/data or unsupported channels";return false;}
  int bytes=bits/8; if(bytes==0){error="bad bit depth";return false;}
  size_t frames=pcm_len/(bytes*channels);
  out.sample_rate=rate; out.channels=channels;
  out.left.resize(frames); if(channels==2)out.right.resize(frames);
  for(size_t i=0;i<frames;i++)for(int c=0;c<channels;c++){
    const uint8_t* p=pcm+(i*channels+c)*bytes; float v=0;
    if(format==3&&bits==32){std::memcpy(&v,p,4);}
    else if(format==1&&bits==16){int16_t s=int16_t(u16(p));v=s/32768.f;}
    else if(format==1&&bits==24){int32_t s=int32_t(p[0]|(p[1]<<8)|(p[2]<<16));if(s&0x800000)s-=0x1000000;v=s/8388608.f;}
    else if(format==1&&bits==32){int32_t s=int32_t(u32(p));v=float(s/2147483648.0);}
    else {error="unsupported WAV format/bits";return false;}
    (c==0?out.left:out.right)[i]=v;
  }
  return true;
}
bool write_wav16(const std::string& path,const WavData& in,std::string& error){
  std::ofstream f(path,std::ios::binary);
  if(!f){error="cannot write "+path;return false;}
  uint32_t frames=uint32_t(in.left.size());
  uint16_t channels=uint16_t(in.channels==2?2:1);
  uint32_t data_len=frames*channels*2;
  f.write("RIFF",4); put_u32(f,36+data_len); f.write("WAVEfmt ",8);
  put_u32(f,16); put_u16(f,1); put_u16(f,channels); put_u32(f,uint32_t(in.sample_rate));
  put_u32(f,uint32_t(in.sample_rate)*channels*2); put_u16(f,channels*2); put_u16(f,16);
  f.write("data",4); put_u32(f,data_len);
  for(uint32_t i=0;i<frames;i++)for(int c=0;c<channels;c++){
    float v=std::min(1.f,std::max(-1.f,(c==0?in.left:in.right)[i]));
    put_u16(f,uint16_t(int16_t(std::lround(v*32767.f))));
  }
  return bool(f);
}
} // namespace acoustic_twin
