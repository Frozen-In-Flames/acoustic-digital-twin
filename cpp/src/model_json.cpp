#include "acoustic_twin/model_json.hpp"
#include <cstdio>
#include <cstdlib>
namespace acoustic_twin {
std::string model_to_json(const AcousticModel& m){
  std::string s="{\n  \"version\": "+std::to_string(m.version)+
    ",\n  \"sequence\": "+std::to_string(m.sequence)+
    ",\n  \"confidence\": "+std::to_string(m.confidence)+
    ",\n  \"spatial_confidence\": "+std::to_string(m.spatial_confidence)+
    ",\n  \"insufficient_data\": "+(m.insufficient_data?"true":"false")+
    ",\n  \"diffusion\": "+std::to_string(m.diffusion)+
    ",\n  \"wet_mix\": "+std::to_string(m.wet_mix)+
    ",\n  \"room_dims_m\": ["+std::to_string(m.room_dims_m.x)+", "+std::to_string(m.room_dims_m.y)+", "+std::to_string(m.room_dims_m.z)+"]"+
    ",\n  \"source\": ["+std::to_string(m.source.x)+", "+std::to_string(m.source.y)+", "+std::to_string(m.source.z)+"]"+
    ",\n  \"listener\": ["+std::to_string(m.listener.x)+", "+std::to_string(m.listener.y)+", "+std::to_string(m.listener.z)+"]"+
    ",\n  \"rt60_s\": [";
  for(int i=0;i<kRt60Bands;i++){if(i)s+=", ";s+=std::to_string(m.rt60_s[i]);}
  s+="],\n  \"absorption\": [";
  for(int i=0;i<kRt60Bands;i++){if(i)s+=", ";s+=std::to_string(m.absorption[i]);}
  s+="],\n  \"early_reflections\": [";
  for(int i=0;i<kEarlyReflections;i++){if(i)s+=", ";
    const auto&e=m.early[i];
    s+="{\"delay_ms\": "+std::to_string(e.delay_ms)+", \"gain\": "+std::to_string(e.gain)+
       ", \"azimuth_rad\": "+std::to_string(e.azimuth_rad)+", \"elevation_rad\": "+std::to_string(e.elevation_rad)+"}";}
  s+="]\n}\n"; return s;
}
namespace {
bool find_number(const std::string& t,const std::string& key,size_t from,double& v,size_t* end=nullptr){
  size_t p=t.find(key,from); if(p==std::string::npos)return false;
  p=t.find(':',p+key.size()); if(p==std::string::npos)return false;
  char* e=nullptr; v=std::strtod(t.c_str()+p+1,&e);
  if(e==t.c_str()+p+1)return false;
  if(end)*end=size_t(e-t.c_str());
  return true;
}
bool find_array(const std::string& t,const std::string& key,float* dst,int n){
  size_t p=t.find(key); if(p==std::string::npos)return false;
  p=t.find('[',p); if(p==std::string::npos)return false;
  const char* cur=t.c_str()+p+1;
  for(int i=0;i<n;i++){char*e=nullptr;double v=std::strtod(cur,&e);if(e==cur)return false;dst[i]=float(v);cur=e;while(*cur==','||*cur==' ')cur++;}
  return true;
}
}
bool model_from_json(const std::string& t,AcousticModel& m,std::string& error){
  m=AcousticModel{}; double v;
  if(find_number(t,"\"version\"",0,v))m.version=uint32_t(v);
  if(find_number(t,"\"sequence\"",0,v))m.sequence=uint64_t(v);
  if(find_number(t,"\"confidence\"",0,v))m.confidence=float(v);
  if(find_number(t,"\"spatial_confidence\"",0,v))m.spatial_confidence=float(v);
  if(find_number(t,"\"diffusion\"",0,v))m.diffusion=float(v);
  if(find_number(t,"\"wet_mix\"",0,v))m.wet_mix=float(v);
  m.insufficient_data=t.find("\"insufficient_data\": true")!=std::string::npos||
                      t.find("\"insufficient_data\":true")!=std::string::npos;
  float tmp[3];
  if(find_array(t,"\"room_dims_m\"",tmp,3))m.room_dims_m={tmp[0],tmp[1],tmp[2]};
  if(find_array(t,"\"source\"",tmp,3))m.source={tmp[0],tmp[1],tmp[2]};
  if(find_array(t,"\"listener\"",tmp,3))m.listener={tmp[0],tmp[1],tmp[2]};
  find_array(t,"\"rt60_s\"",m.rt60_s.data(),kRt60Bands);
  find_array(t,"\"absorption\"",m.absorption.data(),kRt60Bands);
  size_t pos=t.find("\"early_reflections\"");
  if(pos!=std::string::npos){
    for(int i=0;i<kEarlyReflections;i++){
      size_t end=pos; double d,g,a,e;
      if(!find_number(t,"\"delay_ms\"",pos,d,&end))break;
      pos=end;
      if(!find_number(t,"\"gain\"",pos,g,&end))break;
      pos=end;
      if(!find_number(t,"\"azimuth_rad\"",pos,a,&end))break;
      pos=end;
      if(!find_number(t,"\"elevation_rad\"",pos,e,&end))break;
      pos=end;
      m.early[i]={float(d),float(g),float(a),float(e)};
    }
  }
  if(t.find('{')==std::string::npos){error="not JSON";return false;}
  return true;
}
} // namespace acoustic_twin
