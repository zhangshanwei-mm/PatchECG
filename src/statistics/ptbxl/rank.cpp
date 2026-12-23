// Integer-frequency weighted Mann-Whitney AUC. Count ties as half.
// Input: (23, N) y and scores in class-major order, (B,N) ECG frequencies.
#include <algorithm>
#include <vector>
#include <numeric>
#include <cstdint>
#include <cmath>
using namespace std;
extern "C" void auc_many(int n, int c, int b, const uint8_t* y,
  const float* scores, const uint16_t* mult, double* result) {
  #pragma omp parallel for schedule(dynamic,1)
  for(int k=0;k<c;++k) {
    const auto v=scores+k*n;
    const auto a=y+k*n;
    vector<int> ord(n),neg,pos,negend,negstart,posend;
    iota(ord.begin(),ord.end(),0);
    sort(ord.begin(),ord.end(),[&](int x,int z){return v[x]<v[z];});
    for(int i=0;i<n;){
      int j=i, p0=pos.size(), n0=neg.size();
      while(j<n && v[ord[j]]==v[ord[i]]){
        if(a[ord[j]])pos.push_back(ord[j]);else neg.push_back(ord[j]);
        ++j;
      }
      if(pos.size()>p0){posend.push_back(pos.size());negstart.push_back(n0);negend.push_back(neg.size());}
      i=j;
    }
    for(int h=0;h<b;h++){
      const auto w=mult+h*n;
      int nn=0,np=0,ip=0,in=0;
      int64_t twice=0;
      for(int g=0;g<int(posend.size());g++){
        while(in<negstart[g])nn+=w[neg[in++]];
        int before=nn,pp=0;
        while(in<negend[g])nn+=w[neg[in++]];
        while(ip<posend[g])pp+=w[pos[ip++]];
        twice+=int64_t(pp)*(nn+before);
        np+=pp;
      }
      while(in<int(neg.size()))nn+=w[neg[in++]];
      result[k*b+h]=(np>0 && nn>0)?twice/(2.0*np*nn):NAN;
    }
  }
}
