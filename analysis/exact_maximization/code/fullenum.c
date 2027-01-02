/* 独立穷举(不剪枝,不与 bnb.c 共用代码):逐台嵌套累加,叶子处算 F_t。返回组合数。 */
#include <math.h>
#include <string.h>
static double g(double p,double em,double c,double a,double m){ if(p<=0) return 0; double v=em*p/(1+exp(a*log(c/p))); return v<m?v:m; }
long long enumerate_all(int N,int J,int K,const double*R,const int*st,const double*W,const double*room,double em,double c,double a,double m,double rho,double dt,const int*reach,double*best){
  double pa[33][64],ps[33][64]; int ch[32]; long long cnt=0; memset(pa[0],0,sizeof pa[0]); memset(ps[0],0,sizeof ps[0]); *best=0;
  int d=0; ch[0]=-2;
  while(d>=0){
    if(d==N){ double F=0; for(int k=0;k<K;k++){ double e=dt*(rho*g(ps[N][k],em,c,a,m)+(1-rho)*g(pa[N][k],em,c,a,m)); F+=W[k]*(e<room[k]?e:room[k]); }
      cnt++; if(F>*best)*best=F; d--; continue; }
    int j=ch[d]+1; while(j>=0&&j<J&&!reach[d*J+j]) j++;
    if(j>=J){ d--; continue; }
    ch[d]=j; for(int k=0;k<K;k++){ double r=j<0?0:R[(d*J+j)*K+k]; pa[d+1][k]=pa[d][k]+r; ps[d+1][k]=ps[d][k]+((j>=0&&st[d*J+j])?r:0); }
    d++; if(d<N) ch[d]=-2; }
  return cnt; }
