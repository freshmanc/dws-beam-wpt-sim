/* 独立穷举(重新写):逐台递归、叶子处由指派重新累加功率(不用增量),输出最优值、最优指派与组合数。整流式用 dBm 写法(与 world.rect_out 同式)。 */
#include <math.h>
#include <string.h>
typedef long long ll;
static int N,J,K; static const double *R,*W,*rm_; static const int *pv; static double em,ph,s_,mw,rho,dt; static int lin;
static double best; static int a[32],ba[32]; static ll cnt;
static double f(double p){ if(!(p>0)) return 0; if(lin) return em*p; double d=10*log10(p/1e-3); double o=p*(em/(1+exp(-s_*(d-ph)))); return o<mw?o:mw; }
static void leaf(void){ double F=0; for(int k=0;k<K;k++){ if(W[k]<=0) continue; double all=0,st=0;
    for(int n=0;n<N;n++) if(a[n]>=0){ double r=R[(n*J+a[n])*K+k]; all+=r; if(pv[n]==-2||pv[n]==a[n]) st+=r; }
    double e=dt*(rho*f(st)+(1-rho)*f(all)); F+=W[k]*(e<rm_[k]?e:rm_[k]); }
  cnt++; if(F>best){best=F;memcpy(ba,a,sizeof a);} }
static void go(int n){ if(n==N){leaf();return;} a[n]=-1; go(n+1);
  for(int j=0;j<J;j++){ int any=0; for(int k=0;k<K;k++) if(R[(n*J+j)*K+k]>0&&W[k]>0){any=1;break;} if(any){a[n]=j;go(n+1);} } }
ll enum_(int N_,int J_,int K_,const double*R_,const double*W_,const double*rm__,const int*pv_,int lin_,double em_,double ph_,double s__,double mw_,double rho_,double dt_,double*b,int*row){
  N=N_;J=J_;K=K_;R=R_;W=W_;rm_=rm__;pv=pv_;lin=lin_;em=em_;ph=ph_;s_=s__;mw=mw_;rho=rho_;dt=dt_;best=0;cnt=0;for(int n=0;n<32;n++)ba[n]=-1;go(0);*b=best;memcpy(row,ba,N*sizeof(int));return cnt;}
