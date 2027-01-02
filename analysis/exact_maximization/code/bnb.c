/* 每时隙子问题的分支定界(精确,无分段误差)。
 * max Σ_k W_k·min{dt[ρ f(pstay_k) + (1-ρ) f(pall_k)], room_k},每台发射机选一个目标或空闲。
 * 上界:f 在 [p, p+rem] 上的增量 ≤ s·Δ,s 为区间内最大割线斜率(f 先凸后平:在 min(p+rem, 封顶点) 处取到;线性时就是 η)。
 * 线性化后各发射机可分,逐台取最大;上界不计截断(截断只会让真值更小),所以有效。 */
#include <math.h>
#include <string.h>
#include <stdlib.h>
#define MN 32
#define MK 64
typedef struct {double emax,c,a,m,pcap; int lin; double eta;} Rc;
static double f(const Rc*r,double p){
  if(p<=0) return 0; if(r->lin) return r->eta*p;
  double v=p*r->emax/(1.0+pow(r->c/p,r->a)); return v<r->m?v:r->m; }
static int N,J,K; static const double *R,*W,*room; static const int *stay; /* R[n][j][k], stay[n][j] */
static Rc rc; static double rho,dt,tol; static long long nodes,maxnodes;
static double remA[MN+1][MK],remS[MN+1][MK]; static int ord[MN],cur[MN],bestrow[MN]; static double best;
#define RR(n,j,k) R[((n)*J+(j))*K+(k)]
static double slope(double p,double fp,double rem){
  if(rem<=0) return 0; if(rc.lin) return rc.eta; if(p>=rc.pcap) return 0;
  double h=p+rem; if(h>rc.pcap) h=rc.pcap; if(h-p<1e-15) return (rc.m-fp)/1e-15>0?rc.emax*(1+rc.a):0;
  return (f(&rc,h)-fp)/(h-p)*(1+1e-12); }
static void rec(int d,const double*pa,const double*ps){
  if(nodes>=maxnodes) return; nodes++;
  double val=0,base=0,sa[MK],ss[MK];
  for(int k=0;k<K;k++){ double fa=f(&rc,pa[k]),fs=f(&rc,ps[k]); double e=dt*(rho*fs+(1-rho)*fa);
    val+=W[k]*(e<room[k]?e:room[k]); base+=W[k]*e;
    sa[k]=W[k]*dt*(1-rho)*slope(pa[k],fa,remA[d][k]); ss[k]=W[k]*dt*rho*slope(ps[k],fs,remS[d][k]); }
  if(val>best){ best=val; for(int n=0;n<N;n++) bestrow[n]=-1; for(int i=0;i<d;i++) bestrow[ord[i]]=cur[i]; }
  if(d==N) return;
  double ub=base,g0[MK]; int n0=ord[d]; double m0=0;
  for(int i=d;i<N;i++){ int n=ord[i]; double mx=0;
    for(int j=0;j<J;j++){ double g=0; for(int k=0;k<K;k++) g+=(sa[k]+(stay[n*J+j]?ss[k]:0))*RR(n,j,k);
      if(i==d) g0[j]=g; if(g>mx) mx=g; }
    ub+=mx; if(i==d) m0=mx; }
  if(ub<=best*(1+tol)) return;
  int used[MK]; memset(used,0,sizeof used);
  for(int c=0;c<J;c++){ int b=-1; for(int j=0;j<J;j++) if(!used[j]&&g0[j]>0&&(b<0||g0[j]>g0[b])) b=j;
    if(b<0) break; used[b]=1;
    if(ub-m0+g0[b]<=best*(1+tol)) return;          /* 其余更小,空闲(增量 0)也更小 */
    double qa[MK],qs[MK]; for(int k=0;k<K;k++){ double r=RR(n0,b,k); qa[k]=pa[k]+r; qs[k]=ps[k]+(stay[n0*J+b]?r:0); }
    cur[d]=b; rec(d+1,qa,qs); }
  if(ub-m0>best*(1+tol)){ cur[d]=-1; rec(d+1,pa,ps); }
}
/* 返回搜索节点数;达到 maxn 时返回负数(未证最优) */
long long solve(int N_,int J_,int K_,const double*R_,const int*stay_,const double*W_,const double*room_,
    int lin,double eta,double emax,double c,double a,double m,double pcap,double rho_,double dt_,double tol_,long long maxn,int*row,double*val){
  N=N_;J=J_;K=K_;R=R_;stay=stay_;W=W_;room=room_;rc=(Rc){emax,c,a,m,pcap,lin,eta};rho=rho_;dt=dt_;tol=tol_;nodes=0;maxnodes=maxn;best=0;
  if(N>MN||J>MK||K>MK) return -1;
  double key[MN]; for(int n=0;n<N;n++){ bestrow[n]=-1; double mx=0; for(int j=0;j<J;j++){double g=0; for(int k=0;k<K;k++) g+=W[k]*RR(n,j,k); if(g>mx)mx=g;} key[n]=mx; ord[n]=n; }
  for(int i=1;i<N;i++) for(int q=i;q>0&&key[ord[q]]>key[ord[q-1]];q--){int t=ord[q];ord[q]=ord[q-1];ord[q-1]=t;}
  memset(remA,0,sizeof remA); memset(remS,0,sizeof remS);
  for(int d=N-1;d>=0;d--) for(int k=0;k<K;k++){ double x=0,y=0; for(int j=0;j<J;j++){double r=RR(ord[d],j,k); if(r>x)x=r; if(stay[ord[d]*J+j]&&r>y)y=r;}
    remA[d][k]=remA[d+1][k]+x; remS[d][k]=remS[d+1][k]+y; }
  double z[MK]={0}; rec(0,z,z); memcpy(row,bestrow,N*sizeof(int)); *val=best; return nodes>=maxnodes?-nodes:nodes; }
