/* Evaluate all nested random-feature ridge models at one forecast origin.
   Inputs retain the reference row-major feature layout. BLAS reads its transpose
   as column-major, so no large feature matrix is copied in the grid loop. */
#include <math.h>
#include <string.h>

typedef void (*syrk_fn)(int,int,int,int,int,double,const double*,int,double,double*,int);
typedef int (*sytrd_fn)(int,char,int,double*,int,double*,double*,double*,double*,int);
typedef int (*ormqr_fn)(int,char,char,int,int,int,const double*,int,const double*,double*,int,double*,int);
static syrk_fn scipy_cblas_dsyrk;
static sytrd_fn scipy_LAPACKE_dsytrd_work;
static ormqr_fn scipy_LAPACKE_dormqr_work;
__declspec(dllexport) void grid_init(syrk_fn a,sytrd_fn b,ormqr_fn c) {
    scipy_cblas_dsyrk=a; scipy_LAPACKE_dsytrd_work=b; scipy_LAPACKE_dormqr_work=c;
}

enum { COLUMN_MAJOR=102, LOWER=122, TRANSPOSE=112, NO_TRANSPOSE=111, MAX_T=120, NZ=7 };

static int ridge(int n, int T, int dual, double *a, double *vectors,
                 double *preds, double *norms) {
    double diagonal[MAX_T], off[MAX_T], tau[MAX_T], work[32*MAX_T];
    double piv[MAX_T][NZ], sol[MAX_T][NZ];
    const double factors[NZ] = {0.001,0.01,0.1,1.,10.,100.,1000.};
    /* Apply the common tridiagonal reduction and rotate response and test
       vectors together. The first row is unchanged by the stored reflectors. */
    int status=scipy_LAPACKE_dsytrd_work(COLUMN_MAJOR,'L',n,a,n,diagonal,off,tau,work,32*n);
    if(status) return status;
    status=scipy_LAPACKE_dormqr_work(COLUMN_MAJOR,'L','T',n-1,2,n-1,a+1,n,tau,
                                     vectors+1,n,work,64);
    if(status) return status;
    /* LDL' factorization of each shifted positive definite tridiagonal matrix. */
    for (int z=0;z<NZ;z++) {
        piv[0][z]=diagonal[0]+T*factors[z];
        sol[0][z]=vectors[0];
    }
    for (int i=1;i<n;i++) {
        for (int z=0;z<NZ;z++) {
            double m=off[i-1]/piv[i-1][z];
            piv[i][z]=(diagonal[i]+T*factors[z])-m*off[i-1];
            sol[i][z]=vectors[i]-m*sol[i-1][z];
        }
    }
    for (int z=0;z<NZ;z++) sol[n-1][z]/=piv[n-1][z];
    for (int i=n-2;i>=0;i--) {
        for (int z=0;z<NZ;z++)
            sol[i][z]=(sol[i][z]-off[i]*sol[i+1][z])/piv[i][z];
    }
    for (int z=0;z<NZ;z++) {
        double ypred=0., norm=0.;
        /* Primal coefficients have norm x'x. Dual coefficients have norm x'Hx
           in the orthogonal coordinates of the tridiagonal training Gram H. */
        for (int i=0;i<n;i++) {
            if(!(piv[i][z]>0.)) return 1;
            double x=sol[i][z];
            ypred+=vectors[n+i]*x;
            norm+=dual?diagonal[i]*x*x:x*x;
            if(dual && i+1<n) norm+=2.*off[i]*x*sol[i+1][z];
        }
        preds[z]=ypred;
        norms[z]+=fmax(norm,0.);
    }
    return 0;
}

__declspec(dllexport) int grid(int T,int P,int count,const int* grid,
    const double* w,const double* y,double* pred,double* norms) {
    if (T<2 || T>MAX_T || count<1 || grid[count-1]!=P) return -1;
    const int m=T+1;
    double kernel[(MAX_T+1)*(MAX_T+1)]={0};
    double a[MAX_T*MAX_T], vectors[MAX_T*2];
    int left=0;
    for (int j=0;j<count;j++) {
        const int p=grid[j], n=p<T?p:T;
        if (p<2 || p>P || (j>0 && p<=grid[j-1])) return -1;
        if (p<T) {
            scipy_cblas_dsyrk(COLUMN_MAJOR,LOWER,NO_TRANSPOSE,p,T,1.,w,P,0.,a,p);
            memset(vectors,0,p*sizeof(double));
            for (int i=0;i<T;i++)
                for (int k=0;k<p;k++) vectors[k]+=w[i*P+k]*y[i];
            memcpy(vectors+p,w+T*P,p*sizeof(double));
        } else {
            scipy_cblas_dsyrk(COLUMN_MAJOR,LOWER,TRANSPOSE,m,p-left,1.,w+left,P,1.,kernel,m);
            left=p;
            for (int k=0;k<T;k++) {
                memcpy(a+k*T+k,kernel+k*m+k,(T-k)*sizeof(double));
                vectors[T+k]=kernel[k*m+T];
            }
            memcpy(vectors,y,T*sizeof(double));
        }
        int status=ridge(n,T,p>=T,a,vectors,pred+NZ*j,norms+NZ*j);
        if(status) return status;
    }
    return 0;
}
