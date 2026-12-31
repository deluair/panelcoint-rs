#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
enum { T=64 };
static double now(void) {
    struct timespec s;
    clock_gettime(CLOCK_MONOTONIC,&s);
    return s.tv_sec*1e9+s.tv_nsec;
}
static void kernel(const double *a,int n,double *cd,double *lm){
    double c=0,l=0;
    for(int i=0;i<n;i++) for(int j=0;j<i;j++){
        double lane[8]={0};
        for(int k=0;k<T;k+=8)
            for(int b=0;b<8;b++)
                lane[b]+=a[i*T+k+b]*a[j*T+k+b];
        double r=0;
        for(int k=0;k<8;k++) r+=lane[k];
        c+=r; l+=r*r;
    }
    *cd=c*sqrt(2.*T/(n*(n-1))); *lm=l*T;
}
int main(void){
    FILE *f=fopen("target/rows.bin","rb");
    if(!f) return 1;
    fseek(f,0,SEEK_END);
    long len=ftell(f);
    rewind(f);
    double *a=malloc(len);
    if(!a || len%(sizeof(double)*T) || fread(a,1,len,f)!=(size_t)len) return 2;
    fclose(f);
    for(int i=0;i<12;i++){
        double c,l,start=now();
        for(int j=0;j<100;j++){
            __asm__ volatile("" ::: "memory");
            kernel(a,len/(sizeof(double)*T),&c,&l);
            __asm__ volatile("" :: "m"(c),"m"(l):"memory");
        }
        double ns=(now()-start)/100.;
        if(i>=3) printf("%.9g %.17g %.17g\n",ns,c,l);
    }
    free(a);
}
